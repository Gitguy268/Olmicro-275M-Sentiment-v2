"""Print the next token from a review or arbitrary text using a portable export."""

import argparse
from pathlib import Path

import numpy as np

from portable.arrays import ArrayOps
from portable.model import forward

ROOT = Path(__file__).resolve().parent


class Predictor:
    def __init__(self, backend, root=ROOT):
        self.backend = backend
        if backend == "safetensors":
            import torch
            from transformers import AutoModelForCausalLM

            torch.set_num_threads(4)
            self.model = AutoModelForCausalLM.from_pretrained(
                root,
                trust_remote_code=True,
                dtype=torch.float32,
                attn_implementation="eager",
            ).eval()
        elif backend == "onnx":
            import onnxruntime as rt

            settings = rt.SessionOptions()
            settings.intra_op_num_threads = 4
            self.session = rt.InferenceSession(
                str(root / "onnx/model.onnx"),
                settings,
                providers=["CPUExecutionProvider"],
            )
        elif backend == "openvino":
            import openvino as ov

            self.session = ov.Core().compile_model(
                str(root / "openvino/model.xml"),
                "CPU",
                {"INFERENCE_PRECISION_HINT": "f32"},
            )
        elif backend == "mlx":
            import mlx.core as mx

            self.ops = ArrayOps(mx)
            self.weights = {
                k: w.astype(mx.float32)
                for k, w in mx.load(str(root / "mlx/weights.safetensors")).items()
            }
        elif backend == "gguf":
            from gguf import GGUFReader

            self.reader = GGUFReader(root / "gguf/model-f16.gguf")
            self.weights = {
                t.name: t.data.astype(np.float32) for t in self.reader.tensors
            }
            self.ops = ArrayOps(np)
        else:
            raise ValueError(backend)

    def logits(self, ids):
        n = len(ids)
        if not 1 <= n <= 64:
            raise ValueError("The portable runner accepts 1 through 64 tokens.")
        if self.backend == "safetensors":
            import torch

            with torch.inference_mode():
                h = self.model.model(
                    torch.tensor([list(ids)]), use_cache=False
                ).last_hidden_state
                return self.model.lm_head(h[0, -1]).numpy()
        if self.backend in ("onnx", "openvino"):
            inputs = {
                "input_ids": np.array(list(ids) + [100277] * (64 - n), dtype=np.int64),
                "last_index": np.array(n - 1, dtype=np.int64),
            }
            if self.backend == "onnx":
                return self.session.run(["logits"], inputs)[0]
            return self.session(inputs)[0]
        scores = forward(
            self.ops, self.weights, self.ops.constant(ids), self.ops.constant(n - 1), n
        )
        return np.asarray(scores)


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", choices=["safetensors", "onnx", "openvino", "mlx", "gguf"]
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--review")
    group.add_argument("--prompt")
    args = parser.parse_args()
    prompt = (
        args.prompt if args.review is None else f"Review: {args.review}\nSentiment:"
    )
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 64:
        parser.error(f"Input has {len(ids)} tokens including the prompt. Use 1 to 64.")
    scores = Predictor(args.backend).logits(ids)
    if args.review is not None:
        print(("negative", "positive")[int(scores[[8389, 6928]].argmax())])
    else:
        print(tok.decode([int(scores.argmax())]))
