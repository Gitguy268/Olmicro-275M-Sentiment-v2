"""Build the 64-token ONNX graph, MLX tensors, and GGUF package."""

import sys
from pathlib import Path

import numpy as np
import onnx
from gguf import GGUFWriter
from onnx import TensorProto as T
from onnx import helper as H
from onnx import numpy_helper as N
from safetensors import safe_open
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portable.model import forward


class Value:
    def __init__(self, graph, name):
        self.graph, self.name = graph, name

    def __add__(self, x):
        return self.graph.node("Add", self, x)

    def __sub__(self, x):
        return self.graph.node("Sub", self, x)

    def __mul__(self, x):
        return self.graph.node("Mul", self, x)


class Graph:
    def __init__(self):
        self.nodes = []
        self.tensors = []
        self.constants = {}

    def constant(self, x):
        a = np.asarray(x)
        if a.dtype.kind == "f":
            a = a.astype("float32")
        key = (a.shape, a.dtype.str, a.tobytes())
        if key not in self.constants:
            name = "const_" + str(len(self.constants))
            self.tensors.append(N.from_array(a, name))
            self.constants[key] = Value(self, name)
        return self.constants[key]

    def node(self, op, *args, **attrs):
        name = "v" + str(len(self.nodes))
        self.nodes.append(H.make_node(op, [v.name for v in args], [name], **attrs))
        return Value(self, name)

    def mean(self, x):
        return self.node("ReduceMean", x, self.constant([-1]), keepdims=1)

    def sum(self, x):
        return self.node("ReduceSum", x, self.constant([-1]), keepdims=1)

    def rsqrt(self, x):
        return self.node("Reciprocal", self.node("Sqrt", x))

    def reshape(self, x, shape):
        return self.node("Reshape", x, self.constant(shape))

    def transpose(self, x, axes):
        return self.node("Transpose", x, perm=axes)

    def take(self, x, ids, axis):
        return self.node("Gather", x, ids, axis=axis)

    def expand(self, x, axis):
        return self.node("Unsqueeze", x, self.constant([axis]))

    def cumsum(self, x, axis):
        return self.node("CumSum", x, self.constant(axis))

    def matmul(self, x, y):
        return self.node("MatMul", x, y)

    def softplus(self, x):
        return self.node("Softplus", x)

    def sigmoid(self, x):
        return self.node("Sigmoid", x)

    def softmax(self, x):
        return self.node("Softmax", x, axis=-1)

    def exp(self, x):
        return self.node("Exp", x)

    def minimum(self, x, y):
        return self.node("Min", x, y)


def main(root):
    for folder in ("mlx", "gguf", "onnx", "openvino"):
        (root / folder).mkdir(exist_ok=True)
    g = Graph()
    weights = {}
    mlx = {}
    writer = GGUFWriter(root / "gguf/model-f16.gguf", "olmicro")
    writer.add_name("Olmicro-275M-Sentiment-v2")
    writer.add_context_length(65536)
    writer.add_block_count(10)
    writer.add_embedding_length(640)
    writer.add_string("olmicro.config_json", (root / "config.json").read_text())
    writer.add_string("olmicro.tokenizer_json", (root / "tokenizer.json").read_text())
    with (
        safe_open(root / "model.safetensors", framework="pt") as src,
        (root / "onnx/weights.bin").open("wb") as stream,
    ):
        for key in sorted(src.keys()):
            w = src.get_tensor(key).float().numpy()
            half = w.astype(np.float16)
            assert np.allclose(half.astype(np.float32), w, rtol=0.0005, atol=3e-8), key
            mlx[key] = half
            writer.add_tensor(key, half)
            tensor = T(
                name=key, data_type=T.FLOAT, dims=w.shape, data_location=T.EXTERNAL
            )
            for k, v in {
                "location": "weights.bin",
                "offset": stream.tell(),
                "length": w.nbytes,
            }.items():
                tensor.external_data.add(key=k, value=str(v))
            stream.write(w.tobytes())
            g.tensors.append(tensor)
            weights[key] = Value(g, key)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    save_file(mlx, str(root / "mlx/weights.safetensors"), metadata={"format": "mlx"})
    tokens, idx = Value(g, "input_ids"), Value(g, "last_index")
    out = forward(g, weights, tokens, idx, 64)
    g.nodes.append(H.make_node("Identity", [out.name], ["logits"]))
    graph = H.make_graph(
        g.nodes,
        "olmicro_275m",
        [
            H.make_tensor_value_info(tokens.name, T.INT64, [64]),
            H.make_tensor_value_info(idx.name, T.INT64, []),
        ],
        [H.make_tensor_value_info("logits", T.FLOAT, [100352])],
        g.tensors,
    )
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 18)], ir_version=9)
    onnx.save(model, root / "onnx/model.onnx")
    onnx.checker.check_model(str(root / "onnx/model.onnx"))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
