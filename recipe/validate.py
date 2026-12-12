"""Run once per backend, starting with safetensors. Keep logits outside the release."""

import json
import sys
from pathlib import Path

import numpy as np
from legacy import test
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import Predictor

root = Path(sys.argv[1])
backend = sys.argv[2]
ref = Path(sys.argv[3])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))


def encode(s):
    return tok.encode(s, add_special_tokens=False).ids


cases = [encode(f"Review: {s}\nSentiment:") for s, _ in test]
cases += [encode("Hello"), encode("A journey of"), encode(" good" * 64)]
assert len(cases[-1]) == 64 and len(cases[-3]) == 1
model = Predictor(backend, root)
for bad in ([], [1] * 65):
    try:
        model.logits(bad)
    except ValueError:
        continue
    raise AssertionError("Expected length error")

scores = np.stack([model.logits(ids) for ids in cases])
assert scores.shape == (len(cases), 100352) and np.isfinite(scores).all()
answers = [y for _, y in test]
binary = scores[: len(test), [8389, 6928]].argmax(1)
correct = int((binary == answers).sum())
assert (
    correct == json.loads((root / "metrics.json").read_text())["v2"]["legacy"]["binary"]
)
if backend == "safetensors":
    np.save(ref, scores)
baseline = np.load(ref)
diff = np.abs(scores - baseline)
matches = int((scores.argmax(1) == baseline.argmax(1)).sum())
print(backend, matches, len(cases), float(diff.max()), flush=True)
assert matches == len(cases) and diff.max() < 0.08
report = root / "validation.json"
results = {} if backend == "safetensors" else json.loads(report.read_text())
results[backend] = {
    "prompts": len(cases),
    "top1_matches": matches,
    "max_abs_error": float(diff.max()),
    "mean_abs_error": float(diff.mean()),
    "original_24_correct": correct,
}
report.write_text(json.dumps(results, indent=2) + "\n")
