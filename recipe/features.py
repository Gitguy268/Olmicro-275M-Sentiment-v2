"""Cache inputs of the final attention block on deduplicated UCI reviews."""

import hashlib
import random
import sys
import zipfile
from pathlib import Path

import torch
from legacy import test
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

base, archive, dest = map(Path, sys.argv[1:])
assert (
    hashlib.sha256(archive.read_bytes()).hexdigest()
    == "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
)
torch.set_num_threads(4)
tok = Tokenizer.from_file(str(base / "tokenizer.json"))


def encode(s):
    return tok.encode(f"Review: {s}\nSentiment:", add_special_tokens=False).ids


def key(s):
    return "".join(c for c in s.casefold() if c.isalnum())


rng = random.Random(42)
seen = {key(s) for s, _ in test}
data = [(encode(s), y, "legacy", "original") for s, y in test]
with zipfile.ZipFile(archive) as z:
    for source in ["amazon_cells", "imdb", "yelp"]:
        groups = [[], []]
        for line in (
            z.read(f"sentiment labelled sentences/{source}_labelled.txt")
            .decode()
            .strip()
            .split("\n")
        ):
            text, label = line.strip().rsplit("\t", 1)
            text = " ".join(text.split())
            ids = encode(text)
            if key(text) in seen or len(ids) > 64:
                continue
            seen.add(key(text))
            groups[int(label)].append(ids)
        for y, examples in enumerate(groups):
            rng.shuffle(examples)
            for i, ids in enumerate(examples):
                split = "test" if i < 100 else "dev" if i < 150 else "train"
                data.append((ids, y, split, source))
print(len(data), "examples including legacy", flush=True)
data.sort(key=lambda row: len(row[0]))
assert len({tuple(row[0]) for row in data}) == len(data)
model = AutoModelForCausalLM.from_pretrained(
    base, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
).eval()
cache = torch.zeros(len(data), 64, 640)


def capture(module, inputs):
    h = inputs[0]
    cache[start : start + len(h), : h.size(1)] = h


model.model.layers[-1].register_forward_pre_hook(capture)
with torch.no_grad():
    for start in range(0, len(data), 12):
        batch = data[start : start + 12]
        n = len(batch[-1][0])
        x = torch.tensor([ids + [100277] * (n - len(ids)) for ids, *_ in batch])
        model.model(x, use_cache=False)
        if start % 240 == 0:
            print(start, n, flush=True)
torch.save((cache, data), dest)
