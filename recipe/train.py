"""Fit rank-8 attention adapters and two output rows. Merge before scoring."""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

base, v1, features, out = map(Path, sys.argv[1:])
torch.set_num_threads(4)
torch.manual_seed(42)
x, data = torch.load(features, map_location="cpu", weights_only=True)
length = torch.tensor([len(row[0]) for row in data])
y = torch.tensor([row[1] for row in data])
splits = {
    s: torch.tensor([i for i, row in enumerate(data) if row[2] == s])
    for s in ("train", "dev", "test", "legacy")
}
assert [len(t) for t in splits.values()] == [2061, 300, 600, 24]
ids = torch.tensor([8389, 6928])
model = (
    AutoModelForCausalLM.from_pretrained(
        base, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
    )
    .eval()
    .requires_grad_(False)
)
block = model.model.layers[-1]
head = model.lm_head.weight
rows = nn.Parameter(head[ids].clone())
old = load_file(v1 / "model.safetensors")
assert all(
    torch.equal(p, old[k].float())
    for k, p in model.named_parameters()
    if k != "lm_head.weight"
)
v1_rows = old["lm_head.weight"][ids].float()
other = old["lm_head.weight"].float()
other[ids] = rows.detach()
assert torch.equal(other, head)
del other, old


class Adapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.a = nn.Linear(layer.in_features, 8, bias=False)
        self.b = nn.Linear(8, layer.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, h):
        return self.layer(h) + self.b(self.a(h))


attn = block.self_attn
adapters = {}
for name in ("q_proj", "v_proj"):
    adapters[name] = Adapter(getattr(attn, name))
    setattr(attn, name, adapters[name])
params = [p for p in attn.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(
    [{"params": params, "lr": 0.002}, {"params": [rows], "lr": 0.001}],
    weight_decay=0.01,
)


def logits(batch, labels):
    n = int(length[batch].max())
    h = x[batch, :n]
    mask = torch.full((n, n), -torch.inf).triu(1)
    z, _ = attn(
        block.input_layernorm(h),
        position_embeddings=None,
        attention_mask=mask[None, None],
    )
    # Only the last real position contributes to the supervised loss.
    h = (h + block.post_attention_layernorm(z))[
        torch.arange(len(batch)), length[batch] - 1
    ]
    h = h + block.post_feedforward_layernorm(block.mlp(block.ffn_layernorm(h)))
    h = model.model.norm(h)
    scores = F.linear(h, head)
    scores[:, ids] = F.linear(h, labels)
    return scores


@torch.no_grad()
def score(index, labels):
    exact = binary = loss = 0
    for b in index.split(64):
        z = logits(b, labels)
        target = ids[y[b]]
        exact += int((z.argmax(1) == target).sum())
        binary += int((z[:, ids].argmax(1) == y[b]).sum())
        loss += float(F.cross_entropy(z, target, reduction="sum"))
    return {"n": len(index), "top1": exact, "binary": binary, "loss": loss / len(index)}


history = []
best_loss = float("inf")
for epoch in range(1, 7):
    train = splits["train"]
    for b in train[torch.randperm(len(train))].split(32):
        optimizer.zero_grad()
        loss = F.cross_entropy(logits(b, rows), ids[y[b]])
        loss.backward()
        nn.utils.clip_grad_norm_(params + [rows], 1.0)
        optimizer.step()
    dev = score(splits["dev"], rows)
    history.append(dev)
    print(epoch, dev, flush=True)
    if dev["loss"] < best_loss:
        best_loss = dev["loss"]
        best_epoch = epoch
        best_rows = rows.detach().clone()
        delta = {
            name: (a.b.weight @ a.a.weight).detach() for name, a in adapters.items()
        }

for name, a in adapters.items():
    setattr(attn, name, a.layer)


def evaluate(labels):
    test = splits["test"]
    results = {s: score(splits[s], labels) for s in ("test", "legacy")}
    for source in ("amazon_cells", "imdb", "yelp"):
        results[source] = score(
            torch.tensor([i for i in test.tolist() if data[i][3] == source]), labels
        )
    return results


report = {
    "train": len(train),
    "epochs": history,
    "selected_epoch": best_epoch,
    "seed": 42,
    "trainable": sum(p.numel() for p in params + [rows]),
    "base": evaluate(head[ids]),
    "v1": evaluate(v1_rows),
}
state = load_file(base / "model.safetensors")
for name, d in delta.items():
    key = f"model.layers.9.self_attn.{name}.weight"
    w = getattr(attn, name).weight
    state[key] = (w + d).to(state[key].dtype)
    w.copy_(state[key])
state["lm_head.weight"][ids] = best_rows.to(state["lm_head.weight"].dtype)
report["v2"] = evaluate(state["lm_head.weight"][ids].float())
print(json.dumps(report, indent=2))
out.mkdir(parents=True, exist_ok=True)
save_file(state, out / "model.safetensors", metadata={"format": "pt"})
for name in [
    "config.json",
    "configuration_olmicro.py",
    "modeling_olmicro.py",
    "tokenizer.json",
    "tokenizer_config.json",
]:
    shutil.copyfile(base / name, out / name)
(out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
