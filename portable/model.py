"""Olmicro-275M full-prefix inference. Inputs are token IDs in a single sequence."""

import math

import numpy as np


def forward(ops, weights, ids, index, length):
    """Emit the same operators for MLX, NumPy and ONNX."""
    c = ops.constant

    def linear(x, name):
        return ops.matmul(x, ops.transpose(weights[name + ".weight"], (1, 0)))

    def norm(x, name, eps=1e-6):
        return x * ops.rsqrt(ops.mean(x * x) + c(eps)) * weights[name + ".weight"]

    def silu(x):
        return x * ops.sigmoid(x)

    def heads(x, d):
        return ops.transpose(ops.reshape(x, (length, 8, d)), (1, 0, 2))

    def merge(x):
        return ops.reshape(ops.transpose(x, (1, 0, 2)), (length, -1))

    def transpose_keys(x):
        return ops.transpose(x, (0, 2, 1))

    positions = np.arange(length)
    lower = positions[:, None] >= positions[None, :]
    mask = c(lower.astype("float32"))
    strict = c(np.tril(np.ones((length, length), np.float32), -1))
    eye = c(np.eye(length, dtype=np.float32))
    x = norm(
        ops.take(weights["model.embed_tokens.weight"], ids, 0) * c(math.sqrt(640)),
        "model.embed_norm",
    )
    for layer in range(10):
        p = f"model.layers.{layer}."
        h = norm(x, p + "input_layernorm")
        if layer in (4, 9):
            a = p + "self_attn."
            q = norm(heads(linear(h, a + "q_proj"), 128), a + "q_norm")
            k = norm(heads(linear(h, a + "k_proj"), 128), a + "k_norm")
            v = heads(linear(h, a + "v_proj"), 128)
            scores = ops.matmul(q, transpose_keys(k)) * c(128**-0.5)
            scores = scores + c(np.where(lower, 0, -1e9).astype("float32"))
            z = merge(ops.matmul(ops.softmax(scores), v)) * ops.sigmoid(
                linear(h, a + "attn_gate")
            )
        else:
            a = p + "linear_attn."

            def conv(letter, dim, h=h, a=a):
                u = linear(h, a + letter + "_proj")
                filt = ops.reshape(weights[a + letter + "_conv1d.weight"], (dim, 4))
                taps = []
                for tap in range(4):
                    src = positions - (3 - tap)
                    shifted = ops.take(u, c(src.clip(min=0)), 0)
                    coef = ops.take(filt, c(np.int64(tap)), 1)
                    taps.append(
                        shifted * coef * c((src >= 0).astype("float32")[:, None])
                    )
                return heads(silu(taps[0] + taps[1] + taps[2] + taps[3]), dim // 8)

            q, k, v = conv("q", 1024), conv("k", 1024), conv("v", 2048)
            q = q * ops.rsqrt(ops.sum(q * q) + c(1e-6)) * c(128**-0.5)
            k = k * ops.rsqrt(ops.sum(k * k) + c(1e-6))
            gate = linear(h, a + "a_proj") + weights[a + "dt_bias"]
            g = ops.softplus(gate) * (c(-1.0) * ops.exp(weights[a + "A_log"]))
            g = ops.transpose(ops.cumsum(g, 0), (1, 0))
            decay = (
                ops.exp(ops.minimum(ops.expand(g, 2) - ops.expand(g, 1), c(0.0))) * mask
            )
            beta = ops.expand(
                ops.transpose(ops.sigmoid(linear(h, a + "b_proj")) * c(2.0), (1, 0)), 2
            )
            step = ops.matmul(k * beta, transpose_keys(k)) * decay * strict * c(-1.0)
            # Invert the unit triangular system in successively larger blocks.
            # Disjoint diagonal blocks can be updated together without subtracting large powers.
            accum = eye
            width = 1
            while width < length:
                groups = positions // width
                cross = (groups[:, None] == groups[None, :] + 1) & (
                    groups[:, None] % 2 == 1
                )
                bridge = step * c(cross.astype("float32"))
                accum = accum + ops.matmul(ops.matmul(accum, bridge), accum)
                width *= 2
            z = ops.matmul(
                ops.matmul(q, transpose_keys(k)) * decay, ops.matmul(accum, v * beta)
            )
            z = merge(norm(z, a + "o_norm", 1e-5)) * silu(linear(h, a + "g_proj"))
        x = x + norm(linear(z, a + "o_proj"), p + "post_attention_layernorm")
        h = norm(x, p + "ffn_layernorm")
        m = p + "mlp."
        f = linear(
            silu(linear(h, m + "gate_proj")) * linear(h, m + "up_proj"), m + "down_proj"
        )
        x = x + norm(f, p + "post_feedforward_layernorm")
    return linear(norm(ops.take(x, index, 0), "model.norm"), "lm_head")
