# SPDX-License-Identifier: MIT
"""Sprout V2 training core, rewritten for a synthetic single-step demonstration."""

import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


def matrix(outputs, inputs, scale=0.02):
    return mx.random.normal((outputs, inputs)) * scale


def project(x, weight):
    return x @ weight.astype(mx.bfloat16).T


class Decoder(nn.Module):
    def __init__(self, width, heads, depth):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.rotate = nn.RoPE(self.dim, traditional=False)
        self.attention_norm = nn.RMSNorm(width)
        self.ffn_norm = nn.RMSNorm(width)
        residual_scale = 0.02 / math.sqrt(2 * depth)
        self.qkv = matrix(3 * width, width)
        self.merge = matrix(width, width, residual_scale)
        self.expand = matrix(4 * width, width)
        self.reduce = matrix(width, 4 * width, residual_scale)

    def __call__(self, x):
        batch, length, width = x.shape
        packed = project(self.attention_norm(x), self.qkv)
        packed = packed.reshape(batch, length, 3, self.heads, self.dim)
        q, k, v = packed.transpose(2, 0, 3, 1, 4)
        context = mx.fast.scaled_dot_product_attention(
            self.rotate(q), self.rotate(k), v, scale=self.dim ** -0.5, mask="causal"
        )
        merged = context.transpose(0, 2, 1, 3).reshape(batch, length, width)
        x = x + project(merged, self.merge)
        hidden = nn.gelu_approx(project(self.ffn_norm(x), self.expand))
        return x + project(hidden, self.reduce)


class GPT(nn.Module):
    def __init__(self, vocab=9216, width=512, heads=8, depth=14):
        super().__init__()
        self.embedding = matrix(vocab, width)
        self.blocks = [Decoder(width, heads, depth) for _ in range(depth)]
        self.final_norm = nn.RMSNorm(width)

    def __call__(self, ids):
        x = self.embedding.astype(mx.bfloat16)[ids]
        for block in self.blocks:
            x = block(x)
        return project(self.final_norm(x), self.embedding)


def next_token_loss(model, tokens):
    # Each row contains T + 1 consecutive IDs, yielding T prediction targets.
    logits = model(tokens[:, :-1]).astype(mx.float32)
    return nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="mean")


def learning_rate(step):
    warmup = min(1.0, (step + 1) / 350)
    decay = 0.55 + 0.45 * math.cos(math.pi * step / 149604)
    return 0.00028 * warmup * decay


def make_step(model):
    optimizer = optim.AdamW(learning_rate=learning_rate(0), betas=(0.9, 0.95), weight_decay=0.1)
    differentiate = nn.value_and_grad(model, next_token_loss)

    def update(tokens, step):
        optimizer.learning_rate = learning_rate(step)
        loss, grads = differentiate(model, tokens)
        clipped, norm = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(model, clipped)
        mx.eval(loss, norm, model.parameters(), optimizer.state)
        return loss.item(), norm.item()

    return update


def smoke_test():
    # Only inspect V2 shapes; the gradient step uses a much smaller model.
    params = tree_flatten(GPT().parameters())
    assert sum(p.size for _, p in params) == 48_773_632
    del params
    mx.random.seed(42)
    model = GPT(vocab=64, width=64, heads=2, depth=2)
    tokens = mx.random.randint(0, 64, shape=(2, 17))
    assert model(tokens[:, :-1]).shape == (2, 16, 64)
    before = model.embedding
    update = make_step(model)
    loss, norm = update(tokens, step=0)
    assert math.isfinite(loss) and math.isfinite(norm) and norm > 0
    assert mx.any(model.embedding != before).item()
    print(f"Synthetic step OK: loss={loss:.4f}, gradient norm={norm:.4f}")


if __name__ == "__main__":
    smoke_test()
