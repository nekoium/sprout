# Sprout

We trained a 48.8M-parameter language model from scratch on a Mac Studio using text from 791 EPUBs. It reached a test perplexity of **3.091**. Yet in one 64-character continuation, **28 of 61** four-character windows repeated earlier text. How can both be true?

[Explore the interactive training timeline (in Chinese)](https://nekoium.com/sprout/) · [Download the V2 Best checkpoint and vocabulary](https://github.com/nekoium/sprout/releases/tag/v2-best)

## Two ways to test a language model

### 1. Predict the next token given the original text

During evaluation, the model always sees the original prefix. We sampled evenly spaced windows, computed mean cross-entropy, and exponentiated it to get perplexity. We used 32 batches for validation and up to 256 for testing. These are estimates from sampled windows, not a score over every token.

| V2 checkpoint | Validation loss | Test perplexity |
| --- | ---: | ---: |
| After vocabulary expansion, before training | 1.7787 | — |
| Step 142,500 · released checkpoint | 1.0102 | 3.091 |
| Step 149,604 · end of epoch 2 | 1.0089 | — |

We validated at step 50, every 2,500 steps, and at each epoch boundary. We only replaced the saved checkpoint when validation loss improved by more than 0.002. That’s why the final step scored slightly better but the test run used step 142,500.

**What this score leaves out:** The held-out passages came from books also used for training. The score does not measure generalization to unseen books. Only 2.64% of test tokens were individual Han characters, which also occur in Japanese. This test tells us little about Chinese writing quality.

### 2. Let the model write its own context

During generation, the model conditions on its own choices. Once it repeats a phrase, that repetition becomes part of the next prediction’s context.

We ran the released checkpoint in a browser using FP32 WebAssembly inference. We held the Japanese prompt, seed (42), and top-k (40) fixed and varied temperature and repetition penalty. Before sampling, we adjusted each distinct token from the last 64 generated tokens once: divide nonnegative logits by the penalty and multiply negative logits by it. A penalty of 1.00 changes nothing.

All four runs reached 64 tokens, each decoding to 64 characters. We slid a four-character window over each continuation, one Unicode code point at a time, counting every window that had appeared before. Windows could overlap. We excluded the prompt.

| Temperature | Penalty 1.00 | Penalty 1.30 |
| --- | ---: | ---: |
| 0.20 | 28 / 61 | 3 / 61 |
| 0.85 | 3 / 61 | 0 / 61 |

These four runs describe one prompt and one seed. Fewer repeats don’t establish better coherence or rule out memorization. The online exhibit replays the positions of repeated windows; it does not run live inference.

## How we trained Sprout

V1 started from random weights and ran for 3,830 steps. For V2, we expanded the vocabulary from 8,192 to 9,216 entries, initialized the new embedding rows randomly, retained all existing weights, and reset AdamW. Step numbers above start at the V2 transition.

Each training window contained 513 consecutive tokens. The first 512 were inputs and the last 512 were targets. A causal mask prevented each position from attending to future tokens. We shuffled windows each epoch, giving a subset priority in the first epoch. Each update used 16 sequences, or 8,192 prediction targets. V2 ran for two epochs of 74,802 steps each in about 15 hours and 11 minutes. Prediction targets count repeated passes over the corpus.

| Component | V2 configuration |
| --- | --- |
| Decoder | 14 Transformer blocks, width 512, context 512 tokens |
| Attention | 8 heads × 64 dimensions, RoPE on queries and keys, scale 1/8 |
| Feed-forward | 512 → 2,048 → 512, approximate GELU, bias-free projections |
| Normalization | RMSNorm before each residual branch and after the final block |
| Output | Tied input embeddings and output projection; 48,773,632 trainable parameters |
| Precision | MLX, bfloat16 embeddings and projections, float32 logits for cross-entropy |
| Optimizer | AdamW, β₁ = 0.9, β₂ = 0.95, weight decay 0.1, gradient norm clipped to 1 |

The learning rate combines warmup and cosine decay, with `s` starting at zero:

```text
0.00028 × min((s + 1) / 350, 1) × (0.55 + 0.45 × cos(π × s / 149604))
```

## Run a training step on synthetic data

[train.py](train.py) is a compact rewrite of the MLX training core. `GPT()` defaults to the V2 architecture. `next_token_loss` shifts inputs and targets by one token. `make_step(model)` creates an update function that retains AdamW state across calls.

In a fresh Python environment, choose the MLX package for your platform:

```sh
# macOS on Apple silicon
python -m pip install mlx==0.33.0
# On Linux CPU, use this instead: python -m pip install 'mlx[cpu]==0.33.0'
python train.py
```

The smoke test checks the full parameter count from tensor shapes, then updates a small randomly initialized model (2 layers, width 64, 2 heads, vocabulary size 64). Two rows of 17 random IDs yield 16 targets each. It checks the output shape, finite loss and gradient norm, and that the tied embedding changes. We tested this on Linux CPU with MLX 0.33.0.

The script reads no training data and saves no weights. It omits encoding, V1 migration, window ordering, the full training loop, validation, and checkpoint selection. It tests the update, not the published training metrics.

Run `node check.mjs` without dependencies to verify the parameter count and the table of repeated windows against recorded end positions. The script can also count repeats in your own strings. It does not run the model or reconstruct the continuations.

## Release and scope

The [V2 Best release](https://github.com/nekoium/sprout/releases/tag/v2-best) includes the original FP32 weights, vocabulary, checksums, and a parameter-name mapping for `train.py`. We do not distribute the book list, corpus, prompts, or generated samples. Data rights and memorization risks require separate review. The [MIT license](LICENSE) applies only to the original code, not to the model or training data.
