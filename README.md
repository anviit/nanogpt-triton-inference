> This project is a systems-level inference demo built on top of nanoGPT
> by Andrej Karpathy. All core model code credit belongs to the original
> nanoGPT project.

# nanogpt-triton-inference

This project demonstrates **model-level LLM inference optimization** by integrating a
custom **Triton-based causal attention kernel** into a minimal GPT-2 implementation
(nanoGPT), and measuring end-to-end throughput during autoregressive generation.


## Related Project
▶️ **GPU-Efficient LLM Inference Engine (Triton)**  
[`anviit/triton-int8-inference`](https://github.com/anviit/triton-int8-inference)

The engine provides a forward-only Triton causal attention kernel that is
integrated here without modification to validate model-level inference gains.



---

## Motivation

LLM inference on constrained GPUs is often **memory-bound and kernel-inefficient**.
While PyTorch provides highly optimized primitives, attention remains a dominant
bottleneck due to large intermediate tensors and kernel launch overhead.

The goal of this project is to answer a practical systems question:

> *Does a custom Triton attention kernel provide measurable gains at the model level,
> not just in isolation?*

---

## Setup & Constraints

- Model: GPT-2–style transformer (nanoGPT)
- Task: Autoregressive text generation
- Dataset: Character-level Shakespeare (control workload)
- GPU: Single consumer GPU (≤ 6–8 GB VRAM)
- Precision: fp16 inference
- Scope:
  - Inference only (no backward)
  - No changes to weights or training objective
  - Attention kernel replacement only

---

## Baseline

Baseline inference uses **standard PyTorch attention** inside nanoGPT.

### Model Configuration
- Layers: 4
- Heads: 4
- Embedding dim: 256
- Head dim: 64
- Parameters: ~3.16M

### Baseline Performance

Median of 5 interleaved runs (RTX 4050 Laptop, fp16, 200 generated tokens):

| Metric | Value |
|------|------|
| Tokens / second | **~566** (range 464–593) |
| Peak VRAM | **45.24 MB** |

---

## Optimization: Triton Causal Attention

The PyTorch attention implementation inside `CausalSelfAttention.forward()` was replaced
with a **forward-only Triton kernel** implementing:

- Blocked QKᵀ
- In-kernel softmax
- Causal masking
- Fused V projection
- No attention matrix materialization

The model architecture, weights, and generation loop were left unchanged.

---

## Results (Model-Level)

Median of 5 interleaved runs on an RTX 4050 Laptop (fp16, 200 generated tokens):

| Metric | PyTorch Attention | Triton Attention |
|------|------------------|------------------|
| Tokens / second | ~566 (464–593) | ~491 (460–566) |
| Speedup | – | **~0.87× (no gain)** |
| Peak VRAM | 45.24 MB | 45.24 MB |

### Key Observations

- **No throughput improvement at this model size.** Run-to-run variance on this
  laptop GPU is ±10–20%, and the Triton path was on average slower. An earlier
  version of this README reported +6% from a single run; that did not hold up
  under repeated measurement.
- The model is tiny (4 layers, 256-dim, ~3M params), so generation is dominated by
  kernel-launch and Python overhead. A custom attention kernel can't help there.
- Peak VRAM is unchanged, as embeddings and KV activations dominate at this scale.
- The kernel's gains show up at larger batch/sequence sizes: see
  [`triton-int8-inference`](https://github.com/anviit/triton-int8-inference)
  for 2.0–4.9× attention-level speedups.

---

## Engineering Decisions & Tradeoffs

- **Fixed head dimension (64)** was enforced to match the Triton kernel design.
- No FlashAttention parity was attempted.
- Linear layers were not quantized in this demo to isolate attention effects.
- Profiling relied on latency, VRAM metrics, and PyTorch profiler (WSL environment).

---

## What This Demonstrates

- Integration of **custom GPU kernels into a real transformer model**
- Systems-level thinking: aligning model configuration with kernel constraints
- Honest benchmarking under controlled conditions
- Separation of concerns between:
  - inference engine development
  - model-level validation

---

## Related Work

This demo builds on a standalone inference engine project implementing:
- Triton causal attention
- Weight-only INT8 linear layers
- End-to-end mini transformer benchmarking

---

## Summary

This project integrates a custom Triton attention kernel into a real transformer
and measures it honestly: at GPT-2-small-scale toy size the kernel gives no
end-to-end gain, because attention is not the bottleneck there.
