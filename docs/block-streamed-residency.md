# Block-streamed residency: debug a model larger than the card

Block-streamed residency lets Saturn step a model whose weights do not fit in GPU memory. Frozen
weights stay in host memory and one native block is copied to the device at a time. It is a
debugging and inspection path, not a serving path.

All numbers on this page were measured by the maintainers. The research repository that holds
the runners and raw result files is not published.

## Language models

Every decoder family, the dedicated Qwen adapter, and Mamba take `residency="streamed"` (via
`load(path, residency="streamed", device="cuda")` or an adapter's `from_pretrained`/`tiny`). Frozen
weights stay in host memory and one native block -- embedding, each decoder/mixer layer, final
norm, lm_head -- is copied to the device at a time, so a 7B+ LM can be stepped and debugged layer
by layer on a 16 GB card. The key/value (Mamba conv/recurrent) cache stays resident on the
execution device; only frozen weights stream. The session API is unchanged
(capture/fork/Act/compare/commit/restore and fresh-process replay). Resident execution keeps the
historical zero-overhead path and byte-identical receipts; streamed execution adds a `residency`
field to the contract. Because `Tensor.to` is a byte-preserving move and `functional_call`
substitutes without mutating the module, **streamed output equals resident bitwise on the same
device wherever the model fits resident**. Rows measured fp32/bf16, `tf32` off, on an RTX 4080
(16 GB); exactness checks the 16-token greedy decode and a mid-layer fresh-process replay.

| Model | Adapter | Fits resident? | Streamed == native | Fresh-process replay | Peak VRAM (resident / streamed) |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B (fp32) | Decoder (qwen2) | yes | bitwise equal to resident (0.0 logit Δ), 16/16 greedy exact | exact | 1.90 GB / 0.53 GB (3.5x) |
| Qwen3-8B (bf16) | Decoder (qwen3) | not run resident (weights 15.26 GB of 15.54 GB usable) | 16/16 greedy exact vs accelerate CPU-offload reference | exact | — / 1.21 GB |

The 8 B weights alone (15.26 GB) take 98% of the 15.54 GB usable card (the result file's
`fits_resident: true` compares weight bytes to card memory only); a resident run was not attempted,
so there is no resident row to compare against. Streamed, its decode peaks at **1.21 GB**. For a
model compared without a resident run the reference is HF Transformers `generate` with
accelerate `device_map` CPU-offload (eager, same checkpoint and dtype, greedy) and the check is
exact equality of the generated token ids. Streaming trades speed for footprint: the per-layer
Python stepping over an external cache is already slower than a fused forward, and the host->device
copy adds more (0.5 tok/s for the streamed 8 B here). Streamed-vs-resident bitwise equality is
proven on tiny fixtures for all families (`tests/test_residency.py`) and on the resident-fitting
real model above.

## Transport options

Three options, all off by default, change only when and which bytes cross the bus:

- `pin_host=True` pins the host weights for asynchronous copies (CUDA only).
- `prefetch=True` (needs `pin_host`) copies the predicted next block on a side CUDA stream while
  the current one computes (modules under 4 MiB are copied inline).
- `host_embedding=True` gathers embedding rows in host memory instead of streaming the whole
  table.

The decoder and Qwen adapters take all three; Mamba takes `pin_host`. The `residency` contract
field records `prefetch` and `host_embedding` only when on. Measured by the maintainers on a
Qwen3-8B bf16 streamed decode: 0.685 tok/s without `prefetch`, 1.058 with it, 1.072 with
`host_embedding` as well; logits identical to pageable streaming.

## FLUX diffusion transformers

Diffusion adapters step the native FLUX transformer one projection / joint block / single block /
readout at a time with the native flow Euler update and VAE. A transformer that does not fit the
card runs block-streamed the same way: weights stay in host memory and one native block is
copied to the device at a time (`Flux2KleinAdapter` and `Flux1Adapter` take
`residency="streamed"` and `pin_host`). The measured FLUX rows, including streamed peak VRAM, are
in the [README's supported-models section](../README.md#diffusion-flux); see also
[FLUX diffusion families](diffusion-families.md).

The implementation is `saturn_pub.adapters._residency.BlockResidency`.
