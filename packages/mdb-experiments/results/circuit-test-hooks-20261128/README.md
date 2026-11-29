# circuit test: layer-call counting hooks foreign vs own, real models on GPU (2026-11-28)

**Question.** Commit cd4431f marked the hooks that `mdb.analysis.circuit_test._Calls` registers with
`saturn_pub.core.own_hook`. Without the mark, `DecoderAdapter._foreign_hooks` sees them as foreign
and `DecoderAdapter._cache` fills the native K/V cache through `DynamicCache.update`, which copies,
on every layer transition. On a real model on GPU, how much does the mark change the wall time
per `circuit test`, the K/V bytes copied, the number of cache-update calls and peak GPU memory? Are
the margins and verdicts the same?

## Setup

- Backend: mrun scheduler, host gpuhost, NVIDIA GeForce RTX 4080 (16 GB), CUDA 13.0, torch
  2.13.0+cu130, transformers 5.13.1, Python 3.14.6. Eager attention, bf16 weights (`load_local`).
- Source: saturn-pub `482f8de2` (branch mdb-0.3-prep). `src/` and `packages/mdb/src/` are identical
  to 9c10aa6; 482f8de only adds a test file. Payload = `hooks_gpu.py` + `run.sh` + both source trees
  (`submit.sh`).
- Models: `/data/a/llm-models/Qwen2.5-0.5B` (24 layers, 2 KV heads x 64) and
  `/data/a/llm-models/Qwen3-0.6B-Base` (28 layers, 8 KV heads x 128).
- Prompts: a shared filler prefix, then " Question: The Eiffel Tower is located in the city of"
  (clean, the reference) / "... The Colosseum ..." (corrupt, the tested run). Total length 32 and
  256 tokens. Consumer `M[ Paris, Rome]` at the last row. The circuit is built once per context
  (`top=3 depth=2`) and tested against the clean run.
- Arms. **own** = current code. **foreign** = `saturn_pub.core.own_hook` patched to the identity
  while the test runs, so the hooks `_Calls.__enter__` registers (it imports `own_hook` per call)
  carry no marker. That is the code before cd4431f. Same model load, prompts and circuit for both
  arms. Each arm gets one untimed warm-up test. Then 9 timed repeats per arm, interleaved
  (own/foreign, foreign/own, ...), with `torch.cuda.synchronize()` before and after each one.
  `torch.cuda.reset_peak_memory_stats()` runs before each test.
- Counters, all per test: `DynamicCache.update` calls and the bytes of K+V passed to them, in total
  and inside `_cache` (the fill copies). Also `_cache` calls and the K/V bytes handed to them,
  which own holds by reference and foreign copies.
- Jobs: smoke `job-0d2ee17eab37` (Qwen2.5-0.5B, ctx 32, 1 repeat; succeeded, 9.9 s,
  `result-smoke.json`). Real `job-f6e90ad5b151` (both models, ctx 32 and 256, 9 repeats; succeeded,
  105.8 s, mrun peak VRAM 1850 MB, `result.json`). Both JSON files were cut from the job logs
  (`logs/`). `mrun artifacts fetch` reported no published artifact for this job type.

## Verification that each arm was what it claims (measured)

Totals over the warm-up plus 9 repeats, per model and context:

- **own:** `_foreign_hooks` returned True 0 times and False 1564-1878 times. Every hook `_Calls`
  registered carried the marker (2400/2400 for Qwen2.5, 2800/2800 for Qwen3).
- **foreign:** `_foreign_hooks` returned True 1540-1850 times and False 0 times. None of the
  registered hooks carried the marker (0/2400, 0/2800).

All four (model, context) cells pass on both arms (`verification.*.ok`). In the timed repeats the
two arms make the same number of `_foreign_hooks` calls (= `_cache` calls: 155/154 for Qwen2.5,
185/184 for Qwen3). The extra False results in own (24 for Qwen2.5, 28 for Qwen3, one per layer)
all fall in own's warm-up, the first test after the circuit build. Their cause was not looked into.

## Numbers (measured, job-f6e90ad5b151, per circuit test, 9 repeats per arm)

| model | ctx | arm | median s | min-max s | update calls | K/V bytes copied by fills | peak GPU MB |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 32 | own | 0.6318 | 0.6278-0.6338 | 104 | 0 | 963.8 |
| Qwen2.5-0.5B | 32 | foreign | 0.6681 | 0.6639-0.6691 | 3824 | 60,012,544 (60 MB) | 963.8 |
| Qwen2.5-0.5B | 256 | own | 0.7148 | 0.7114-0.7176 | 104 | 0 | 983.4 |
| Qwen2.5-0.5B | 256 | foreign | 0.7513 | 0.7480-0.7529 | 3800 | 483,506,688 (484 MB) | 983.4 |
| Qwen3-0.6B-Base | 32 | own | 0.9531 | 0.9510-0.9576 | 126 | 0 | 1173.9 |
| Qwen3-0.6B-Base | 32 | foreign | 1.0033 | 1.0028-1.0052 | 5306 | 668,696,576 (669 MB) | 1173.9 |
| Qwen3-0.6B-Base | 256 | own | 1.8320 | 1.8267-1.8462 | 126 | 0 | 1358.2 |
| Qwen3-0.6B-Base | 256 | foreign | 1.8823 | 1.8805-1.8878 | 5278 | 5,392,019,456 (5.4 GB) | 1358.2 |

The 104 / 126 update calls in own are the model's own appends of the new row (53 KB / 516 KB). In
foreign, everything above that is fill copies. The counts and bytes were identical in every
repeat of an arm.

Median foreign/own: 1.057, 1.051, 1.053, 1.027. Saved per test: 36, 36, 50 and 50 ms.

Margins, ratios and verdict words were identical in both arms and every repeat (all four cells).
`full == ref` held bit for bit. Example, Qwen2.5-0.5B ctx 256: base -4.6875, ref 6.8125, ko 3.5,
keep 1.0625, faithfulness 0.5, knockout_share 0.712.

## Conclusion (measured)

On GPU the mark makes `circuit test` faster by 2.7-5.7% of its median wall time (36-50 ms per test)
on both models at both context lengths. The effect is outside run-to-run spread: in every cell the
slowest own repeat is faster than the fastest foreign repeat, over 9 interleaved repeats. It also
removes 3,700-5,200 `DynamicCache.update` calls and 60 MB-5.4 GB of K/V copying per test. Peak
GPU memory is unchanged to 0.1 MB, so the copies are transient. Results are bitwise identical.

Asserted, not measured: the saved time seems to follow the number of copy calls more than the
bytes copied. Going from ctx 32 to 256 multiplies the bytes copied by 8 but leaves the saving the
same (36 ms on Qwen2.5, 50 ms on Qwen3). 5.4 GB at RTX 4080 bandwidth would take about 15 ms, so
most of the cost is probably per-call kernel launch and allocation overhead. On a model with more
layers or a longer cache the absolute saving should grow, but that is not tested here. At these
sizes most of the test's time goes elsewhere.
