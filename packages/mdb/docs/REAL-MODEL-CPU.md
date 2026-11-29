# A first session on a real model, on CPU

The README's hello world runs on a random tiny model whose numbers mean nothing. This page is the
next step: the same REPL on a small real model, Qwen3-0.6B, on a laptop CPU, with a question whose
answer you can check. It needs the `autoregressive` extra and nothing else.

Measured on a developer's laptop (Apple M3 Pro, 18 GB, macOS 15.6, torch 2.14.0, transformers
5.14.1, bf16, CPU): a session that loads the model, prints the logits and steps one token took 6.7 s
and 1.9 GB resident; the whole session below took 14.4 s wall and peaked at 2.9 GB resident (`whatif`
evaluates float64 bounds).

## Get the model

mdb never downloads. Put Qwen3-0.6B in the Hugging Face cache once (1.4 GB):

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
```

`mdb engine qwen3-0.6b` then finds it by name. A cache entry that holds only a config.json is
refused by name, so finish the download first.

## The session

```sh
mdb engine qwen3-0.6b "The capital of France is"
```

The prompt is tokenized and prefilled; the cursor stops at the first port of the last row
(`t4`, the token " is"). The commands below are typed at the `(mdb)` prompt (or put in a file and
passed with `--script FILE`). The output is pasted from that run.

### What does the model answer?

```
(mdb) until logits
t4.logits  logits = lm_head(fn)
(mdb) print logits top=5
t4.logits  bfloat16 [1, 151936]  (batch, vocab)
  norm 1485.1 min -13.938 max 17.375 mean -2.3484 abs_max 17.375 [measured]
  top: [0,12095] 17.375 " Paris", [0,7407] 14.25 " located", [0,279] 14 " the", [0,1112] 13.688 "...", [0,30743] 13.5 " ____" [measured]
  pointer occurrence ~stepped sha256 dbf30e37d5a8bbb8
```

" Paris" is token 12095. " Rome" is token 21718 (see the Italy run below), so the margin
`M[12095,21718]` is logit(" Paris") minus logit(" Rome").

### Why Paris and not Rome?

There is no `why` verb; `explain` is the place to start. It splits the margin exactly into what
each layer's attention and MLP wrote (middle layers cut here; the REPL prints all 28):

```
(mdb) explain M[12095,21718]
explain t4.M[12095,21718]  native 4.75 [measured P19]  float64 4.733 [derived-exact P19]  eta 0.017016 [measured P19]
  embedding          0.0052553 [derived-exact P19]
  L0.attn            -0.00046774 [derived-exact P19]
  L0.mlp             0.069301 [derived-exact P19]
  ...
  L21.attn           0.48021 [derived-exact P19]
  L21.mlp            1.1243 [derived-exact P19]
  L22.attn           0.78187 [derived-exact P19]
  L22.mlp            0.82779 [derived-exact P19]
  L23.attn           0.070288 [derived-exact P19]
  L23.mlp            2.2187 [derived-exact P19]
  L24.attn           0.32483 [derived-exact P19]
  L24.mlp            0.38849 [derived-exact P19]
  L25.attn           0.73294 [derived-exact P19]
  L25.mlp            0.54085 [derived-exact P19]
  L26.attn           1.2711 [derived-exact P19]
  L26.mlp            -1.5915 [derived-exact P19]
  L27.attn           -0.16143 [derived-exact P19]
  L27.mlp            -3.5493 [derived-exact P19]
  ~residual_rounding -0.029497 [measured P01]  scale 2.309 [bound P19] k 1 within
  ~unlisted          0 [derived-exact P19]
  ~final_norm        0.0016711 [measured P19]  scale 6.4116 [derived-exact P19] k 2 within
  ~head              0.015345 [measured P19]  scale 0.10002 [bound P19] k 1 within
  listed_sum 4.7625 [derived-exact P19]  closure -8.8818e-16 [derived-exact P19]
```

The rows sum to the native margin 4.75 up to the measured rounding terms (closure -8.9e-16).
Layers 20-26 write +8.1 of it together; L27's MLP takes 3.5 back. These are the terms of an
exact accounting of the margin, not effects of removing a layer: for that, edit.

### What if layer 14's MLP wrote nothing?

`whatif` seals a prediction of the change, measures the edit natively, then puts the session back
where it was. Run it before `until logits` (the cursor must not be past the edited port for the
`pending` mode shown here; past it, `whatif` rewinds):

```
(mdb) until L14.m
t4.L14.m  m = W_down f  {P14}
(mdb) whatif L14.m = 0 scale --consumer M[12095,21718]
whatif t4.L14.m scale 0 [supplied] -> t4.M[12095,21718]  (mode pending, record 63c4d16c3662c5da)
  sealed  linear ΔM = -0.92787 [derived-local P14]   exact ΔM = -1.3952 [derived-exact]  (worst-case rounding interval not informative from t4.L15.s (interval 29.7 >= |x| 14); not carried past t4.L16.p (score interval 3.07e+142 at |s| 17.4: the softmax worst case exp(2*3.07e+142) is beyond float64))  (operands forecast from t4.L14.m)   emulated ΔM = -1.4375 [derived-exact]
  native  ΔM = -1.4375 [measured]   (base 4.75 [measured] -> edited 3.3125 [measured])
  error split (P20): linear -0.92787 [derived-local P14] + nonlinear -0.46738 [derived-exact P20] + operands 0 [derived-exact P20] + realisation 0 [derived-exact P20] + rounding effect -0.042252 [derived-exact P20] (worst-case rounding interval not informative from t4.L15.s (interval 29.7 >= |x| 14); not carried past t4.L16.p (score interval 3.07e+142 at |s| 17.4: the softmax worst case exp(2*3.07e+142) is beyond float64)) + residual 0 [measured P20]
  verdict (P20): effect  native ΔM -1.4375 [measured P20] = 12 spacings, emulated ΔM -1.4375 [derived-exact P20], residual 0 [measured P20] = 0 spacings; exact ΔM (written value, measured operands) -1.3952 [derived-exact P20]; floor 0.125 [supplied P20] = 1 bfloat16 spacing (supplied)
  edited run stages [per-stage bound, not a chain bound]: each stage within its own rounding bound on native operands: 276/276 (worst |native - identity|/bound 0.996 at t4.L15.r); 1 not checked
  base run stages [per-stage bound, not a chain bound]: each stage within its own rounding bound on native operands: 276/276 (worst |native - identity|/bound 0.996 at t4.L14.h_out)
  session unchanged at t4.L14.m  (5 moves, restored)
```

Reading it: zeroing L14's MLP output lowers the margin from 4.75 to 3.3125 (measured). The
bf16 emulation predicted that exactly (residual 0); the first-order (linear) term alone would have
said -0.93. The worst-case rounding interval grows too fast through 28 layers to be useful (the
`3.07e+142` is that interval, labelled not informative); the per-stage check underneath says every
native step it re-evaluated matched its identity within its own rounding bound. The one stage
not checked is L14.m itself, which the edit wrote.

### Where does the answer enter the last row?

A clean/corrupt patch: run the Italy prompt, then copy the France run's residual stream `h` into
the Italy run at the last row, one layer at a time, and measure the margin each time:

```
(mdb) start name=corrupt The capital of Italy is
run corrupt
t4.L0.h  h = layer input (residual stream)  {P01}
(mdb) until logits
t4.logits  logits = lm_head(fn)
(mdb) print logits top=3
t4.logits  bfloat16 [1, 151936]  (batch, vocab)
  norm 1889.3 min -16.5 max 18.375 mean -3.5498 abs_max 18.375 [measured]
  top: [0,21718] 18.375 " Rome", [0,47506] 15.625 " Florence", [0,7407] 14.562 " located" [measured]
  pointer occurrence ~stepped sha256 0b006035f2c2a087
(mdb) sweep h layers=0:28 = main --consumer M[12095,21718]
sweep plan: 28 cells (1 rows x 28 layers), 406 layer calls planned (base 0, cells 406; cap 50000)
sweep h = main:h -> M[12095,21718]  (28 cells; base -9.1875 [measured])
     t4
    ·is
L0    0
L1    .
...
L17   .
L18  +1
L19  +1
L20  +1
L21  +7
L22  +8
L23  +9
L24  +9
L25  +9
L26  +9
L27  +9
cell: tenths of max |Δ| 13.688 [measured] (9 caps); '.' < 1/20, '0' exact
  top |Δ|: t4.L27 13.688 [measured], t4.L26 12.438 [measured], t4.L24 12.125 [measured], t4.L25 12.125 [measured], t4.L23 12.062 [measured], t4.L22 11.062 [measured], t4.L21 9.0625 [measured], t4.L19 1 [measured]
  nulls: 1 cells no effect (1 donor; 0 informative)
  cost: 406 layer calls (planned 406), 56 probes, 56 other transitions [measured] (wall time in the result: cost.seconds)
  session unchanged at t4.logits
```

`main` is the first run (the France prompt). On the Italy prompt the margin is -9.19 (Rome
wins). Patching the last row's `h` from France changes it by less than 1/20 of the largest change
up to layer 17, and by +9.06 to +13.69 from layer 21 on, enough to flip the answer to Paris. Up
to layer 17 the last row alone does not yet carry the country; `sweep PORT rows=R0:R1 ...`
patches earlier rows too (not run here).

## Where to go next

- The verb table and the predictions section of the [README](../README.md) (`forecast`,
  `verify`, `reads`, `symbols`, `circuit`).
- `--project DIR` keeps checkpoints across processes (`checkpoint NAME`, then `restart NAME` or
  `start from=NAME` in a later session).
- The examples in [../examples](../examples/README.md); 01-07 use larger models on a GPU.
