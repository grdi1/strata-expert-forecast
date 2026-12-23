# Expert forecast (SECC / M6)

This branch adds a learned forecaster to Strata's adaptive expert cache. Stock Strata keeps the experts that were used most in
the recent past on the GPU. Here a small neural network reads the model's own state and predicts which experts the next 64
decode windows will use, and the cache swaps experts in before they are needed. Fewer experts are then missing from the GPU. A
missing one is computed on the CPU or read over PCIe, which is what limits decode speed when a mixture-of-experts model does not
fit in graphics memory.

Two names appear in the code, the flags and the logs:

- **SECC**: speculative expert cache controller, the adaptive tier choosing its swaps from a forecast.
- **M6**: the learned forecaster behind it, the sixth design tried.

Speed measurements, the training code and the designs that did not work are in the companion repository, `moe-expert-forecast`.

## How it works

1. After every verify window the engine hands the forecaster the experts that window routed and the model's last hidden state.
2. For every (layer, expert) pair the forecaster predicts how many of the coming windows will use it, in four ranges: the next
   window, windows 2-4, 5-16 and 17-64.
3. In each round of the adaptive tier (`--adapt-every`) a controller compares the value of experts outside the GPU cache with the
   value of those inside it, and picks at most `--secc-m6-budget` swaps whose gain is above the model file's threshold.
4. The asynchronous tier copies those experts beside decoding and marks them resident at a window boundary.

The forecaster runs on one CUDA device. If anything it needs is missing, the engine prints one line that starts with
`SECC M6 off` and runs without it.

## Does it change the output?

It does not touch the model. The weights, the routing, the logits, the sampling and the acceptance test for drafts are the
same, and every emitted token comes from the target model's own output. The forecaster only decides where an expert's weights
are kept.

That is not the same as bit-identical output. An expert on the GPU and the same expert on the CPU round their inputs
differently: for K-quant files the CPU uses ggml's `Q8_K` format (one scale per 256 values) and the GPU decode kernels use `Q8_1`
(one scale per 32 values). The low-order digits therefore depend on where an expert runs, and a near-tie between two tokens can
go the other way. Stock Strata's cache and adaptive tier have the same property; neither placement is the reference. The size of
this effect was not measured for this branch. [QUANTS.md](QUANTS.md) reports it for whole backends.

**Set `STRATA_ROUTE_TAIL_SKIP=0`.** With Strata's CUDA default of 7, an expert that is missing from the GPU and that every token
of a window routes at rank 7 or lower is skipped, not computed. The output then depends on what the cache holds, for the stock
tier and the forecaster alike. Leave `STRATA_ROUTE_PRIOR` at 0 for the same reason.

## Build

CUDA only. The forecaster is part of the normal engine build ([SOURCE_INSTALL.md](SOURCE_INSTALL.md)):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata -j8
```

Tests (no model, Python or download needed; the `cuda` ones need a GPU):

```bash
cmake -S . -B build-tests -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DSTRATA_BUILD_TESTS=ON
cmake --build build-tests -j8
ctest --test-dir build-tests -R 'secc_|fs_prepass' --output-on-failure
```

## Run

You need a trained model file (`.seccf2.bin`) that matches the pack: the same model, number of layers and number of experts.
Merge these fields into a run config that already works for the pack; this is not a complete config.

One card:

```json
{
  "gpu": 0,
  "args": [
    "--adapt-async", "1",
    "--adapt-every", "1",
    "--secc-m6", "/path/to/forecaster.seccf2.bin",
    "--secc-m6-mode", "apply",
    "--secc-m6-budget", "96",
    "--secc-m6-pairing", "card"
  ],
  "env": {
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_ROUTE_PRIOR": "0",
    "STRATA_M6_PICK_INLINE": "1",
    "STRATA_M6_PICK_AHEAD": "1"
  }
}
```

Two cards: the same `args` and `env`, with a layer split ([MULTI_GPU.md](MULTI_GPU.md)):

```json
{
  "gpu": [0, 1],
  "layer_split": "auto"
}
```

Start with `--secc-m6-mode shadow`: the forecaster runs and logs its choices, and the stock tier still decides.

### Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--secc-m6 PATH` | none | The model file. |
| `--secc-m6-mode` | `off` | `off`, `shadow` (forecast and log only) or `apply` (the forecaster picks the swaps). |
| `--secc-m6-device N` | 0 | The CUDA device it runs on. |
| `--secc-m6-warmup N` | 256 | Windows after a start in which the stock choice stands while the usage averages fill. |
| `--secc-m6-budget N` | min(`--adapt-swaps`, 96) | Most swaps per round. |
| `--secc-m6-pairing` | `layer` | `layer`: an expert replaces one of its own layer. `card`: it may replace any expert of the same size on the same card. |
| `--secc-m6-r2 IN,OUT` | `0,0` | Weights of the near range (windows 2-4) for experts coming in and going out. |
| `--secc-m6-log PATH` | `<dump-routing>.m6` | One binary record per round, when `--dump-routing` is given. Format: `include/strata/core/secc_m6_engine.hpp`. |

It needs `--serve`, serial verify windows (no `--pipeline-windows 2`, no `--batch`) and `--adapt-async 1`.

### Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `STRATA_M6_PICK_INLINE=1` | off | Arena mode: a round's choice is made at its first window boundary, so its swaps land one window later. |
| `STRATA_M6_PICK_AHEAD=1` | off | With `PICK_INLINE`: the choice runs on its own thread while the engine commits and drafts. `2` starts it one window earlier, from older routing. Ignored for a model with the draft option. |
| `STRATA_M6_FAST_SELECT=0` | on | Uses the reference selection for card pairing. Same list, slower. |
| `STRATA_M6_WINREC=PATH` | off | One text row per decode window: times, copies issued and landed, misses. |
| `STRATA_SECC_PROF=1` | off | Host time spent in the trace and forecast hooks, printed after each request. |
| `STRATA_ARENA_SPLIT_ASYNC=0` | on | Goes back to the blocking tier for an arena on a layer split. |
| `STRATA_ARENA_THP_MARGIN_GIB=N` | larger of 4 GiB and 1/16 of the arena | Free 2 MiB blocks to leave unused when the arena can only partly use huge pages. |
| `STRATA_ARENA_THP_PARTIAL=0` | on | Any value turns that partial huge-page path off. |
| `STRATA_ARENA_MLOCK=1` | off | Also locks the arena with `mlock`, so the kernel does not scan it. Needs a high enough `ulimit -l`. |
| `STRATA_ARENA_DROP_CACHE=1` | off | Linux: drops the model's file cache while the arena loads. |

The last four are for an arena that takes most of the machine's RAM.

## Memory

The forecaster was developed for the **expert arena**, where every expert has a copy in page-locked RAM. A swap is then one copy
into the GPU and nothing has to be written back. The arena needs about as much free RAM as the pack's `experts.bin`, and the engine
uses it when `--resident-budget-gib` is not set and the RAM is there. The resident RAM mode, which keeps only the experts the GPU
does not hold, also works; its swaps are exchanges and cost more, and `PICK_INLINE` and `PICK_AHEAD` do nothing there.

## Record traces

```text
--dump-routing /path/to/traces/run.routing --dump-hidden --dump-per-boot
```

| File | Content | Format |
| --- | --- | --- |
| `*.routing` | The experts each row routed, per layer (stock Strata). | `src/program/generate.cpp` |
| `*.windows` | One record per verify window: rows, drafts and their probabilities, rows kept, times. | `include/strata/core/secc_trace.hpp` |
| `*.hidden` | The last accepted row's final hidden state, each row's draft-layer hidden state, and each layer's 32 highest router logits. | `include/strata/core/secc_hidden.hpp` |

`--dump-per-boot` gives every engine start its own files. **Traces hold the token ids of your prompts and replies**: treat them as
private text.

## Model file (SECCF2)

Little-endian, read by `load_seccf2` in `src/core/secc_m6.cpp`.

| Field | Type |
| --- | --- |
| Magic | `SECCF2` and two zero bytes |
| Version | u32: 1, or 2 when an option mask follows |
| Feature contract | u32: 1 |
| Digest of the trainer's feature definitions | 32 bytes |
| `n_layers`, `n_expert`, `ctx_dim`, `dim_e`, `d_feat`, `n_ranges`, `input_width`, `n_topic`, `hist_ctx`, `score_in`, `req_meta`, `learn_decay`, `base_in` | 13 x i32 |
| `hl_min`, `hl_max`, controller `w`, `theta`, `c` | 5 x f32 |
| Options (version 2 only) | u32: 1 = FiLM, 4 = draft input; 2 is refused |
| Number of tensors | u32 |
| Per tensor | name (u16 length, then the bytes), u8 type (0 = f32, 1 = f16, 2 = i32), u8 dimensions, i32 each, u64 byte count, SHA-256, data |

A wrong checksum, shape, contract or unknown option is refused with its reason. Small random examples are in
[`tests/fixtures/secc_m6`](../tests/fixtures/secc_m6/README.md).

## Limits

- One forecaster was trained, for Qwen3.8-Flash-Next UD-Q6_K_XL. Another model needs its own traces and its own training run.
- CUDA only. The other backends do not build the forecaster and were not tested with this branch.
- It helps only when experts are missing from the GPU. If every expert fits, there is nothing to forecast.
- The branch is based on one upstream commit and does not follow Strata's releases.
