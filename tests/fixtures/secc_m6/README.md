# Forecaster test fixtures

Three tiny, randomly initialised models of the expert forecaster (`include/strata/core/secc_m6.hpp`), each with a golden
file. They are not trained and forecast nothing useful; they pin the arithmetic.

| Folder | Shape | What it covers |
| --- | --- | --- |
| `plain/` | SECCF2 version 1 | the base forecaster |
| `film/` | version 2, FiLM option | the context-conditioned (FiLM) path |
| `draft/` | version 2, FiLM and draft options | the next window's draft tokens and MTP states as an input |

- `model.seccf2.bin`: the model, in the engine's own file format (SECCF2).
- `golden.bin`: a synthetic stream of decode windows and, for each one, the logits and the swaps that the Python training
  code computed from the same model. Magic `SECCGV`, version 1, or 2 when every window also carries draft inputs; the reader
  is in `tests/core/secc_m6_parity_test.cpp`.

`secc_m6_parity_*` checks the C++ CPU reference against the golden files, and `secc_m6_cuda_parity_*` checks the CUDA
forecaster against the CPU reference on the same streams.
