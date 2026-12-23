// include/strata/kernels/router_top_dump.hpp - --dump-hidden: the router's top-k logits
// per verify row and layer, written straight into host-mapped pinned memory from inside the verify graph.
// The routing decision reads the full `n_expert` f32 logits; this takes the TOP-K by value (ties: lowest
// expert id first, the same stable order as router_top10) and writes (expert id u16, logit fp16) pairs to
// mapped host memory at slot ((row_base + row) * n_layers + layer) * topk.  No device allocation, one small
// block per row; ~topk*4 B of posted PCIe writes per row-layer.  Only recorded into the window graph when
// --dump-hidden is on.
#pragma once

#include <cstdint>

namespace strata::kernels {

void router_top_dump(const float* logits, int n_rows, int n_expert, int topk, uint16_t* out_id, uint16_t* out_val,
                     int n_layers, int layer, int row_base, void* stream);

}  // namespace strata::kernels
