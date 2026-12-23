// src/kernels/cuda/router_top_dump.cu - --dump-hidden: top-k router logits per row and layer to mapped pinned host
// memory (see include/strata/kernels/router_top_dump.hpp).  Portable CUDA/HIP; compiled into strata_kernels on both.
// One block of 128 threads per row.
//
// The kernel runs in the window graph between the router and the doorbell read, on the critical path of every layer, so
// it makes no serial argmax passes (each a scan, two barriers and a reduce) and no scalar writes to host memory.  It
// computes each element's rank once - #{greater} + #{equal with a lower index} - over shared memory, where every thread
// reads the same values, writes the top-k winners into two small shared arrays, and stores them in one burst per output
// array at the end.  The order is router_top10's: descending by value, ties by lowest expert id; a NaN is never selected.
#include "strata/kernels/router_top_dump.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace strata::kernels {
namespace {

constexpr int kBlock = 128;
constexpr int kMaxExperts = 1024;
constexpr int kMaxTopK = 32;

__global__ void router_top_dump_kernel(const float* __restrict__ logits, int n_expert, int topk,
                                       uint16_t* __restrict__ out_id, uint16_t* __restrict__ out_val, int n_layers,
                                       int layer, int row_base) {
    __shared__ float s[kMaxExperts];
    __shared__ uint16_t sid[kMaxTopK];
    __shared__ uint16_t sval[kMaxTopK];
    const int row = blockIdx.x;
    const float* lg = logits + (size_t) row * n_expert;
    for (int i = threadIdx.x; i < n_expert; i += kBlock) s[i] = lg[i];
    if (threadIdx.x < topk) { sid[threadIdx.x] = 0; sval[threadIdx.x] = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n_expert; i += kBlock) {
        const float v = s[i];
        if (!(v == v)) continue;   // a NaN is never selected
        int rank = 0;
        for (int j = 0; j < n_expert; ++j) {
            const float w = s[j];
            rank += (w > v) || (w == v && j < i);   // unique total order: no two elements share a rank
        }
        if (rank < topk) { sid[rank] = (uint16_t) i; sval[rank] = __half_as_ushort(__float2half(v)); }
    }
    __syncthreads();
    const size_t out0 = ((size_t) (row_base + row) * n_layers + layer) * topk;
    if (threadIdx.x < topk) out_id[out0 + threadIdx.x] = sid[threadIdx.x];
    else if (threadIdx.x < 2 * topk) out_val[out0 + threadIdx.x - topk] = sval[threadIdx.x - topk];
}

}   // namespace

void router_top_dump(const float* logits, int n_rows, int n_expert, int topk, uint16_t* out_id, uint16_t* out_val,
                     int n_layers, int layer, int row_base, void* stream) {
    if (n_rows <= 0 || topk <= 0 || topk > kMaxTopK || n_expert > kMaxExperts) return;
    router_top_dump_kernel<<<n_rows, kBlock, 0, (cudaStream_t) stream>>>(logits, n_expert, topk, out_id, out_val,
                                                                         n_layers, layer, row_base);
}

}   // namespace strata::kernels
