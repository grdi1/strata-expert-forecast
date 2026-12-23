// src/core/secc_m6_cuda.cu - the CUDA path of the expert forecaster and its swap controller (secc_m6_cuda.hpp).
//
// Mirrors the CPU reference (src/core/secc_m6.cpp) window for window: the same fp32 streaming arithmetic on the
// per-pair history state, the same topic fold, u_r = U_r ctx_t, the same feature layout, MLP + s + b logits,
// V = c*(F[R3] + w*F[R4]) and a selection identical to m6_choose_swaps (per layer: candidates by V desc, victims
// by V asc, ties by expert id asc - the total order a stable_sort over e = 0..n_expert-1 gives; pair the i-th of
// each while margin > theta; then all layers' swaps by margin desc, ties by layer then i, cut to budget).
//
// Per round (launch_round): ONE H2D of everything staged since the last round (window fold flags and token
// count, the standardized ctx per window, a pair-major CSR of the staged history events built on the host, and
// the residency), then:
//   K1 replay      - advance ind_/last_use_/share_ through the staged windows in order, one thread per pair,
//                    exactly M6Forecaster::update's element-wise ops (decay all pairs, add alpha for used ones,
//                    last use, share of the LAST window only); also copies the last window's ctx to the
//                    persistent slot.
//   K2 fold        - the topic EMAs, one block per topic EMA, sequential over windows (q from the LAST window).
//   K3 proj_u      - u[r,d] = sum_c ctx[c]*U[r,c,d], double accumulator ascending in c (bit-exact with the
//                    reference's double accumulation); n_ranges*dim_e threads.
//   K3d draft      - draft input only (cfg.draft): the upcoming window's drafts (launch_round's M6DraftIn, packed into the
//                    round's H2D): one block per draft rounds its MTP state to fp16 and layer-norms it (double
//                    block reductions), then x = mean_j LN(s_j) - mu, then one block per (range, d) adds
//                    draft_A[r]^T x (double block reduction; skipped when nd = 0) + draft_U_rest[r]^T rest (rest =
//                    [tok_emb row ; nd/3 ; has_next], built on the host) to u as one fp32 term.
//   K3b film       - FiLM only (cfg.film): h = relu(film_c1 ctx_t) with one block per hidden unit (double
//                    block reduction), then gb = film_c2 h (double, ascending) = [gamma | beta]; K5's first stage
//                    applies (1 + gamma) * acc + beta before its ReLU.  With drafts the hidden unit also adds
//                    film_dA x + film_d_rest rest as one fp32 term before its ReLU.
//   K4 build_xin   - per pair: the 9 history features, s[p,r] = <u_r,E_p> (fp32), q, meta -> MLP input + s buf.
//   K5 mlp x depth - one thread per (pair, output neuron) per Linear/ReLU stage, fp32, ascending in i.
//   K6 final_add   - logits = ((mlp_out + s) + b), same associativity as the reference.
//   K7 select      - block per layer: V from the logits row, O(n_expert^2) shared-memory ranking (the total
//                    order above), then one thread pairs the i-th candidate with the i-th victim and breaks at
//                    the first margin <= theta exactly like m6_choose_swaps.  Each layer's list is margin-
//                    descending and holds at most min(n_expert, budget) entries (no layer can put more than
//                    budget into a list cut to budget), so the global merge (margin desc, ties by layer then i, cut
//                    to budget) is a heap over the n_layers list heads on the host, after one D2H of those lists
//                    into pinned memory + an event.  With card pairing (set_pairing) the kernel only computes V, and
//                    take_swaps() selects on the host from a D2H of it.
// push_window() touches no CUDA API at all: it standardizes the fp16 ctx with the reference's exact
// double-accumulation code and appends to host staging buffers.
//
// fp32 math everywhere except the two small per-round reductions (fold dot products, proj_u).  The parity gate
// against the CPU reference is 1e-4; the reference itself sits 1.1e-5 from Python.
#include "strata/core/secc_m6_cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::core {

int m6_cuda_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

namespace {

// Same fp16 -> fp32 conversion the CPU reference uses (src/core/secc_m6.cpp); duplicated on purpose so this
// file owns its host-side ctx standardization without touching the reference.
inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, frac = h & 0x3ffu, out;
    if (exp == 0) {
        if (frac == 0) out = sign;
        else {   // subnormal
            exp = 127 - 15 + 1;
            while (!(frac & 0x400u)) { frac <<= 1; --exp; }
            frac &= 0x3ffu; out = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 0x1f) {
        out = sign | 0x7f800000u | (frac << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (frac << 13);
    }
    float f; std::memcpy(&f, &out, 4); return f;
}

// ------------------------------------------------------------------ round packet (one H2D per round)
struct PktHdr {                 // lives at byte 0 of the packet; everything else follows, 4-byte aligned
    int32_t W;                  // staged windows replayed this round
    int32_t T_last;             // token count of the last window (share uses it; 0 when W == 0)
    float since_log;            // log1p(min(since, 65536)) as the net sees it (meta input 1) - host-computed
    float nr_flag;              // new_request flag of the last window (meta input 0)
};

// Packed history event for the CSR: (window << 8) | count (count <= 255, window < 2^23).
inline int32_t pack_ev(int w, uint8_t cnt) { return (w << 8) | (int32_t)cnt; }

struct SelRec {                 // one per-layer swap candidate (the layer is the row index; D2H to pinned)
    float margin;
    int32_t e_in, e_out;
};

// Card pairing: V[p] for every pair (the select kernel's expression, evaluated once per pair), written as a flat
// float array that the host copies and selects from (m6_select_card_fast).  Same arithmetic and operand order as m6_select_k.
__global__ void m6_values_k(const float* __restrict__ logits, const uint8_t* __restrict__ res,
                            const float* __restrict__ range_len, int NRr, float w, float c_ms, float r2_in, float r2_out,
                            int P, float* __restrict__ V) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    const bool use_r2 = (r2_in != 0.f) || (r2_out != 0.f);
    float l2 = logits[(int64_t)p * NRr + 2], l3 = logits[(int64_t)p * NRr + 3];
    float F2 = (1.0f / (1.0f + expf(-l2))) * range_len[2];
    float F3 = (1.0f / (1.0f + expf(-l3))) * range_len[3];
    if (!use_r2) {
        V[p] = c_ms * (F2 + w * F3);
    } else {
        float l1 = logits[(int64_t)p * NRr + 1];
        float F1 = (1.0f / (1.0f + expf(-l1))) * range_len[1];
        V[p] = c_ms * ((F2 + w * F3) + (res[p] ? r2_out : r2_in) * F1);
    }
}

// Shared-memory layout of the select kernel: V[NE] floats, rs[NE] bytes, then (16-aligned) cand[NE] + vict[NE].
inline size_t m6_select_smem(int NE) { return ((size_t)NE * 5 + 15) / 16 * 16 + (size_t)NE * 8; }

// Every public M6Device entry point runs on this device's context and puts the CALLER's current device back on the
// way out: in the engine these are called from threads that work on another GPU, and leaving the thread switched
// over would move its own kernels to ours.  A switch costs about a microsecond, so it happens only when the
// current device really differs (the common single-GPU case pays one cudaGetDevice).
class ScopedDevice {
  public:
    explicit ScopedDevice(int want) {
        if (cudaGetDevice(&prev_) != cudaSuccess) return;
        if (prev_ == want) return;
        restored_ = (cudaSetDevice(want) == cudaSuccess);
    }
    ~ScopedDevice() { if (restored_) cudaSetDevice(prev_); }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

  private:
    int prev_ = -1;
    bool restored_ = false;
};

// ------------------------------------------------------------------ kernels
__global__ void m6_replay_k(const int32_t* __restrict__ csr_off, const int32_t* __restrict__ csr_ev,
                            const float* __restrict__ alphas, float* __restrict__ ind,
                            int64_t* __restrict__ last_use, float* __restrict__ share,
                            const float* __restrict__ ctx_all, float* __restrict__ ctx_cur,
                            int P, int C, int W, int T_last, int64_t t_base) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < C) ctx_cur[t] = ctx_all[(int64_t)(W - 1) * C + t];   // the window this round's u/q read
    if (t >= P) return;
    int b = csr_off[t], e = csr_off[t + 1];
    float hv[5], av[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) { hv[j] = ind[(int64_t)t * 5 + j]; av[j] = alphas[(int64_t)t * 5 + j]; }
    int64_t lu = last_use[t];
    int share_cnt = -1;   // count of the LAST event in the LAST window (the reference assigns per event, last wins)
    int idx = b;
    for (int w = 0; w < W; ++w) {
#pragma unroll
        for (int j = 0; j < 5; ++j) hv[j] -= av[j] * hv[j];          // decay all pairs (HistoryState.update)
        while (idx < e && (csr_ev[idx] >> 8) == w) {                  // add alpha once per event of this window
#pragma unroll
            for (int j = 0; j < 5; ++j) hv[j] += av[j];
            if (w == W - 1) share_cnt = csr_ev[idx] & 0xff;           // std::fill(0) + last assignment == this
            lu = t_base + w;                                          // (also identical for duplicate ids)
            ++idx;
        }
    }
#pragma unroll
    for (int j = 0; j < 5; ++j) ind[(int64_t)t * 5 + j] = hv[j];
    last_use[t] = lu;
    share[t] = (share_cnt >= 0 && T_last > 0) ? (float)share_cnt / (float)T_last : 0.f;
}

// One block per topic EMA k; sequential over the staged windows (cbar is state).  The q dot products accumulate
// in double like the reference (parallel reduction: last-bit differences only); the cbar fold is element-wise
// fp32 `cb[c] += a*(x-cb[c])`, identical to M6Forecaster::fold_topic.  blockDim must be <= 256 (red[]).
__global__ void m6_fold_k(const float* __restrict__ ctx_all, const uint8_t* __restrict__ fold, int W, int C,
                          const float* __restrict__ topic_alpha, float* __restrict__ cbar, float* __restrict__ tq) {
    const int k = blockIdx.x;                       // gridDim.x == n_topic (caller skips the launch when 0)
    const int tid = threadIdx.x, nthr = blockDim.x;
    __shared__ double red[3][256];
    float* cb = cbar + (int64_t)k * C;
    const float a = topic_alpha[k];
    constexpr double eps = 1e-12;
    for (int w = 0; w < W; ++w) {
        const float* x = ctx_all + (int64_t)w * C;
        if (!fold[w]) {                             // no hidden state: q = 0, cbar untouched
            if (tid == 0) tq[k] = 0.f;
            continue;                               // uniform across the block; touches no shared state
        }
        double dotp = 0.0, ncp = 0.0, nxp = 0.0;
        for (int c = tid; c < C; c += nthr) {
            float xv = x[c], cv = cb[c];
            dotp += (double)cv * xv; ncp += (double)cv * cv; nxp += (double)xv * xv;
        }
        red[0][tid] = dotp; red[1][tid] = ncp; red[2][tid] = nxp;
        __syncthreads();
        for (int s = nthr >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                red[0][tid] += red[0][tid + s]; red[1][tid] += red[1][tid + s]; red[2][tid] += red[2][tid + s];
            }
            __syncthreads();
        }
        double dot = red[0][0], nc = std::sqrt(red[1][0]), nx = std::sqrt(red[2][0]);   // norms, like the reference
        if (tid == 0) {
            bool ok = nc > eps && nx > eps;
            tq[k] = ok ? (float)(1.0 - dot / fmax(nc * nx, eps)) : 0.f;
        }
        for (int c = tid; c < C; c += nthr) cb[c] += a * (x[c] - cb[c]);
        __syncthreads();                            // done reading red before the next window overwrites it
    }
}

// u[r,d] = sum_c ctx[c]*U[r,c,d]; double accumulator ascending in c == the reference's proj_u, bit-exact.
__global__ void m6_promu_k(const float* __restrict__ ctx, const float* __restrict__ U, int C, int D, int NRr,
                           float* __restrict__ u) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NRr * D) return;
    int r = idx / D, d = idx % D;
    // One thread per output (n_ranges*dim_e of them), accumulating in double ascending in c - the
    // reference's sum, in the reference's order.  Eight c-values are loaded before their FMAs: with a few hundred
    // threads this kernel has no other way to cover DRAM latency, and every add still sees the same values in order.
    const float* base = U + (int64_t)r * C * D + d;
    double acc = 0.0;
    int c = 0;
    for (; c + 8 <= C; c += 8) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __ldg(base + (int64_t)(c + k) * D);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc += (double)ctx[c + k] * v[k];
    }
    for (; c < C; ++c) acc += (double)ctx[c] * __ldg(base + (int64_t)c * D);
    u[idx] = (float)acc;
}

// FiLM, first half: h[o] = relu(b1[o] + sum_c w1[o, c] * ctx[c]) - one block per hidden unit o, the ctx_dim-term
// dot product split over the block and reduced in double (the reference sums the same products in double from the
// bias, ascending; the two can differ only in the last bit of the fp32 result).  w1 is film_c1 row-major [F1, C], so
// a block reads its row contiguously.  blockDim must be a power of two <= 256 (red[]).
__global__ void m6_film1_k(const float* __restrict__ ctx, const float* __restrict__ w1, const float* __restrict__ b1,
                           int C, float* __restrict__ h1) {
    __shared__ double red[256];
    const int o = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;
    const float* row = w1 + (int64_t)o * C;
    double acc = 0.0;
    for (int c = tid; c < C; c += nthr) acc += (double)__ldg(row + c) * (double)ctx[c];
    red[tid] = acc;
    __syncthreads();
    for (int st = nthr >> 1; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        const float v = (float)((double)b1[o] + red[0]);
        h1[o] = v > 0.f ? v : 0.f;
    }
}

// FiLM, second half: gb[o] = b2[o] + sum_j w2[o, j] * h[j] in double ascending in j (exactly the reference's
// film_gb), one thread per output; w2 is film_c2 row-major [F2, F1] (F2 = 2 * the first MLP stage's width).
__global__ void m6_film2_k(const float* __restrict__ h1, const float* __restrict__ w2, const float* __restrict__ b2,
                           int F1, int F2, float* __restrict__ gb) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= F2) return;
    const float* row = w2 + (int64_t)o * F1;
    double acc = b2[o];
    for (int j = 0; j < F1; ++j) acc += (double)row[j] * (double)h1[j];
    gb[o] = (float)acc;
}

// Sum of one double per thread over the block (blockDim a power of two <= 256); every thread gets the total.
__device__ __forceinline__ double m6_block_sum(double v, double* red) {
    const int tid = threadIdx.x;
    __syncthreads();                                // red may still be read by a previous call's broadcast
    red[tid] = v;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    return red[0];
}

// Draft input, K3d part 1: one block per draft j.  The MTP state is rounded to fp16 (RNE, the .hidden dump's packing) and
// layer-normed exactly as M6Forecaster::set_drafts does: mean and population variance accumulated in double (block
// reductions; the reference sums ascending - last-bit differences at most), mean and std rounded to fp32, std
// clamped at 1e-6, then (v - mean) / std in fp32.
__global__ void m6_draft_ln_k(const float* __restrict__ states, int S, float* __restrict__ ln) {
    __shared__ double red[256];
    const int j = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;
    const float* s = states + (int64_t)j * S;
    float* o = ln + (int64_t)j * S;
    double sum = 0.0;
    for (int i = tid; i < S; i += nthr) sum += (double)__half2float(__float2half_rn(s[i]));
    const float mu = (float)(m6_block_sum(sum, red) / S);
    double ss = 0.0;
    for (int i = tid; i < S; i += nthr) {
        const double d = (double)__half2float(__float2half_rn(s[i])) - mu;
        ss += d * d;
    }
    float sd = (float)sqrt(m6_block_sum(ss, red) / S);
    if (sd < 1e-6f) sd = 1e-6f;
    for (int i = tid; i < S; i += nthr) o[i] = (__half2float(__float2half_rn(s[i])) - mu) / sd;
}

// Draft input, K3d part 2: x[i] = (sum over drafts, in order, fp32) / nd - mu[i] (the mean, then the PCA's centering).
__global__ void m6_draft_mean_k(const float* __restrict__ ln, int nd, int S, const float* __restrict__ mu,
                                float* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S) return;
    float acc = 0.f;
    for (int j = 0; j < nd; ++j) acc += ln[(int64_t)j * S + i];
    x[i] = acc / (float)nd - mu[i];
}

// Draft input, K3d part 3: one block per (range r, d): u[r, d] += (float)(draft_A[r]^T x + draft_U_rest[r]^T rest) - the
// reference's own fp32 term added to the context's.  At is draft_A uploaded TRANSPOSED ([r, d, S]) so a block reads
// its column contiguously; with use_x = 0 (no drafts) only the rest rows count.
__global__ void m6_draft_u_k(const float* __restrict__ x, const float* __restrict__ At, const float* __restrict__ Ur,
                             const float* __restrict__ rest, int S, int R, int D, int use_x, float* __restrict__ u) {
    __shared__ double red[256];
    const int o = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;   // o = r * D + d
    const int r = o / D, d = o % D;
    double acc = 0.0;
    if (use_x) {
        const float* col = At + (int64_t)o * S;
        for (int i = tid; i < S; i += nthr) acc += (double)x[i] * (double)__ldg(col + i);
    }
    acc = m6_block_sum(acc, red);
    if (tid == 0) {
        for (int k = 0; k < R; ++k) acc += (double)rest[k] * (double)Ur[((int64_t)r * R + k) * D + d];
        u[o] = u[o] + (float)acc;
    }
}

// FiLM with draft input: m6_film1_k's hidden unit plus film_dA x + film_d_rest rest as one more fp32 term before the
// ReLU.  Two block reductions in double, one per term; use_x = 0 skips film_dA.
__global__ void m6_film1d_k(const float* __restrict__ ctx, const float* __restrict__ w1, const float* __restrict__ b1,
                            int C, const float* __restrict__ x, const float* __restrict__ wa, int S, int use_x,
                            const float* __restrict__ wr, const float* __restrict__ rest, int R,
                            float* __restrict__ h1) {
    __shared__ double red[256];
    const int o = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;
    const float* row = w1 + (int64_t)o * C;
    double acc = 0.0;
    for (int c = tid; c < C; c += nthr) acc += (double)__ldg(row + c) * (double)ctx[c];
    acc = m6_block_sum(acc, red);
    double ad = 0.0;
    if (use_x) {
        const float* ra = wa + (int64_t)o * S;
        for (int i = tid; i < S; i += nthr) ad += (double)__ldg(ra + i) * (double)x[i];
    }
    ad = m6_block_sum(ad, red);
    if (tid == 0) {
        const float v = (float)((double)b1[o] + acc);
        for (int k = 0; k < R; ++k) ad += (double)wr[(int64_t)o * R + k] * (double)rest[k];
        const float a = v + (float)ad;
        h1[o] = a > 0.f ? a : 0.f;
    }
}

// Per pair: the nine history features (the reference's order), s[p,r] = <u_r, E_p> in fp32 ascending in d,
// then the MLP input row [h(9), s(4 if score_in), q(K), meta(2 if req_meta)] - same columns as logits().
__global__ void m6_build_xin_k(const float* __restrict__ ind, const int64_t* __restrict__ last_use,
                               const float* __restrict__ share, const float* __restrict__ rank_log,
                               const float* __restrict__ u, const float* __restrict__ E, int D, int NRr,
                               const float* __restrict__ tq, float nr_f, float since_log, int Kk, int score_in,
                               int req_meta, int IW, int P, int64_t t_last, float* __restrict__ xin,
                               float* __restrict__ sbuf) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    float f[9];
#pragma unroll
    for (int j = 0; j < 5; ++j) f[j] = ind[(int64_t)p * 5 + j];
    int64_t lu = last_use[p];
    float age = (lu >= 0) ? (float)(t_last - lu) : 4096.0f;      // never-used pairs get the cap, like the reference
    if (age > 4096.f) age = 4096.f;
    f[5] = log1pf(age);
    f[6] = (lu < 0) ? 1.f : 0.f;
    f[7] = share[p];
    f[8] = rank_log[p];
    float sv[4] = {0.f, 0.f, 0.f, 0.f};
    const float* ep = E + (int64_t)p * D;
    for (int r = 0; r < NRr && r < 4; ++r) {                     // n_ranges is fixed at 4 by the loader
        const float* ur = u + (int64_t)r * D;
        float acc = 0.f;
        for (int d = 0; d < D; ++d) acc += ur[d] * ep[d];
        sv[r] = acc;
        sbuf[(int64_t)p * NRr + r] = acc;
    }
    float* x = xin + (int64_t)p * IW;
    int q = 0;
    for (int i = 0; i < 9; ++i) x[q++] = f[i];
    if (score_in) for (int r = 0; r < NRr && r < 4; ++r) x[q++] = sv[r];
    for (int k = 0; k < Kk; ++k) x[q++] = tq[k];
    if (req_meta) { x[q++] = nr_f; x[q++] = since_log; }
}

// One Linear(+ReLU) stage over all pairs: one thread per (pair, output neuron), fp32 ascending in i.
__global__ void m6_mlp_k(const float* __restrict__ in, const float* __restrict__ wmat, const float* __restrict__ bias,
                         int P, int inW, int outW, int relu, const float* __restrict__ film_gb, float* __restrict__ out) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)P * outW) return;
    int o = (int)(idx % outW);
    int p = (int)(idx / outW);
    // wmat is the layer's weight matrix uploaded transposed: wmat[i * outW + o] == w[o * inW + i].  Threads vary o
    // fastest, so a warp reads outW consecutive floats of one row of wmat (one or two cache lines) instead of 32
    // rows `inW` floats apart, and `cur[i]` is the same address for every thread of the warp when outW >= 32.
    // Summation order is still ascending i, so acc is bit-identical to the reference's dot product.
    const float* cur = in + (long long)p * inW;
    const float* wcol = wmat + o;
    float acc = bias[o];
    for (int i = 0; i < inW; ++i) acc += wcol[(long long)i * outW] * cur[i];
    // FiLM (the first stage only; null otherwise): (1 + gamma[o]) * (W1 x + b1)[o] + beta[o], gb = [gamma | beta]
    if (film_gb != nullptr) acc = (1.0f + film_gb[o]) * acc + film_gb[outW + o];
    if (relu) acc = acc > 0.f ? acc : 0.f;                       // NaN -> 0, exactly like the reference ternary
    out[idx] = acc;
}

// logits = mlp_out + s + b, same associativity as the reference's `cur[r] + s[...] + m_.b[...]`.  Reads and
// writes the same slot (idx maps to p*NR+r in every one of the three arrays), so it is safe in place.
__global__ void m6_final_add_k(const float* __restrict__ mlpout, const float* __restrict__ sbuf,
                               const float* __restrict__ bmodel, int total, float* __restrict__ logits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) logits[i] = (mlpout[i] + sbuf[i]) + bmodel[i];
}

// Per-layer swap selection on the device (one block per layer).  Ranking is O(NE^2) shared-memory reads with
// the strict total order a stable_sort gives (candidates: V desc, ties id asc; victims: V asc, ties id asc);
// thread 0 then pairs the i-th of each and breaks at the first margin <= theta exactly like m6_choose_swaps,
// writing the layer's margin-descending list to recs[l*stride ..].  counts[l] = how many.
// `cap` limits what one layer may emit: m6_choose_swaps cuts the GLOBAL list to `budget`, and no single layer can
// contribute more than budget entries to it, so stopping a layer after cap = min(NE, budget) records drops nothing
// (its entry cap+1 already has cap entries of margin >= it, hence global rank > budget).  The record stride follows
// the cap, which keeps the round's D2H at n_layers*(4 + cap*sizeof(SelRec)) bytes instead of P*sizeof(SelRec).
__global__ void m6_select_k(const float* __restrict__ logits, const uint8_t* __restrict__ res,
                            const float* __restrict__ range_len, int NRr, float w, float theta, float c_ms, int NE,
                            float r2_in, float r2_out, int cap, int stride, int* __restrict__ counts, SelRec* __restrict__ recs) {
    extern __shared__ unsigned char smem[];
    float* V = (float*)smem;                                     // NE floats
    unsigned char* rs = smem + (int64_t)NE * 4;                  // NE bytes
    int* cand = (int*)(smem + (((int64_t)NE * 5 + 15) / 16) * 16);
    int* vict = cand + NE;
    const int l = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;
    const int64_t base = (int64_t)l * NE;
    SelRec* out = recs + (int64_t)l * stride;
    // with r2_in / r2_out both 0 the value is c*(F[R3] + w*F[R4]); otherwise it gets + r2_x*F[R2]
    // with r2_in for a candidate (non-resident) and r2_out for a victim (resident), so the residency is read first.
    const bool use_r2 = (r2_in != 0.f) || (r2_out != 0.f);
    for (int e = tid; e < NE; e += nthr) {         // V_p = c*(F[R3] + w*F[R4]), F = sigmoid(logit)*range_len
        const uint8_t rse = res[base + e];
        rs[e] = rse;
        float l2 = logits[(base + e) * NRr + 2], l3 = logits[(base + e) * NRr + 3];
        float F2 = (1.0f / (1.0f + expf(-l2))) * range_len[2];
        float F3 = (1.0f / (1.0f + expf(-l3))) * range_len[3];
        if (!use_r2) {
            V[e] = c_ms * (F2 + w * F3);
        } else {
            float l1 = logits[(base + e) * NRr + 1];
            float F1 = (1.0f / (1.0f + expf(-l1))) * range_len[1];
            V[e] = c_ms * ((F2 + w * F3) + (rse ? r2_out : r2_in) * F1);
        }
    }
    __syncthreads();
    for (int e = tid; e < NE; e += nthr) {
        float ve = V[e];
        int rc = 0, rv = 0;
        for (int e2 = 0; e2 < NE; ++e2) {          // strict total orders: candidates V desc, victims V asc, both ties id asc
            bool tie = (V[e2] == ve && e2 < e);
            if (rs[e2]) { if (V[e2] < ve || tie) ++rv; } else { if (V[e2] > ve || tie) ++rc; }
        }
        if (rs[e]) vict[rv] = e; else cand[rc] = e;
    }
    __syncthreads();
    if (tid == 0) {
        int nv = 0;
        for (int e = 0; e < NE; ++e) nv += rs[e] ? 1 : 0;
        int nc = NE - nv;
        int m = (nc == 0 || nv == 0) ? 0 : (nc < nv ? nc : nv);   // cand/vict empty -> layer contributes nothing
        int cnt = 0;
        for (int i = 0; i < m && cnt < cap; ++i) {     // cap: see the note above - never less than the global budget
            float margin = V[cand[i]] - V[vict[i]];
            if (!(margin > theta)) break;          // margins are non-increasing in i, so a break == a filter
            out[cnt].margin = margin;
            out[cnt].e_in = cand[i];
            out[cnt].e_out = vict[i];
            ++cnt;
        }
        counts[l] = cnt;
    }
}

inline int grid_for(long long n, int block) { return (int)((n + block - 1) / block); }

}   // namespace

// ------------------------------------------------------------------ M6Device
struct M6Device::Ctx {
    const M6Model* m = nullptr;
    std::string err_;

    // geometry (all from M6Config at run time)
    int NL = 0, NE = 0, C = 0, D = 0, K = 0, NR = 0, IW = 0, P = 0, maxW = 1;
    int score_in = 0, req_meta = 0;
    int dev_ = 0;

    // device weights (fp32) and persistent streaming state.  d_counts/d_recs are two views of ONE allocation
    // ([counts[NL] | recs[P]]), so the per-round D2H is a single copy; free it through d_counts.
    float *d_E = nullptr, *d_b = nullptr, *d_U = nullptr, *d_rank = nullptr, *d_alphas = nullptr;
    float *d_topic_alpha = nullptr, *d_range_len = nullptr;
    std::vector<float*> d_mlp_wt, d_mlp_b;   // mlp weights uploaded TRANSPOSED (wt[i*outW + o]), see m6_mlp_k
    float *d_ind = nullptr, *d_share = nullptr, *d_ctx_cur = nullptr, *d_cbar = nullptr, *d_tq = nullptr;
    // FiLM (null unless cfg.film): film_c1 [F1, C] + bias, film_c2 [F2, F1] + bias (row-major, as loaded),
    // the hidden h [F1] and gb = [gamma | beta] [F2] of the round's window
    int film = 0, F1 = 0, F2 = 0;
    float *d_film_w1 = nullptr, *d_film_b1 = nullptr, *d_film_w2 = nullptr, *d_film_b2 = nullptr;
    float *d_film_h1 = nullptr, *d_film_gb = nullptr;
    // draft input (null unless cfg.draft): draft_mu [DS], draft_A TRANSPOSED [NR, D, DS], draft_U_rest [NR, DR, D],
    // with FiLM film_dA [F1, DS] / film_d_rest [F1, DR]; scratch: the drafts' layer norms [kM6DraftMaxRows, DS] and
    // x = m - mu [DS].  tok_emb stays on the host (the round's rest vector is built there: one row of it).
    int draft = 0, DS = 0, DR = 0;
    float *d_draft_mu = nullptr, *d_draft_At = nullptr, *d_draft_Ur = nullptr;
    float *d_film_dA = nullptr, *d_film_dr = nullptr, *d_draft_ln = nullptr, *d_draft_x = nullptr;
    std::vector<float> h_drest;                     // host scratch for the rest vector [DR]
    long long draft_rounds_ = 0, draft_nd_ = 0;     // rounds that read drafts / drafts read (diagnostics)
    int64_t* d_last_use = nullptr;
    float *d_u = nullptr, *d_sbuf = nullptr, *d_xin = nullptr, *d_act_a = nullptr, *d_act_b = nullptr;
    float* d_logits = nullptr;
    void* d_selbuf = nullptr; int* d_counts = nullptr; SelRec* d_recs = nullptr;
    char* d_pkt = nullptr; size_t pkt_cap = 0;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_round = nullptr;
    static constexpr int kPktSlots = 4;
    // create() sizes the round packet once for a generous maximum, so the engine's normal rounds (4-5 windows)
    // never grow it: growing means cudaStreamSynchronize + cudaFree + cudaMalloc inside the round (a stall on the
    // calling thread, and cudaFree synchronizes the whole device).  kMaxW staged windows and kMaxEvPerPair * n_pairs
    // history events (a 48 x 512 grid: 196608 events, a ~1.6 MB packet per slot).  A round beyond that - the
    // adaptive tier skipped rounds for a long stretch - still runs: it grows the buffers once (grows_ counts it)
    // rather than stopping M6 for the rest of the boot.
    static constexpr int kMaxW = 64;
    static constexpr int kMaxEvPerPair = 8;
    size_t pkt_max_ = 0;                            // bytes of one slot / of d_pkt
    int max_ev_ = 0;                                // packed events allowed in one round
    std::vector<uint8_t> h_pkt[kPktSlots];          // pinned staging ring (one H2D per round, slot rotates)
    bool pkt_reg[kPktSlots] = {};
    cudaEvent_t ev_h2d[kPktSlots] = {}; bool h2d_busy[kPktSlots] = {}; int pkt_slot = 0;
    uint8_t* h_swap = nullptr; size_t swap_bytes = 0;   // pinned D2H of counts + per-layer candidates (worst case)
    int cap_last_ = 0;                              // record stride the last launched round's kernel used
    // card pairing (set_pairing): the round's V comes back in h_swap as P floats and take_swaps selects on the host
    M6Pairing pairing_ = M6Pairing::kLayer;
    std::vector<M6Card> cards_;
    std::vector<uint8_t> res_card_;                 // the residency the last card-mode round was launched with [P]
    float theta_last_ = 0.f;

    // optional per-stage GPU timing (set_profile); idle and untouched while prof_on is false
    static constexpr int kMaxStages = 24;           // h2d, replay, fold, proj_u, build_xin, mlp*, final_add, select, d2h
    bool prof_on = false;
    std::vector<std::string> prof_names;            // stage i runs between event i and event i+1 of a slot
    cudaEvent_t ev_stg[kPktSlots][kMaxStages + 1] = {};
    std::vector<double> prof_sum;                   // per stage: microseconds summed over folded rounds
    long long prof_rounds = 0;
    int last_slot_ = 0;                             // the packet slot of the most recent launch
    long long grows_ = 0;                           // packet buffer growths (rounds larger than the presize)

    // host-side staging (push_window: no CUDA call) - mirrors M6Forecaster's per-window bookkeeping
    std::vector<int32_t> st_ids;                                  // flat, window-major (ids already filtered)
    std::vector<uint8_t> st_cnts;
    std::vector<int32_t> st_win_end;                              // event end offset per staged window
    std::vector<float> st_ctx;                                    // standardized ctx per staged window [W*C]
    std::vector<uint8_t> st_fold;                                 // fold flag per staged window
    std::vector<int32_t> st_T;
    long since_ = 0; bool nr_ = false; int T_last_ = 0;
    long long windows_done_ = 0;

    std::vector<int32_t> csr_off, csr_ev, csr_cur;                // host scratch for the CSR at launch_round

    bool launched_ = false, swap_taken_ = false;
    int budget_last_ = 0;
    std::vector<M6Swap> swaps_last_;

    // counters only: the split of the last take_swaps() that collected a round.
    double t_wait_ms_ = 0, t_sel_ms_ = 0;
};

M6Device::M6Device() : cx_(new Ctx) {}

M6Device::~M6Device() {
    if (!cx_) return;
    Ctx& x = *cx_;
    ScopedDevice scoped(x.dev_);
    if (x.stream) cudaStreamSynchronize(x.stream);
    auto freep = [](void* p) { if (p) cudaFree(p); };
    freep(x.d_E); freep(x.d_b); freep(x.d_U); freep(x.d_rank); freep(x.d_alphas); freep(x.d_topic_alpha);
    freep(x.d_range_len);
    for (float* p : x.d_mlp_wt) freep(p);
    for (float* p : x.d_mlp_b) freep(p);
    freep(x.d_ind); freep(x.d_share); freep(x.d_ctx_cur); freep(x.d_cbar); freep(x.d_tq); freep(x.d_last_use);
    freep(x.d_u); freep(x.d_sbuf); freep(x.d_xin); freep(x.d_act_a); freep(x.d_act_b); freep(x.d_logits);
    freep(x.d_selbuf); freep(x.d_pkt);
    freep(x.d_film_w1); freep(x.d_film_b1); freep(x.d_film_w2); freep(x.d_film_b2); freep(x.d_film_h1);
    freep(x.d_film_gb);
    freep(x.d_draft_mu); freep(x.d_draft_At); freep(x.d_draft_Ur); freep(x.d_film_dA); freep(x.d_film_dr);
    freep(x.d_draft_ln); freep(x.d_draft_x);
    if (x.h_swap) cudaFreeHost(x.h_swap);
    for (int i = 0; i < Ctx::kPktSlots; ++i) {
        if (x.pkt_reg[i] && x.h_pkt[i].size()) cudaHostUnregister(x.h_pkt[i].data());
        if (x.ev_h2d[i]) cudaEventDestroy(x.ev_h2d[i]);
        for (int s = 0; s <= Ctx::kMaxStages; ++s)
            if (x.ev_stg[i][s]) { cudaEventDestroy(x.ev_stg[i][s]); x.ev_stg[i][s] = nullptr; }
    }
    if (x.ev_round) cudaEventDestroy(x.ev_round);
    if (x.stream) cudaStreamDestroy(x.stream);
}

std::unique_ptr<M6Device> M6Device::create(const M6Model& m, int device, std::string& err) {
    std::unique_ptr<M6Device> dev(new M6Device());
    Ctx& x = *dev->cx_;
    x.m = &m;
    if (device < 0 || device >= m6_cuda_device_count()) {
        err = "no-device: CUDA device " + std::to_string(device) + " is not usable";
        return nullptr;
    }
    ScopedDevice scoped(device);   // every allocation below runs on `device`; the caller's own device comes back
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "no-device: cannot select CUDA device " + std::to_string(device);
        return nullptr;
    }
    x.dev_ = device;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        err = "no-device: cudaGetDeviceProperties(" + std::to_string(device) + ") failed";
        return nullptr;
    }
    std::printf("secc_m6_cuda: device %d is \"%s\" (sm_%d%d)\n", device, prop.name, prop.major, prop.minor);

    const M6Config& c = m.cfg;
    x.NL = c.n_layers; x.NE = c.n_expert; x.C = c.ctx_dim; x.D = c.dim_e; x.K = c.n_topic; x.NR = c.n_ranges;
    x.IW = c.input_width; x.P = (int)c.n_pairs(); x.score_in = c.score_in ? 1 : 0; x.req_meta = c.req_meta ? 1 : 0;
    if (x.NL <= 0 || x.NE <= 0 || x.C <= 0 || x.D <= 0 || x.NR < 4 || x.P <= 0) { err = "bad model config"; return nullptr; }
    if ((int)m.mlp.size() < 1 || m.mlp.front().in != x.IW) { err = "bad mlp for this config"; return nullptr; }
    // the per-layer selection ranks in shared memory: keep it under the default dynamic-smem cap
    if (m6_select_smem(x.NE) > 47000) {
        err = "unsupported: n_expert " + std::to_string(x.NE) + " exceeds the shared-memory selection limit";
        return nullptr;
    }
    x.maxW = x.NR;
    for (const M6Dense& L : m.mlp) x.maxW = std::max(x.maxW, L.out);

    // alphas exactly as the CPU reference's constructor computes them (double exp/pow, clamp, float cast)
    std::vector<float> alphas((size_t)x.P * 5);
    for (int l = 0; l < x.NL; ++l) {
        for (int j = 0; j < 5; ++j) {
            double hl = std::exp(m.theta[l * 5 + j]);
            hl = std::min(std::max(hl, (double)c.hl_min), (double)c.hl_max);
            float a = (float)(1.0 - std::pow(0.5, 1.0 / hl));
            for (int e = 0; e < x.NE; ++e) alphas[(size_t)(l * x.NE + e) * 5 + j] = a;
        }
    }
    std::vector<float> topic_alpha(x.K > 0 ? (size_t)x.K : 1);
    for (int k = 0; k < x.K; ++k) topic_alpha[k] = (float)(1.0 - std::pow(0.5, 1.0 / m.topic_hls[k]));

    std::string merr;
    auto malloc_to = [&](void** p, size_t bytes, const char* what) -> bool {
        cudaError_t e = cudaMalloc(p, bytes ? bytes : 1);
        if (e != cudaSuccess) { if (merr.empty()) merr = std::string("cudaMalloc ") + what + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    bool ok = true;
    ok &= malloc_to((void**)&x.d_E, (size_t)x.P * x.D * 4, "E");
    ok &= malloc_to((void**)&x.d_b, (size_t)x.P * x.NR * 4, "b");
    ok &= malloc_to((void**)&x.d_U, (size_t)x.NR * x.C * x.D * 4, "U");
    ok &= malloc_to((void**)&x.d_rank, (size_t)x.P * 4, "rank_log");
    ok &= malloc_to((void**)&x.d_alphas, (size_t)x.P * 5 * 4, "alphas");
    ok &= malloc_to((void**)&x.d_range_len, (size_t)x.NR * 4, "range_len");
    ok &= malloc_to((void**)&x.d_ind, (size_t)x.P * 5 * 4, "ind");
    ok &= malloc_to((void**)&x.d_last_use, (size_t)x.P * 8, "last_use");
    ok &= malloc_to((void**)&x.d_share, (size_t)x.P * 4, "share");
    ok &= malloc_to((void**)&x.d_ctx_cur, (size_t)x.C * 4, "ctx");
    ok &= malloc_to((void**)&x.d_u, (size_t)x.NR * x.D * 4, "u");
    ok &= malloc_to((void**)&x.d_sbuf, (size_t)x.P * x.NR * 4, "sbuf");
    ok &= malloc_to((void**)&x.d_xin, (size_t)x.P * std::max(x.IW, x.maxW) * 4, "xin");   // >= any stage's input row
    ok &= malloc_to((void**)&x.d_act_a, (size_t)x.P * x.maxW * 4, "actA");
    ok &= malloc_to((void**)&x.d_act_b, (size_t)x.P * x.maxW * 4, "actB");
    ok &= malloc_to((void**)&x.d_logits, (size_t)x.P * x.NR * 4, "logits");
    if (x.K > 0) {
        ok &= malloc_to((void**)&x.d_topic_alpha, (size_t)x.K * 4, "topic_alpha");
        ok &= malloc_to((void**)&x.d_cbar, (size_t)x.K * x.C * 4, "cbar");
        ok &= malloc_to((void**)&x.d_tq, (size_t)x.K * 4, "tq");
    }
    if (c.film) {   // FiLM: the loader checked the shapes (film_c1 [F1, C], film_c2 [2 * mlp[0].out, F1])
        x.film = 1;
        x.F1 = m.film_c1.out;
        x.F2 = m.film_c2.out;
        if (x.F1 <= 0 || m.film_c1.in != x.C || m.film_c2.in != x.F1 || x.F2 != 2 * m.mlp.front().out ||
            m.mlp.size() < 2) {
            err = "bad FiLM tensors for this config";
            return nullptr;
        }
        ok &= malloc_to((void**)&x.d_film_w1, m.film_c1.w.size() * 4, "film_c1 w");
        ok &= malloc_to((void**)&x.d_film_b1, m.film_c1.bias.size() * 4, "film_c1 b");
        ok &= malloc_to((void**)&x.d_film_w2, m.film_c2.w.size() * 4, "film_c2 w");
        ok &= malloc_to((void**)&x.d_film_b2, m.film_c2.bias.size() * 4, "film_c2 b");
        ok &= malloc_to((void**)&x.d_film_h1, (size_t)x.F1 * 4, "film h");
        ok &= malloc_to((void**)&x.d_film_gb, (size_t)x.F2 * 4, "film gb");
    }
    if (c.draft) {   // draft input: the loader checked the shapes (draft_A [NR, S, D], draft_U_rest [NR, R, D], film [F1, S|R])
        x.draft = 1;
        x.DS = c.draft_state_dim;
        x.DR = c.draft_tok_dim + 2;
        if (x.DS <= 0 || x.DR < 3 || m.draft_mu.size() != (size_t)x.DS ||
            m.draft_A.size() != (size_t)x.NR * x.DS * x.D || m.draft_U_rest.size() != (size_t)x.NR * x.DR * x.D ||
            m.tok_emb.size() != (size_t)(c.draft_vocab + 1) * c.draft_tok_dim ||
            (x.film && (m.film_dA.out != x.F1 || m.film_dA.in != x.DS || m.film_d_rest.out != x.F1 ||
                        m.film_d_rest.in != x.DR))) {
            err = "bad draft tensors for this config";
            return nullptr;
        }
        ok &= malloc_to((void**)&x.d_draft_mu, (size_t)x.DS * 4, "draft mu");
        ok &= malloc_to((void**)&x.d_draft_At, m.draft_A.size() * 4, "draft A");
        ok &= malloc_to((void**)&x.d_draft_Ur, m.draft_U_rest.size() * 4, "draft U rest");
        ok &= malloc_to((void**)&x.d_draft_ln, (size_t)kM6DraftMaxRows * x.DS * 4, "draft ln");
        ok &= malloc_to((void**)&x.d_draft_x, (size_t)x.DS * 4, "draft x");
        if (x.film) {
            ok &= malloc_to((void**)&x.d_film_dA, m.film_dA.w.size() * 4, "film dA");
            ok &= malloc_to((void**)&x.d_film_dr, m.film_d_rest.w.size() * 4, "film d rest");
        }
        x.h_drest.assign((size_t)x.DR, 0.f);
    }
    {   // one contiguous buffer for counts + records so the round's D2H is a single copy
        size_t bytes = (size_t)x.NL * 4 + (size_t)x.P * sizeof(SelRec);
        ok &= malloc_to(&x.d_selbuf, bytes, "selbuf");
        if (ok) { x.d_counts = (int*)x.d_selbuf; x.d_recs = (SelRec*)((char*)x.d_selbuf + (size_t)x.NL * 4); }
    }
    if (!ok) { err = merr; return nullptr; }

    auto h2d = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    ok = h2d(x.d_E, m.E.data(), (size_t)x.P * x.D * 4) && h2d(x.d_b, m.b.data(), (size_t)x.P * x.NR * 4) &&
         h2d(x.d_U, m.U.data(), (size_t)x.NR * x.C * x.D * 4) && h2d(x.d_rank, m.rank_log.data(), (size_t)x.P * 4) &&
         h2d(x.d_alphas, alphas.data(), (size_t)x.P * 5 * 4) &&
         h2d(x.d_range_len, m.range_len.data(), (size_t)x.NR * 4);
    if (x.film)
        ok = ok && h2d(x.d_film_w1, m.film_c1.w.data(), m.film_c1.w.size() * 4) &&
             h2d(x.d_film_b1, m.film_c1.bias.data(), m.film_c1.bias.size() * 4) &&
             h2d(x.d_film_w2, m.film_c2.w.data(), m.film_c2.w.size() * 4) &&
             h2d(x.d_film_b2, m.film_c2.bias.data(), m.film_c2.bias.size() * 4);
    if (x.draft) {   // draft_A goes up transposed, [r, d, i] = A[r, i, d]: m6_draft_u_k's blocks read a column contiguously
        std::vector<float> at(m.draft_A.size());
        for (int r = 0; r < x.NR; ++r)
            for (int i = 0; i < x.DS; ++i)
                for (int d = 0; d < x.D; ++d)
                    at[((size_t)r * x.D + d) * x.DS + i] = m.draft_A[((size_t)r * x.DS + i) * x.D + d];
        ok = ok && h2d(x.d_draft_mu, m.draft_mu.data(), m.draft_mu.size() * 4) &&
             h2d(x.d_draft_At, at.data(), at.size() * 4) &&
             h2d(x.d_draft_Ur, m.draft_U_rest.data(), m.draft_U_rest.size() * 4);
        if (x.film)
            ok = ok && h2d(x.d_film_dA, m.film_dA.w.data(), m.film_dA.w.size() * 4) &&
                 h2d(x.d_film_dr, m.film_d_rest.w.data(), m.film_d_rest.w.size() * 4);
    }
    if (x.K > 0)
        ok = ok && h2d(x.d_topic_alpha, topic_alpha.data(), (size_t)x.K * 4) &&
             cudaMemset(x.d_cbar, 0, (size_t)x.K * x.C * 4) == cudaSuccess &&
             cudaMemset(x.d_tq, 0, (size_t)x.K * 4) == cudaSuccess;
    if (!ok) { err = merr.empty() ? "weight upload failed" : merr; return nullptr; }   // (the loop below reassigns ok)
    for (const M6Dense& L : m.mlp) {
        // Upload the layer transposed: wt[i * out + o] = w[o * in + i].  m6_mlp_k maps threads with o fastest, so
        // this makes its weight reads consecutive across a warp instead of `in` floats apart - the same dot product
        // summed in the same order (ascending i).
        float* pw = nullptr; float* pb = nullptr;
        ok = malloc_to((void**)&pw, L.w.size() * 4, "mlp w") && malloc_to((void**)&pb, L.bias.size() * 4, "mlp b");
        if (!ok) break;
        std::vector<float> wt(L.w.size());
        for (int o = 0; o < L.out; ++o)
            for (int i = 0; i < L.in; ++i) wt[(size_t)i * L.out + o] = L.w[(size_t)o * L.in + i];
        ok = h2d(pw, wt.data(), L.w.size() * 4) && h2d(pb, L.bias.data(), L.bias.size() * 4);
        x.d_mlp_wt.push_back(pw); x.d_mlp_b.push_back(pb);
    }
    if (!ok) { err = merr.empty() ? "weight upload failed" : merr; return nullptr; }

    x.swap_bytes = (size_t)x.NL * 4 + (size_t)x.P * sizeof(SelRec);   // worst case: every layer emits n_expert
    if (cudaHostAlloc((void**)&x.h_swap, x.swap_bytes, cudaHostAllocDefault) != cudaSuccess) {
        x.h_swap = nullptr; err = "cudaHostAlloc swaps"; return nullptr;
    }

    // the round packet, sized once for the largest round launch_round will accept (see Ctx::kMaxW): a growth there
    // would mean a device-wide sync plus cudaMalloc in the middle of a round.
    x.max_ev_ = x.P * Ctx::kMaxEvPerPair;
    {
        const size_t hdr = sizeof(PktHdr);
        const size_t fold_b = ((size_t)Ctx::kMaxW + 3) & ~(size_t)3;
        x.pkt_max_ = hdr + fold_b + (size_t)Ctx::kMaxW * x.C * 4 + (size_t)(x.P + 1) * 4 +
                     (size_t)x.max_ev_ * 4 + (size_t)x.P;
        if (x.draft)   // draft input: + 4-byte alignment, the rest vector [DR] and up to kM6DraftMaxRows states [DS] (f32)
            x.pkt_max_ += 4 + (size_t)x.DR * 4 + (size_t)kM6DraftMaxRows * x.DS * 4;
    }
    if (!malloc_to((void**)&x.d_pkt, x.pkt_max_, "pkt")) { err = merr; return nullptr; }
    x.pkt_cap = x.pkt_max_;
    x.csr_off.resize((size_t)x.P + 1);
    x.csr_cur.resize((size_t)x.P + 1);
    x.csr_ev.reserve((size_t)x.max_ev_);
    x.st_ids.reserve((size_t)Ctx::kMaxW * 4096);
    x.st_cnts.reserve((size_t)Ctx::kMaxW * 4096);

    // stage names for the optional profiler, in launch order (brackets are only recorded while profiling is on)
    x.prof_names = {"h2d", "replay", "fold", "proj_u"};
    if (x.draft) x.prof_names.push_back("draft");
    if (x.film) x.prof_names.push_back("film");
    x.prof_names.push_back("build_xin");
    for (size_t li = 0; li < m.mlp.size(); ++li) x.prof_names.push_back("mlp" + std::to_string(li));
    x.prof_names.insert(x.prof_names.end(), {"final_add", "select", "d2h"});
    if ((int)x.prof_names.size() > Ctx::kMaxStages) {
        err = "unsupported: " + std::to_string(x.prof_names.size()) + " round stages exceed the profiler's cap";
        return nullptr;
    }

    for (int i = 0; i < Ctx::kPktSlots; ++i) {
        x.h_pkt[i].resize(x.pkt_max_);
        if (cudaHostRegister(x.h_pkt[i].data(), x.h_pkt[i].size(), cudaHostRegisterDefault) != cudaSuccess) {
            err = "cudaHostRegister staging"; return nullptr;
        }
        x.pkt_reg[i] = true;
        if (cudaEventCreateWithFlags(&x.ev_h2d[i], cudaEventDisableTiming) != cudaSuccess) { err = "event"; return nullptr; }
    }
    if (cudaStreamCreateWithFlags(&x.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&x.ev_round, cudaEventDisableTiming) != cudaSuccess) {
        err = "stream/event"; return nullptr;
    }

    dev->reset();   // zero the streaming state (last_use = -1), same as M6Forecaster::reset()
    if (!x.err_.empty()) { err = x.err_; return nullptr; }
    cudaGetLastError();   // clear any sticky status from probes; failures above are all checked explicitly
    return dev;
}

void M6Device::reset() {
    Ctx& x = *cx_;
    ScopedDevice scoped(x.dev_);
    if (!x.d_ind) return;                          // create() never finished allocating
    cudaStreamSynchronize(x.stream);
#define M6_CUDA_OK(expr)                                                                                   \
    do {                                                                                                   \
        cudaError_t _e = (expr);                                                                           \
        if (_e != cudaSuccess && x.err_.empty()) x.err_ = std::string(#expr) + ": " + cudaGetErrorString(_e); \
    } while (0)
    M6_CUDA_OK(cudaMemsetAsync(x.d_ind, 0, (size_t)x.P * 5 * 4, x.stream));
    M6_CUDA_OK(cudaMemsetAsync(x.d_last_use, 0xFF, (size_t)x.P * 8, x.stream));   // int64 -1 = never used
    M6_CUDA_OK(cudaMemsetAsync(x.d_share, 0, (size_t)x.P * 4, x.stream));
    M6_CUDA_OK(cudaMemsetAsync(x.d_ctx_cur, 0, (size_t)x.C * 4, x.stream));
    if (x.K > 0) {
        M6_CUDA_OK(cudaMemsetAsync(x.d_cbar, 0, (size_t)x.K * x.C * 4, x.stream));
        M6_CUDA_OK(cudaMemsetAsync(x.d_tq, 0, (size_t)x.K * 4, x.stream));
    }
    cudaStreamSynchronize(x.stream);
#undef M6_CUDA_OK
    x.st_ids.clear(); x.st_cnts.clear(); x.st_win_end.clear(); x.st_ctx.clear(); x.st_fold.clear(); x.st_T.clear();
    x.since_ = 0; x.nr_ = false; x.T_last_ = 0; x.windows_done_ = 0;
    x.launched_ = false; x.swap_taken_ = false; x.swaps_last_.clear();
    for (int i = 0; i < Ctx::kPktSlots; ++i) x.h2d_busy[i] = false;   // stream drained above
}

void M6Device::push_window(const int32_t* used_ids, int n_used, const uint8_t* used_counts, int T, bool new_request,
                           const uint16_t* ctx_fp16) {
    Ctx& x = *cx_;   // HOST ONLY: no CUDA call here (see the header)
    const int C = x.C;
    for (int i = 0; i < n_used; ++i) {
        if (used_ids[i] < 0 || used_ids[i] >= x.P) continue;      // reference skips out-of-range ids
        x.st_ids.push_back(used_ids[i]);
        x.st_cnts.push_back(used_counts[i]);
    }
    x.st_win_end.push_back((int32_t)x.st_ids.size());
    x.st_T.push_back(T);

    // standardize the fp16 hidden exactly like M6Forecaster::update (population std clamp 1e-6, fp32 result),
    // and derive the fold flag the same way: "no hidden state" (null) and an all-zero standardized ctx both
    // leave the context EMAs untouched.
    bool present = ctx_fp16 != nullptr;
    size_t at = x.st_ctx.size();
    x.st_ctx.resize(at + C);
    if (present) {
        double sum = 0.0;
        for (int cc = 0; cc < C; ++cc) sum += (double)fp16_to_f32(ctx_fp16[cc]);
        float mu = (float)(sum / C);
        double ss = 0.0;
        for (int cc = 0; cc < C; ++cc) { double d = (double)fp16_to_f32(ctx_fp16[cc]) - mu; ss += d * d; }
        float sd = (float)std::sqrt(ss / C); if (sd < 1e-6f) sd = 1e-6f;
        bool nonzero = false;
        for (int cc = 0; cc < C; ++cc) {
            float v = ((float)fp16_to_f32(ctx_fp16[cc]) - mu) / sd;
            x.st_ctx[at + cc] = v;
            if (v != 0.f) nonzero = true;
        }
        x.st_fold.push_back(nonzero ? 1 : 0);
    } else {
        std::fill(x.st_ctx.begin() + at, x.st_ctx.end(), 0.f);
        x.st_fold.push_back(0);
    }

    // request inputs, as M6Forecaster::update (since uses the pre-increment window index)
    long long widx = x.windows_done_ + (long long)x.st_T.size() - 1;
    x.since_ = (widx == 0 || new_request) ? 0 : x.since_ + 1;
    x.nr_ = new_request;
    x.T_last_ = T;
}

void M6Device::launch_round(const uint8_t* res, float w, float theta, float c_ms, int budget, const M6DraftIn* drafts,
                            float r2_in, float r2_out) {
    Ctx& x = *cx_;
    if (!x.stream) return;
    ScopedDevice scoped(x.dev_);
    const int P = x.P, C = x.C, K = x.K, NRr = x.NR;
    const int W = (int)x.st_T.size();
    const int Etot = (int)x.st_ids.size();
    if ((long long)W >= (1ll << 23)) { if (x.err_.empty()) x.err_ = "too many windows staged in one round"; return; }
    const long long t_base = x.windows_done_;
    // this decision's draft inputs (none given = "no next window", as M6Forecaster::update leaves them)
    const M6DraftIn din = drafts != nullptr ? *drafts : M6DraftIn{};
    const int dnd = (x.draft && din.has_next && din.states != nullptr) ? std::min(std::max(din.nd, 0), kM6DraftMaxRows) : 0;
    if (x.draft) m6_draft_rest(*x.m, din, x.h_drest.data());

    // pair-major CSR of the staged history events, stable in global event order (window-major): replaying a
    // pair's own list in order reproduces update()'s decay/add interleave exactly.
    x.csr_off.assign(P + 1, 0);
    for (int i = 0; i < Etot; ++i) ++x.csr_off[x.st_ids[i] + 1];
    for (int p = 0; p < P; ++p) x.csr_off[p + 1] += x.csr_off[p];
    x.csr_cur.resize(P + 1);
    std::copy(x.csr_off.begin(), x.csr_off.end(), x.csr_cur.begin());
    x.csr_ev.assign(Etot, 0);
    for (int widx = 0; widx < W; ++widx) {
        int end = x.st_win_end[widx], begin = widx ? x.st_win_end[widx - 1] : 0;
        for (; begin < end; ++begin) {
            int id = x.st_ids[begin];
            x.csr_ev[x.csr_cur[id]++] = pack_ev(widx, x.st_cnts[begin]);
        }
    }

    // serialize the round packet: header | fold[W] | ctx[W*C] | csr_off[P+1] | csr_ev[Etot] | res[P]
    const size_t off_fold = sizeof(PktHdr);
    const size_t off_ctx = (off_fold + (size_t)W + 3) & ~(size_t)3;
    const size_t off_csr = off_ctx + (size_t)W * C * 4;
    const size_t off_ev = off_csr + (size_t)(P + 1) * 4;
    const size_t off_res = off_ev + (size_t)Etot * 4;
    // draft models only: | rest[DR] f32 | states[dnd * DS] f32 (4-aligned after res)
    const size_t off_drest = (off_res + (size_t)P + 3) & ~(size_t)3;
    const size_t off_dst = off_drest + (size_t)x.DR * 4;
    const size_t total = x.draft ? off_dst + (size_t)dnd * x.DS * 4 : off_res + (size_t)P;

    const int slot = x.pkt_slot;
    if (x.h2d_busy[slot]) cudaEventSynchronize(x.ev_h2d[slot]);     // only blocks when >= kPktSlots rounds fly
    // Slots and d_pkt were sized in create() for kMaxW windows, so normal rounds skip both blocks below.  A larger
    // round grows them once and keeps the larger size (see Ctx::kMaxW); nothing staged is lost either way.
    if (x.h_pkt[slot].size() < total) {                            // this slot's pinned buffer (its H2D is done)
        if (x.pkt_reg[slot]) { cudaHostUnregister(x.h_pkt[slot].data()); x.pkt_reg[slot] = false; }
        size_t ns = std::max(total, x.h_pkt[slot].size() * 2);
        x.h_pkt[slot].resize(ns);
        if (cudaHostRegister(x.h_pkt[slot].data(), ns, cudaHostRegisterDefault) != cudaSuccess) {
            if (x.err_.empty()) x.err_ = "cudaHostRegister grow"; return;
        }
        x.pkt_reg[slot] = true;
        ++x.grows_;
    }
    if (total > x.pkt_cap) {                                       // the device scratch (syncs M6's stream once)
        cudaStreamSynchronize(x.stream);
        for (int i = 0; i < Ctx::kPktSlots; ++i) x.h2d_busy[i] = false;
        if (x.d_pkt) cudaFree(x.d_pkt);
        size_t ns = std::max(total, x.pkt_cap * 2);
        if (cudaMalloc((void**)&x.d_pkt, ns) != cudaSuccess) {
            x.d_pkt = nullptr; x.pkt_cap = 0;
            if (x.err_.empty()) x.err_ = "cudaMalloc pkt"; return;
        }
        x.pkt_cap = ns;
        ++x.grows_;
    }
    x.last_slot_ = slot;   // (the profiler reads it)
    uint8_t* hb = x.h_pkt[slot].data();
    PktHdr hdr;
    hdr.W = W; hdr.T_last = x.T_last_;
    hdr.since_log = std::log1pf((float)std::min(x.since_, 65536L));   // debug_since_log's value, host-side
    hdr.nr_flag = x.nr_ ? 1.f : 0.f;
    std::memcpy(hb + 0, &hdr, sizeof(hdr));
    for (int i = 0; i < W; ++i) hb[off_fold + i] = x.st_fold[i];
    if ((size_t)W * C) std::memcpy(hb + off_ctx, x.st_ctx.data(), (size_t)W * C * 4);
    std::memcpy(hb + off_csr, x.csr_off.data(), (size_t)(P + 1) * 4);
    if (Etot) std::memcpy(hb + off_ev, x.csr_ev.data(), (size_t)Etot * 4);
    std::memcpy(hb + off_res, res, (size_t)P);
    if (x.draft) {
        std::memcpy(hb + off_drest, x.h_drest.data(), (size_t)x.DR * 4);
        if (dnd > 0) std::memcpy(hb + off_dst, din.states, (size_t)dnd * x.DS * 4);
        ++x.draft_rounds_;
        x.draft_nd_ += dnd;
    }

#define M6_CUDA_OK(expr)                                                                                   \
    do {                                                                                                   \
        cudaError_t _e = (expr);                                                                           \
        if (_e != cudaSuccess && x.err_.empty()) x.err_ = std::string(#expr) + ": " + cudaGetErrorString(_e); \
    } while (0)
    // Profiler bracket (see set_profile): event 0 opens the round and one event closes each stage, in the order of
    // Ctx::prof_names.  While profiling is off this is an integer increment - no CUDA call, no allocation.
    int mark = 0;
    auto staged = [&](void) { if (x.prof_on) cudaEventRecord(x.ev_stg[slot][mark + 1], x.stream); ++mark; };

    if (x.prof_on) cudaEventRecord(x.ev_stg[slot][0], x.stream);
    M6_CUDA_OK(cudaMemcpyAsync(x.d_pkt, hb, total, cudaMemcpyHostToDevice, x.stream));
    M6_CUDA_OK(cudaEventRecord(x.ev_h2d[slot], x.stream));
    x.h2d_busy[slot] = true;
    x.pkt_slot = (slot + 1) % Ctx::kPktSlots;
    staged();                                                       // "h2d"

    const uint8_t* d_fold = (const uint8_t*)(x.d_pkt + off_fold);
    const float* d_ctx = (const float*)(x.d_pkt + off_ctx);
    const int32_t* d_off = (const int32_t*)(x.d_pkt + off_csr);
    const int32_t* d_ev = (const int32_t*)(x.d_pkt + off_ev);
    const uint8_t* d_res = (const uint8_t*)(x.d_pkt + off_res);

    if (W > 0) {   // K1: replay the staged windows' history updates in order (+ last ctx into the persistent slot)
        m6_replay_k<<<grid_for(std::max(P, C), 256), 256, 0, x.stream>>>(
            d_off, d_ev, x.d_alphas, x.d_ind, x.d_last_use, x.d_share, d_ctx, x.d_ctx_cur, P, C, W, x.T_last_, t_base);
    }
    staged();                                                       // "replay" (~0 when W == 0 launched nothing)
    if (W > 0 && K > 0)   // K2: topic EMAs (q from the LAST window; cbar folds every window with a hidden state)
        m6_fold_k<<<K, 256, 0, x.stream>>>(d_ctx, d_fold, W, C, x.d_topic_alpha, x.d_cbar, x.d_tq);
    staged();                                                       // "fold" (~0 when there was no fold)
    // K3: u_r = U_r ctx_t (ctx_t is the persistent last-window context; zeros before any window)
    m6_promu_k<<<grid_for((long long)NRr * x.D, 128), 128, 0, x.stream>>>(x.d_ctx_cur, x.d_U, C, x.D, NRr, x.d_u);
    staged();                                                       // "proj_u"
    const float* d_drest = (const float*)(x.d_pkt + off_drest);
    if (x.draft) {   // K3d: the drafts' x = mean LN - mu, then u += draft_A^T x + draft_U_rest^T rest
        if (dnd > 0) {
            m6_draft_ln_k<<<dnd, 256, 0, x.stream>>>((const float*)(x.d_pkt + off_dst), x.DS, x.d_draft_ln);
            m6_draft_mean_k<<<grid_for(x.DS, 256), 256, 0, x.stream>>>(x.d_draft_ln, dnd, x.DS, x.d_draft_mu,
                                                                       x.d_draft_x);
        }
        m6_draft_u_k<<<NRr * x.D, 256, 0, x.stream>>>(x.d_draft_x, x.d_draft_At, x.d_draft_Ur, d_drest, x.DS, x.DR,
                                                     x.D, dnd > 0 ? 1 : 0, x.d_u);
        staged();                                                   // "draft"
    }
    if (x.film && x.draft) {   // K3b with draft input: the hidden unit also reads film_dA x + film_d_rest rest
        m6_film1d_k<<<x.F1, 256, 0, x.stream>>>(x.d_ctx_cur, x.d_film_w1, x.d_film_b1, C, x.d_draft_x, x.d_film_dA,
                                                x.DS, dnd > 0 ? 1 : 0, x.d_film_dr, d_drest, x.DR, x.d_film_h1);
        m6_film2_k<<<grid_for(x.F2, 128), 128, 0, x.stream>>>(x.d_film_h1, x.d_film_w2, x.d_film_b2, x.F1, x.F2,
                                                               x.d_film_gb);
        staged();                                                   // "film"
    } else if (x.film) {   // K3b: gb = film_c2 relu(film_c1 ctx_t), from the same persistent ctx as proj_u
        m6_film1_k<<<x.F1, 256, 0, x.stream>>>(x.d_ctx_cur, x.d_film_w1, x.d_film_b1, C, x.d_film_h1);
        m6_film2_k<<<grid_for(x.F2, 128), 128, 0, x.stream>>>(x.d_film_h1, x.d_film_w2, x.d_film_b2, x.F1, x.F2,
                                                               x.d_film_gb);
        staged();                                                   // "film"
    }
    // K4: features + scores + MLP input rows (t_last = the index of this round's final window; -1 before any)
    m6_build_xin_k<<<grid_for(P, 128), 128, 0, x.stream>>>(
        x.d_ind, x.d_last_use, x.d_share, x.d_rank, x.d_u, x.d_E, x.D, NRr, x.d_tq, hdr.nr_flag, hdr.since_log, K,
        x.score_in, x.req_meta, x.IW, P, t_base + (W > 0 ? W - 1 : -1), x.d_xin, x.d_sbuf);
    staged();                                                       // "build_xin"
    // K5: the MLP stages (Linear/ReLU alternating; no ReLU after the last).  xin rows are IW wide and every
    // later stage's input is at most maxW wide, so one ping-pong pair of P*maxW buffers serves all depths.
    const float* in = x.d_xin;
    for (size_t li = 0; li < x.m->mlp.size(); ++li) {
        const M6Dense& L = x.m->mlp[li];
        bool last = li + 1 == x.m->mlp.size();
        float* outb = last ? x.d_logits : (li % 2 == 0 ? x.d_act_a : x.d_act_b);
        const float* gb = (x.film && li == 0) ? x.d_film_gb : nullptr;   // FiLM on the first stage only
        m6_mlp_k<<<grid_for((long long)P * L.out, 256), 256, 0, x.stream>>>(in, x.d_mlp_wt[li], x.d_mlp_b[li], P,
                                                                           L.in, L.out, last ? 0 : 1, gb, outb);
        in = outb;
        staged();                                                   // "mlp<i>"
    }
    // K6: logits = ((mlp_out + s) + b)
    m6_final_add_k<<<grid_for((long long)P * NRr, 256), 256, 0, x.stream>>>(x.d_logits, x.d_sbuf, x.d_b, P * NRr, x.d_logits);
    staged();                                                       // "final_add"
    // K7: per-layer swap selection (block per layer; dynamic shared = V[NE] + res[NE] + cand[NE] + vict[NE]).
    // Each layer emits at most cap = min(NE, budget) records at stride cap, which is all the global cut to
    // `budget` can ever use (see m6_select_k), so the D2H below moves n_layers*(4 + cap*12) bytes.
    const int cap = std::min(x.NE, std::max(budget, 0));
    const bool card = x.pairing_ == M6Pairing::kCard;
    if (card) {   // V for every pair (into the select buffer, which is larger than P floats); the host selects
        m6_values_k<<<grid_for(P, 256), 256, 0, x.stream>>>(x.d_logits, d_res, x.d_range_len, NRr, w, c_ms, r2_in, r2_out,
                                                            P, (float*)x.d_selbuf);
        x.res_card_.assign(res, res + P);
        x.theta_last_ = theta;
    } else {
        int nthr = std::min(1024, std::max(32, ((x.NE + 31) / 32) * 32));
        m6_select_k<<<x.NL, nthr, m6_select_smem(x.NE), x.stream>>>(x.d_logits, d_res, x.d_range_len, NRr, w, theta,
                                                                    c_ms, x.NE, r2_in, r2_out, cap, cap, x.d_counts, x.d_recs);
    }
    staged();                                                       // "select"
    const size_t d2h_bytes = card ? (size_t)P * 4 : (size_t)x.NL * 4 + (size_t)x.NL * cap * sizeof(SelRec);
    M6_CUDA_OK(cudaMemcpyAsync(x.h_swap, x.d_selbuf, d2h_bytes, cudaMemcpyDeviceToHost, x.stream));
    M6_CUDA_OK(cudaEventRecord(x.ev_round, x.stream));
    staged();                                                       // "d2h"
#undef M6_CUDA_OK
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess && x.err_.empty()) x.err_ = std::string("kernel launch: ") + cudaGetErrorString(le);
    // One mark per name, always: a stage that launched nothing still closes its event (~0 GPU time), so the marks
    // in ev_stg stay lined up with Ctx::prof_names.  A drift here would make profile_add_round read an event that
    // was never recorded, which is exactly the kind of bug worth failing loudly on.
    if (x.prof_on && mark != (int)x.prof_names.size() && x.err_.empty())
        x.err_ = "profiler: stage marks (" + std::to_string(mark) + ") != stage names ("
                 + std::to_string(x.prof_names.size()) + ")";

    x.cap_last_ = cap;
    x.windows_done_ += W;
    x.st_ids.clear(); x.st_cnts.clear(); x.st_win_end.clear(); x.st_ctx.clear(); x.st_fold.clear(); x.st_T.clear();
    x.launched_ = true; x.swap_taken_ = false; x.budget_last_ = budget;
}

bool M6Device::round_ready() {
    Ctx& x = *cx_;
    if (!x.launched_) return false;
    ScopedDevice scoped(x.dev_);
    return cudaEventQuery(x.ev_round) == cudaSuccess;
}

bool M6Device::take_swaps(std::vector<M6Swap>& out, bool wait) {
    Ctx& x = *cx_;
    if (!x.launched_) { out.clear(); return false; }
    ScopedDevice scoped(x.dev_);
    const auto tk0 = std::chrono::steady_clock::now();   // the wait for the GPU forecast, counted from entry
    if (!round_ready()) {
        if (!wait) return false;
        cudaEventSynchronize(x.ev_round);
    }
    const auto tk1 = std::chrono::steady_clock::now();
    if (!x.swap_taken_ && x.pairing_ == M6Pairing::kCard) {   // V is in h_swap; pair across the card's layers here
        // STRATA_M6_FAST_SELECT=0: the reference selection (the same list; for A/B timing)
        static const bool fast = [] { const char* e = std::getenv("STRATA_M6_FAST_SELECT"); return e == nullptr || std::atoi(e) != 0; }();
        x.swaps_last_ = (fast ? m6_select_card_fast : m6_select_card)(
            (const float*)x.h_swap, x.res_card_.data(), x.NL, x.NE,
            x.cards_.empty() ? m6_default_cards(x.NL) : x.cards_, x.theta_last_, x.budget_last_);
        x.swap_taken_ = true;
    }
    if (!x.swap_taken_) {
        // Global merge of the per-layer margin-descending lists: exactly m6_choose_swaps' final steps - every
        // layer's swaps in (layer asc, i asc) order, stable_sort by margin desc (ties keep that order), cut to
        // budget.  A max-heap over the n_layers list heads yields that same order (a tie goes to the lower layer,
        // and a layer's own records come out in list order) in O(budget log n_layers) instead of gathering up to
        // n_layers * cap records into a vector and stable_sorting them here, which would dominate the round's host
        // cost.  The kernel wrote at stride cap = min(n_expert, budget), which is all one
        // layer can contribute to a list of `budget` entries (see m6_select_k).
        const int nl = x.NL;
        const int* counts = (const int*)x.h_swap;
        const SelRec* recs = (const SelRec*)(x.h_swap + (size_t)nl * 4);
        const int stride = std::max(x.cap_last_, 1);
        std::vector<int> pos((size_t)nl, 0), left((size_t)nl, 0), heap;
        heap.reserve((size_t)nl);
        auto margin_of = [&](int l) { return recs[(size_t)l * stride + pos[l]].margin; };
        auto better = [&](int a, int b) { float ka = margin_of(a), kb = margin_of(b);
                                          return ka > kb || (ka == kb && a < b); };
        auto sift_up = [&](int i) {
            while (i > 0) { int p = (i - 1) / 2; if (!better(heap[i], heap[p])) break; std::swap(heap[i], heap[p]); i = p; }
        };
        auto sift_down = [&](int i) {
            for (int n = (int)heap.size(); n > 0;) {
                int l = 2 * i + 1, r = l + 1, best = i;
                if (l < n && better(heap[l], heap[best])) best = l;
                if (r < n && better(heap[r], heap[best])) best = r;
                if (best == i) break;
                std::swap(heap[i], heap[best]);
                i = best;
            }
        };
        for (int l = 0; l < nl; ++l) {
            left[l] = std::min(counts[l], stride);            // defensive: the kernel never writes more than cap
            if (left[l] > 0) { heap.push_back(l); sift_up((int)heap.size() - 1); }
        }
        std::vector<M6Swap> all;
        if (x.budget_last_ > 0) all.reserve((size_t)x.budget_last_);
        while (!heap.empty() && (int)all.size() < x.budget_last_) {
            const int l = heap[0];
            const SelRec& r = recs[(size_t)l * stride + pos[l]];
            all.push_back({r.margin, l, r.e_in, r.e_out});
            if (++pos[l] >= left[l]) {                        // this layer's list is spent: replace the root
                heap[0] = heap.back();
                heap.pop_back();
            }
            sift_down(0);
        }
        x.swaps_last_ = std::move(all);
        x.swap_taken_ = true;
    }
    out = x.swaps_last_;
    const auto tk2 = std::chrono::steady_clock::now();
    x.t_wait_ms_ = std::chrono::duration<double, std::milli>(tk1 - tk0).count();
    x.t_sel_ms_ = std::chrono::duration<double, std::milli>(tk2 - tk1).count();
    return true;
}

void M6Device::take_timings(double& wait_ms, double& select_ms) const {
    wait_ms = cx_->t_wait_ms_;
    select_ms = cx_->t_sel_ms_;
}

void M6Device::set_pairing(M6Pairing pairing, const std::vector<M6Card>& cards) {
    Ctx& x = *cx_;
    x.pairing_ = pairing;
    x.cards_ = cards;
}

void M6Device::debug_logits(std::vector<float>& out) {
    Ctx& x = *cx_;
    ScopedDevice scoped(x.dev_);
    cudaStreamSynchronize(x.stream);
    out.resize((size_t)x.P * x.NR);
    cudaMemcpy(out.data(), x.d_logits, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
}

bool M6Device::debug_topic_state(std::vector<float>& cbar_out, std::vector<float>& tq_out) {
    Ctx& x = *cx_;
    ScopedDevice scoped(x.dev_);
    cudaStreamSynchronize(x.stream);
    if (x.K <= 0) return false;
    cbar_out.resize((size_t)x.K * x.C);
    tq_out.resize((size_t)x.K);
    if (cudaMemcpy(cbar_out.data(), x.d_cbar, cbar_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(tq_out.data(), x.d_tq, (size_t)x.K * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return true;
}

// ------------------------------------------------------------------ optional per-stage GPU timing
void M6Device::set_profile(bool on) {
    Ctx& x = *cx_;
    if (!x.stream) return;
    ScopedDevice scoped(x.dev_);
    if (on == x.prof_on) return;
    if (!on) { x.prof_on = false; return; }                   // the events stay allocated for a later re-enable
    const int nst = (int)x.prof_names.size();
    if (nst <= 0 || nst > Ctx::kMaxStages) {
        if (x.err_.empty()) x.err_ = "profiler: stage count out of range";
        return;
    }
    for (int s = 0; s < Ctx::kPktSlots; ++s) {
        for (int i = 0; i <= nst; ++i) {
            if (x.ev_stg[s][i]) continue;
            // default flags: these events are measured, unlike ev_round / ev_h2d (which are only ever queried and
            // so are created with cudaEventDisableTiming - a timing call on one of those fails).
            if (cudaEventCreate(&x.ev_stg[s][i]) != cudaSuccess) {
                if (x.err_.empty()) x.err_ = "profiler: cudaEventCreate";
                return;                                       // prof_on stays false
            }
        }
    }
    x.prof_sum.assign((size_t)nst, 0.0);
    x.prof_rounds = 0;
    x.prof_on = true;
}

bool M6Device::profile_add_round() {
    Ctx& x = *cx_;
    // every early exit names itself in last_error(): a profiling pass that silently folds nothing is a debugging
    // session wasted, and this path is never on the engine's (so the strings cost nothing where it matters).
    if (!x.stream) { if (x.err_.empty()) x.err_ = "profiler: no stream"; return false; }
    if (!x.prof_on) { if (x.err_.empty()) x.err_ = "profiler: set_profile(true) never succeeded"; return false; }
    if (!x.launched_) { if (x.err_.empty()) x.err_ = "profiler: no round launched"; return false; }
    ScopedDevice scoped(x.dev_);
    if (cudaStreamSynchronize(x.stream) != cudaSuccess) {                // by design: profiling serializes the round
        if (x.err_.empty()) x.err_ = std::string("profiler: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int slot = x.last_slot_;
    for (size_t i = 0; i < x.prof_sum.size(); ++i) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, x.ev_stg[slot][i], x.ev_stg[slot][i + 1]) != cudaSuccess) {
            if (x.err_.empty()) x.err_ = "profiler: cudaEventElapsedTime";
            return false;
        }
        x.prof_sum[i] += (double)ms * 1000.0;                 // microseconds
    }
    ++x.prof_rounds;
    return true;
}

void M6Device::profile_reset() {
    Ctx& x = *cx_;
    std::fill(x.prof_sum.begin(), x.prof_sum.end(), 0.0);
    x.prof_rounds = 0;
}

bool M6Device::profile_report(std::vector<std::string>& names, std::vector<double>& mean_us, long long& rounds) const {
    Ctx& x = *cx_;
    names = x.prof_names;
    mean_us.assign(x.prof_names.size(), 0.0);
    rounds = x.prof_rounds;
    if (x.prof_rounds <= 0 || x.prof_sum.size() != x.prof_names.size()) return false;
    for (size_t i = 0; i < mean_us.size(); ++i) mean_us[i] = x.prof_sum[i] / (double)x.prof_rounds;
    return true;
}

std::string M6Device::last_error() const { return cx_->err_; }

long long M6Device::packet_grows() const { return cx_->grows_; }

void M6Device::draft_counts(long long& rounds, long long& drafts) const {
    rounds = cx_->draft_rounds_;
    drafts = cx_->draft_nd_;
}

}   // namespace strata::core
