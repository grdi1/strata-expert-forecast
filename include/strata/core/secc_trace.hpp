#pragma once
// The routing-trace sidecar and the host timers of the expert forecaster (SECC, see secc_m6.hpp).  Pure host code.
//
// --dump-routing PATH writes which experts every layer routed; that stream alone does not say which rows were verify
// windows, how many of them were kept, or when.  PATH.windows does: one record per verify window, written at commit.
// Layout (little-endian, byte-packed):
//   header: "SECCWIDX"  i32 version (= 1)  i32 spec_max  i32 n_layers
//   record: i64 win     the verify-window index since the engine started (the .hidden stream uses the same numbers)
//           i64 pos     the position of the window's first row
//           i32 T       rows verified
//           i32 keep    rows kept (accepted drafts + 1)
//           i64 t_open_us, t_commit_us   microseconds since the Unix epoch
//           i32 row_in[T]    input token of each row
//           i32 row_out[T]   the target model's token after each row
//           i32 drafts[T-1]  f32 dprobs[T-1]   the draft tokens and their probabilities (absent for T = 1)
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace strata::core {

struct SeccWindowInfo {
    int64_t win = 0, pos = 0;
    int T = 0, n_keep = 0, n_drafts = 0;
    const int32_t* row_in = nullptr;
    const int32_t* row_out = nullptr;
    const int32_t* drafts = nullptr;
    const float* dprobs = nullptr;
    int64_t t_open_us = 0, t_commit_us = 0;
};

bool secc_sidecar_write_header(std::FILE* f, int spec_max, int n_layers);
void secc_sidecar_write_window(std::FILE* f, const SeccWindowInfo& w);

/// STRATA_SECC_PROF=1: cumulative host wall-clock of the per-window and per-round hooks, printed at every request's end.
bool secc_prof_env();

struct SeccProf {
    int64_t sidecar_n = 0, sidecar_us = 0;   ///< the .windows record: write + flush
    int64_t hidrec_n = 0, hidrec_us = 0;     ///< the .hidden record: fp16 pack + write + flush
    int64_t m6_upd_n = 0, m6_upd_us = 0;     ///< per window: used set + fp16 rounding + push_window (decode thread)
    int64_t m6_fc_n = 0, m6_fc_us = 0;       ///< per round: launch_round, the host part of the forecast
    int64_t m6_ctl_n = 0, m6_ctl_us = 0;     ///< per round: take_swaps(wait), the wait for the chosen swaps

    void emit(std::FILE* out) const;         ///< one cumulative line per group that has something to say
};
SeccProf& secc_prof();   ///< the process-wide instance

/// Adds its own lifetime to *acc; a no-op when acc is null.
struct SeccTick {
    int64_t* const acc;
    int64_t* const n;
    const std::chrono::steady_clock::time_point t0;
    explicit SeccTick(int64_t* a, int64_t* cnt = nullptr)
        : acc(a), n(cnt), t0(a != nullptr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {
        if (n != nullptr) ++*n;
    }
    SeccTick(const SeccTick&) = delete;
    SeccTick& operator=(const SeccTick&) = delete;
    ~SeccTick() {
        if (acc != nullptr)
            *acc += (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }
};

/// A tick on one SeccProf field, or a no-op unless STRATA_SECC_PROF=1.
inline SeccTick secc_tick(int64_t SeccProf::*field, int64_t SeccProf::*count = nullptr) {
    if (!secc_prof_env()) return SeccTick(nullptr);
    SeccProf& p = secc_prof();
    return SeccTick(&(p.*field), count != nullptr ? &(p.*count) : nullptr);
}

}   // namespace strata::core
