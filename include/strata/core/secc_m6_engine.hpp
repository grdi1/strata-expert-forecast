#pragma once
// The host-only pieces the engine wires around the CUDA forecaster (names and terms: secc_m6.hpp).
// Nothing here calls CUDA, so all of it is unit-tested without a GPU or a model (tests/core/secc_m6_engine_test.cpp,
// ctest `secc_m6_engine`):  the per-window routing capture that becomes M6's used set, the new-request rule, the
// fp16 rounding of the hidden state, and the shadow/apply round log.  The engine side (src/program/generate.cpp) owns
// the orchestration and every M6Device call; this header may hold a `M6Device*` but never dereferences one.
//
// Shadow mode forecasts and logs what M6 would swap while the stock adaptive tier keeps deciding; apply mode swaps
// what M6 chose.  "Production" below is the stock tier's own choice (decayed usage).
//
// ---------------------------------------------------------------------------
// THE ROUND LOG (--secc-m6-log PATH).  Written once per adaptive-tier round in shadow and apply mode, by ONE
// thread per boot: shadow writes on the decode (loop) thread at the round after the one it describes - M6's result
// is only known then - and apply writes on the tier's job thread, where both lists exist.  Little-endian,
// byte-packed, no padding.
//
//   header:  char magic[8] = "SECCM6L1"
//            i32 version (= 1)
//            i32 mode        1 shadow, 2 apply (the boot's; every record repeats it)
//            i32 n_layers    i32 n_expert
//            i32 budget      the round cap the controller was given (a_cap)
//            f32 ctrl_w  f32 ctrl_theta  f32 ctrl_c     (the SECCF2 controller scalars)
//   then one record per round:
//     i64 round             the asynchronous tier's round number (1-based, `a_rounds`)
//     i64 win               the engine's verify-window index when that round started
//     i32 mode              1 shadow, 2 apply
//     i32 fallback          why M6 did not decide: 0 none, 1 warm-up, 2 device error,
//                           3 the round was never launched, 4 its result was not ready.
//                           A warm-up round still RAN and still carries M6's list below (the engine launches every
//                           round from the first, so the forecaster's history advances while its choice does not
//                           count); a reader that measures agreement keeps fallback 0 and reports fallback 1 apart.
//     i32 flags             bit0: M6's result was not ready when it was collected
//                           bit1: M6's list was applied (apply mode only)
//     i32 n_prod            production's swaps for this round (the usage-EMA choice)
//     i32 n_m6              M6's swaps: shadow = what the controller chose, apply = what was APPLIED after
//                           the engine's per-swap rules (a slot to take, `in` not resident, no helper hold),
//                           so a rule that dropped one of M6's pairs shows up here as a shorter list
//     then n_prod x { i32 layer; i32 in; i32 out; }
//     then n_m6   x { i32 layer; i32 in; i32 out; f32 margin; }
//
// ---------------------------------------------------------------------------
// THE LOGITS SIDE LOG (PATH.logits, beside the round log).  Every 100th round of a shadow boot appends the raw
// forward logits of the round it collects, so an offline replay of the same boot's trace can be compared with the
// engine's own state (an F-parity check).  One record per dumped round, same byte order:
//     i64 round   i64 win   i32 n_pairs   i32 n_ranges   f32[n_pairs * n_ranges]
// The file has no header: each record carries its own shape.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

class M6Device;   // the CUDA path (secc_m6_cuda.hpp); declared only so a session can hold one, never used here

/// True when this build links the CUDA M6 library.  CMake defines STRATA_SECC_M6=1 on the engine target in CUDA
/// builds (never for the gfx906 HIP-compat build, and not at all for Metal/SYCL); with it false --secc-m6 says
/// "not available in this build" once at start and M6 stays off.  Undefined means off, so plain `#if` works too.
#ifndef STRATA_SECC_M6
#define STRATA_SECC_M6 0
#endif
constexpr bool kM6Built = STRATA_SECC_M6 != 0;

// ---- the fp16 rounding of the hidden state ---------------------------------------------------------------
// M6 was trained on the hidden states of a .hidden trace, which stores them as fp16, so the engine must hand the
// forecaster the SAME rounded vector: round-to-nearest-even, exactly what the .hidden pack does (secc_f32_to_f16).
// `dst` gets n halves; a null `src` writes n zeros.  No allocation.
void m6_hidden_to_f16(uint16_t* dst, const float* src, int n);

// ---- the window's used set ------------------------------------------------------------------------------
// What the trainer builds from the routing trace: the sorted unique pair ids
// (layer * n_expert + expert) that at least one row routed in this verify window, and for each of them the number
// of (row, k) hits capped at 255.  Fed from `drive_pool_multi`, once per layer per window, on the decode thread.
// One begin/layer*/finish per window; the buffers are reused, so nothing allocates after the first window that
// needs more entries than any before it (and `reserve` in init makes even that rare).
class M6WindowCapture {
  public:
    /// Sizes it from the model and reserves for a full window of `max_rows` rows x `k` ids per layer.
    /// Idempotent; re-init with the same shape keeps the buffers.
    void init(int32_t n_layers, int32_t n_expert, int32_t max_rows, int32_t k);
    bool armed() const { return P_ > 0; }

    void begin();   // at window open: clears the previous window (no free, no zeroing of the whole table)

    /// One layer's routing.  Out-of-range layers and ids are ignored (a wrong id would be a wrong pair).
    void layer(int64_t layer, int64_t n_tok, int64_t k, const int32_t* ids);

    /// Sorted unique ids + their capped counts.  The arrays are the capture's own and stay valid until begin().
    void finish(const int32_t*& ids, int& n_ids, const uint8_t*& counts);

    int64_t hits() const { return hits_; }        ///< (row, k) entries seen this window (a sanity count)
    int64_t layers_seen() const { return layers_seen_; }

  private:
    int32_t n_layers_ = 0, n_expert_ = 0, P_ = 0;
    std::vector<uint16_t> cnt_;        ///< [P] this window's rows routing each pair (saturating at 255)
    std::vector<int32_t> touched_;     ///< the pairs with cnt_ > 0, in arrival order
    std::vector<int32_t> ids_;         ///< ... sorted, what finish() hands out
    std::vector<uint8_t> counts_;      ///< ... aligned with ids_
    int64_t hits_ = 0, layers_seen_ = 0;
};

// ---- new-request rule -----------------------------------------------------------------------------------
/// The trainer's rule: a window starts a new request when it is the first of the boot, when its window index
/// does not follow the previous one, or when its first position is not the previous window's last kept position.
/// (The engine's counters decide, never an HTTP boundary: a trace does not record those.)
class M6RequestTracker {
  public:
    bool update(int64_t win, int64_t pos, int keep);   ///< -> new_request for THIS window
    /// Draft input: whether a window (win, pos) that has not been verified yet would CONTINUE the request of the last one
    /// updated - the same rule as update(), negated, with no state change (the net's has_next input).  False before any update.
    bool continues(int64_t win, int64_t pos) const {
        return have_ && win == prev_win_ + 1 && (pos - (prev_pos_ + prev_keep_) <= 1) &&
               (pos - (prev_pos_ + prev_keep_) >= -1);
    }
    void reset() { have_ = false; }
    int64_t windows() const { return windows_; }

  private:
    bool have_ = false;
    int64_t prev_win_ = 0, prev_pos_ = 0;
    int prev_keep_ = 0;
    int64_t windows_ = 0;
};

// ---- the shadow/apply log ------------------------------------------------------------------------------
enum class M6Mode : int { kOff = 0, kShadow = 1, kApply = 2 };
/// Why M6 did not decide this round (the log's `fallback` field and the end-of-session counters).
enum class M6Fallback : int { kNone = 0, kWarmup = 1, kError = 2, kNotLaunched = 3, kNotReady = 4 };
constexpr int kM6FallbackCount = 5;
const char* m6_fallback_name(M6Fallback f);
inline const char* m6_mode_name(M6Mode m) { return m == M6Mode::kApply ? "apply" : (m == M6Mode::kShadow ? "shadow" : "off"); }

/// One swap in a log record.  Production's rows carry margin 0 (it ranks by decayed usage, not by value).
struct M6SwapRec {
    int32_t layer = 0, in = 0, out = 0;
    float margin = 0.f;
};

/// The round log writer (format above).  `open` writes the header; a failed write turns the log off with a
/// message on stderr once - M6 must never break a session because its side file cannot be written.
class M6RoundLog {
  public:
    ~M6RoundLog() { close(); }
    bool open(const std::string& path, M6Mode mode, int32_t n_layers, int32_t n_expert, int32_t budget,
              float ctrl_w, float ctrl_theta, float ctrl_c, std::string& err);
    void close() { if (f_ != nullptr) { std::fclose(f_); f_ = nullptr; } }
    bool ok() const { return f_ != nullptr; }
    void write_round(int64_t round, int64_t win, M6Mode mode, M6Fallback fallback, bool not_ready, bool applied,
                     const std::vector<M6SwapRec>& prod, const std::vector<M6SwapRec>& m6);
    int64_t rounds_written = 0;

  private:
    std::FILE* f_ = nullptr;
    bool complained_ = false;
};

/// The logits side log (PATH.logits, format above).  Same self-turning-off rule as M6RoundLog.
class M6LogitsLog {
  public:
    ~M6LogitsLog() { close(); }
    bool open(const std::string& path, std::string& err);
    void close() { if (f_ != nullptr) { std::fclose(f_); f_ = nullptr; } }
    bool ok() const { return f_ != nullptr; }
    void write(int64_t round, int64_t win, const float* logits, int32_t n_pairs, int32_t n_ranges);
    int64_t records_written = 0;

  private:
    std::FILE* f_ = nullptr;
    bool complained_ = false;
};

/// The end-of-session counters (printed beside the asynchronous tier's own line).  Touched by whichever thread
/// runs the code that owns the round (the loop thread in shadow, the job thread in apply), so a round is counted
/// by exactly one of them; plain integers, no atomics needed for what they are worth.
struct M6Stats {
    int64_t windows = 0;                                       ///< windows captured since boot
    int64_t rounds = 0;                                        ///< rounds M6 was asked about
    int64_t launched = 0;                                      ///< ... of which a round really ran on the GPU
    int64_t decided = 0;                                       ///< apply: rounds whose swaps came from M6
    int64_t not_ready = 0;                                     ///< results collected too late (shadow) / a wait skipped
    int64_t fallback[kM6FallbackCount] = {};                   ///< by M6Fallback
    int64_t prod_swaps = 0, m6_swaps = 0;                      ///< summed, for the per-round means
    int64_t logits_records = 0;                                ///< PATH.logits records written

    void add_fallback(M6Fallback f) { ++fallback[(int) f]; }
};

}   // namespace strata::core
