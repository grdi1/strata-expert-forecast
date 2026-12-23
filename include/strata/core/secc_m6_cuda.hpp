#pragma once
// The CUDA path of the expert forecaster and its swap controller (names and terms: secc_m6.hpp).
// M6Device mirrors the CPU reference (secc_m6.hpp): same streaming semantics, same selection rule, fp32 math.
// The decode thread never waits on the GPU: push_window() stages on the host with no CUDA call at all,
// launch_round() enqueues one H2D plus the round's kernels on a private non-blocking stream and returns,
// round_ready()/take_swaps() poll and collect.  Every size comes from M6Config at run time - nothing here is
// specific to one model's grid.  tests/core/secc_m6_cuda_parity_test.cpp compares it with the CPU reference.
// CUDA builds only: secc_m6_cuda.cu lives in the secc_m6_cuda static library, absent from HIP/Metal/SYCL builds.
//
// Threading: every method below may be called from any thread, including one whose current CUDA device is another
// GPU (the engine's decode thread).  Each selects this device for its own calls and puts the caller's current
// device back before returning; nothing here changes the caller's device permanently.
#include "strata/core/secc_m6.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

// Number of usable CUDA devices (0 when the runtime cannot see any).  Lets a test skip (exit 77) before it
// tries to create an M6Device; implemented in secc_m6_cuda.cu so callers need no CUDA headers themselves.
int m6_cuda_device_count();

class M6Device {
  public:
    ~M6Device();
    M6Device(const M6Device&) = delete;
    M6Device& operator=(const M6Device&) = delete;

    // Upload the model's tensors once (fp32), allocate device state, create a non-blocking stream.  `device` is
    // the CUDA device index; on failure returns null with err set ("no-device: ..." when the index does not
    // exist).  The model must outlive the M6Device (only pointers into it are kept).
    static std::unique_ptr<M6Device> create(const M6Model& m, int device, std::string& err);

    // New boot: same state as M6Forecaster::reset() (zero EMAs, never-used, zero ctx/cbar/tq, since 0).
    void reset();

    // Per window, HOST ONLY - no CUDA call at all.  Stages the window's used ids/counts/T and does the cheap
    // per-window work on the CPU exactly as M6Forecaster::update does it: standardize the fp16 ctx (population
    // std clamp 1e-6), decide the topic-fold flag (fold only when the standardized ctx is non-zero - a null or
    // all-zero ctx means "no hidden state" and leaves the EMAs untouched), and advance new_request / since.
    void push_window(const int32_t* used_ids, int n_used, const uint8_t* used_counts, int T, bool new_request,
                     const uint16_t* ctx_fp16);

    // Per round: one H2D of everything staged since the last round plus the residency res[n_layers*n_expert],
    // then kernels that replay the staged windows' history updates in order on the device-resident state, fold
    // the topic EMAs (q from the LAST window), u_r = U_r ctx_t, per pair the features / scores / MLP / logits /
    // F / V, and the per-layer swap selection identical to m6_choose_swaps; then a D2H of the swap candidates
    // into pinned host memory and an event.  Returns immediately (it may briefly wait only when several rounds
    // are in flight beyond a small pinned ring).  budget is the cap applied by take_swaps() after the global
    // margin sort, exactly like m6_choose_swaps' last step.
    //
    // create() sizes every packet buffer for 64 staged windows and 8 * n_pairs history events, so a normal round
    // never allocates and never synchronizes.  A larger round still runs: it grows the buffers once (a stream sync
    // and a cudaMalloc that one time; packet_grows() counts them) instead of failing.
    //
    // Draft input (a model with the draft option): `drafts` is what the engine knows about the window after the last one
    // pushed (M6DraftIn, secc_m6.hpp); null means "no next window".  Its states are copied into the round's pinned
    // packet here (nd * draft_state_dim floats; nothing keeps the pointer), the token's embedding row is looked up on
    // the host, and the device rounds the states to fp16, layer-norms and averages them (profiler stage "draft").
    // Ignored by a model without the option.
    //
    // r2_in / r2_out (default 0,0) add r2_x * F[R2] to the value of a candidate (non-resident pair) / a victim
    // (resident pair), exactly as m6_choose_swaps does.
    void launch_round(const uint8_t* res, float w, float theta, float c_ms, int budget,
                      const M6DraftIn* drafts = nullptr, float r2_in = 0.f, float r2_out = 0.f);

    // How the selection pairs candidates and victims (default M6Pairing::kLayer: the per-layer kernel).  kCard: a round
    // computes V on the device (the same expression as the selection kernel's) and copies it to the host; take_swaps()
    // then selects with m6_select_card_fast over `cards` on the CALLING thread, which may wait, and returns swaps with
    // layer_out set.  Call before the first launch_round; not thread-safe against a round.
    void set_pairing(M6Pairing pairing, const std::vector<M6Card>& cards);

    // Diagnostics: rounds launched with the draft path and the drafts they read (0, 0 without the option).
    void draft_counts(long long& rounds, long long& drafts) const;

    // cudaEventQuery on the last round; never blocks.  False when no round was ever launched.
    bool round_ready();

    // The last finished round's swaps (margin desc, ties by layer then i, cut to budget).  Returns false when
    // the round is not ready and !wait.  Repeat calls after readiness return the same list.
    bool take_swaps(std::vector<M6Swap>& out, bool wait);

    // Counters only, no decision reads them: the split of the LAST take_swaps() call that collected a round.
    // wait_ms = the wait for the GPU forecast at entry (0 when it was ready already), select_ms = the host-side
    // selection (card pairing) or merge (layer pairing) after it, plus copying the list out.
    void take_timings(double& wait_ms, double& select_ms) const;

    // --- Optional GPU-time profiling, for tests/core/secc_m6_bench.cpp only; OFF by default and free while off
    // (launch_round then records no events).  While on, every stage of a round is bracketed with cudaEvents on the
    // round's stream.  profile_add_round() waits for the last launched round and folds its per-stage GPU times into
    // an average kept here, so it BLOCKS - it serializes the pipeline by design (a profiling path, never the
    // engine's).  profile_report() returns the stage names with their mean microseconds over the folded rounds.
    void set_profile(bool on);
    bool profile_add_round();
    void profile_reset();
    bool profile_report(std::vector<std::string>& names, std::vector<double>& mean_us, long long& rounds) const;

    // Synchronous copy of the last round's logits [P, n_ranges] (raw, pre-sigmoid) for the parity harness.
    void debug_logits(std::vector<float>& out);

    // Parity-harness diagnostic: raw per-topic state after the last round - cbar rows [n_topic, ctx_dim] and
    // tq [n_topic].  Returns false when n_topic is 0.
    bool debug_topic_state(std::vector<float>& cbar_out, std::vector<float>& tq_out);

    // Last CUDA/usage error observed by this device ("empty" = none).  Diagnostics only; never a decision input.
    std::string last_error() const;

    // Rounds that outgrew the packet presize (see launch_round); 0 in normal engine use.
    long long packet_grows() const;

  private:
    M6Device();
    struct Ctx;                       // pimpl: keeps every CUDA type and buffer out of this header
    std::unique_ptr<Ctx> cx_;
};

}   // namespace strata::core
