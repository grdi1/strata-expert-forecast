// A microbenchmark of the forecaster's GPU round (M6Device, src/core/secc_m6_cuda.cu): what a decode window costs the
// host thread and how long a round takes on the GPU, on a synthetic stream sized like a real one.  Not registered with
// ctest: it needs a GPU, a full-size SECCF2 file to be meaningful, and its output is numbers rather than a verdict (except
// the two gates printed at the end: 0.5 ms of host time per window, everything included, and 20 ms per round).
//
// The stream is synthetic but sized like a decode stream: every window reports about --ids DISTINCT used pairs
// spread over all layers with counts 1..T and T rows, the fp16 hidden state drifts slowly from window to window
// (an AR(1) walk with a jump at every request boundary, so it looks like a hidden state and not white noise), a
// new request starts every --req-every windows, and the residency holds exactly 256 experts per layer and is
// updated by applying the swaps the rounds return.  Nothing here reads or writes the engine.
//
// Two passes over the same stream (same seed -> identical inputs):
//   pipelined  - the way the engine runs: launch_round right after a window's push, and the PREVIOUS round is
//                collected at the next round with take_swaps(wait=false); how often it was not ready yet is
//                counted.  This gives push_window / launch_round / take_swaps host times.
//   serialized - after each launch_round the thread polls round_ready() until it first returns true: that span is
//                the round's GPU latency, which the pipeline hides behind --cadence windows of decode.
// Then, with --profile, a third pass brackets every kernel of a round with cudaEvents (M6Device::set_profile) and
// prints the mean GPU time per stage.
//
// Usage: secc_m6_bench <seccf2> [--device N] [--windows N] [--cadence 5] [--ids 1500] [--T 6] [--seed 1]
//                        [--budget 96] [--req-every 384] [--warm N] [--gap-us N] [--prof-rounds N] [--drafts N]
//                        [--profile]
// --drafts N (models with the draft input only, default 3): every round reads N drafts (0 = no next window).
// Exits 77 when the file is missing or no CUDA device is usable, 1 on a usage/load failure, otherwise the number of
// failed gates (0 = both gates met).  Timings are host-side steady_clock; --profile's stage times are cudaEvents.
#include "strata/core/secc_m6.hpp"
#include "strata/core/secc_m6_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
using Clock = std::chrono::steady_clock;

namespace {

double now_us() { return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count(); }

// mean / p50 / p99 / max of a sample set, in the unit the caller measured in (always microseconds here).
struct Stats {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    size_t n() const { return v.size(); }
    std::string row(const char* name) const {
        if (v.empty()) return std::string(name) + ": no samples";
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        double sum = 0.0;
        for (double d : s) sum += d;
        auto pct = [&](double q) { size_t i = (size_t)std::llround(q * (double)(s.size() - 1));
                                   return s[std::min(i, s.size() - 1)]; };
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%-34s %10.1f %9.1f %9.1f %9.1f", name, sum / (double)s.size(), pct(0.50),
                      pct(0.99), s.back());
        return buf;
    }
    double mean() const { double s = 0.0; for (double d : v) s += d; return v.empty() ? 0.0 : s / (double)v.size(); }
    double p99() const { if (v.empty()) return 0.0; std::vector<double> s = v; std::sort(s.begin(), s.end());
                         return s[(size_t)std::llround(0.99 * (double)(s.size() - 1))]; }
};

// float -> IEEE half (round to nearest even).  The bench feeds M6Device the same fp16 bit pattern a decode window
// would, so push_window's standardization sees realistic values instead of a float it must not round.
uint16_t f32_to_f16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t biased = (int32_t)((x >> 23) & 0xffu);
    uint32_t mant = x & 0x007fffffu;
    if (biased == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));   // inf / NaN
    const int32_t e = biased - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);                                 // overflow -> inf
    if (e > 0) {                                                                    // normal half
        uint32_t h = mant >> 13;
        const uint32_t rest = mant & 0x1fffu, half = 0x1000u;
        if (rest > half || (rest == half && (h & 1u))) ++h;                         // ties to even
        return (uint16_t)(sign | ((uint32_t)e << 10) | h);                          // h == 1024 carries into e
    }
    if (e < -10) return (uint16_t)sign;                                             // underflow -> signed zero
    mant |= 0x00800000u;                                                            // subnormal half: restore the 1
    const int shift = 14 - e;
    uint32_t h = mant >> shift;
    const uint32_t mask = (shift >= 32) ? 0xffffffffu : ((1u << shift) - 1u);
    const uint32_t rest = mant & mask, half = (shift >= 32) ? 0u : (1u << (shift - 1));
    if (rest > half || (rest == half && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}

// ------------------------------------------------------------------ the synthetic stream
struct Synth {
    int NL = 0, NE = 0, P = 0, C = 0, n_ids = 0, T = 0, req_every = 384;
    std::mt19937 rng;
    std::vector<int32_t> ids;          // distinct pair ids of the current window
    std::vector<uint8_t> cnts;         // rows routing each of them (1..T)
    std::vector<uint16_t> ctx;         // fp16 hidden state of the current window
    std::vector<float> ar;             // the fp32 AR(1) walk behind it
    std::vector<int32_t> mark;         // per-pair stamp: dedupe inside one window without a hash set
    int32_t stamp = 0;
    bool new_request = true;

    void init(int nl, int ne, int c, int ids_per_window, int t, int every, unsigned seed) {
        NL = nl; NE = ne; P = nl * ne; C = c; n_ids = ids_per_window; T = t; req_every = every;
        rng.seed(seed);
        ids.reserve((size_t)n_ids); cnts.reserve((size_t)n_ids);
        ctx.assign((size_t)C, 0);
        ar.resize((size_t)C);
        mark.assign((size_t)P, 0);
        for (int i = 0; i < C; ++i) ar[i] = std::normal_distribution<float>(0.f, 1.f)(rng);
    }

    // One window: distinct pairs spread over the layers, counts 1..T, a drifting hidden state.  A new request
    // every req_every windows re-draws the walk (the jump between two prompts) and sets the flag M6Device needs
    // for its meta input.
    void next(int w) {
        new_request = (req_every > 0 && w % req_every == 0);
        ids.clear(); cnts.clear();
        if (++stamp == 0) { std::fill(mark.begin(), mark.end(), 0); stamp = 1; }
        std::uniform_int_distribution<int> layer_d(0, NL - 1), expert_d(0, NE - 1);
        const int budget_tries = n_ids * 4 + 64;
        for (int tries = 0; tries < budget_tries && (int)ids.size() < n_ids; ++tries) {
            const int p = layer_d(rng) * NE + expert_d(rng);
            if (mark[p] == stamp) continue;                    // distinct pairs, like a real used-set
            mark[p] = stamp;
            ids.push_back(p);
            cnts.push_back((uint8_t)(T > 0 ? 1 + (int)(rng() % (unsigned)T) : 0));
        }
        const float drift = 0.95f, noise = std::sqrt(1.f - drift * drift);
        std::normal_distribution<float> g(0.f, 1.f);
        for (int c = 0; c < C; ++c) {
            if (new_request) ar[c] = g(rng);                   // a new prompt: an unrelated hidden state
            else ar[c] = drift * ar[c] + noise * g(rng);       // otherwise it slides slowly toward the new one
            ctx[c] = f32_to_f16(ar[c] * 3.0f - 1.0f);          // roughly the scale of a final hidden state
        }
    }
};

// exactly `n_res` resident experts per layer, drawn from the same seed every pass so both passes start alike
std::vector<uint8_t> make_residency(int NL, int NE, int n_res, unsigned seed) {
    std::vector<uint8_t> res((size_t)NL * NE, 0);
    std::mt19937 rng(seed ^ 0x5eedu);
    std::vector<int> pool((size_t)NE);
    for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < NE; ++e) pool[e] = e;
        for (int i = 0; i < n_res && i < NE; ++i) {            // partial Fisher-Yates
            std::swap(pool[i], pool[i + (int)(rng() % (unsigned)(NE - i))]);
            res[(size_t)l * NE + pool[i]] = 1;
        }
    }
    return res;
}

void apply_swaps(std::vector<uint8_t>& res, int NE, const std::vector<M6Swap>& sw) {
    for (const M6Swap& s : sw) {
        if (s.layer < 0 || s.layer * NE + std::max(s.e_in, s.e_out) >= (int)res.size()) continue;
        res[(size_t)s.layer * NE + s.e_out] = 0;
        res[(size_t)s.layer * NE + s.e_in] = 1;
    }
}

struct Args {
    std::string path;
    int device = 0, windows = 2000, cadence = 5, ids = 1500, T = 6, budget = 96, req_every = 384;
    unsigned seed = 1;
    bool profile = false;
    int warm = 100;               // do not record the first windows
    int prof_rounds = 100;        // rounds to average in --profile mode
    // A decode window costs the ENGINE milliseconds (its own kernels), of which push_window is the only part
    // measured here.  --gap-us stands in for that work: the loop waits so rounds arrive as far apart as they do
    // in a live run.  With gap 0 the bench submits a round every cadence*push_window (~85 us) while a round takes
    // ~1 ms of GPU time, so the pinned packet ring fills and launch_round's host time is mostly waiting for the
    // GPU - a saturated-loop number, not an engine number.  Both are reported; read the gated one with a gap.
    int gap_us = 2000;            // ~a verify step's wall time: the default, so the gates read an engine-like loop
    // a model with the draft option: drafts per round (states drawn per round, has_next on); 0 = "no next
    // window" every round, which skips the folded PCA block.  Ignored by a model without the option.
    int drafts = 3;
};

// One round's draft inputs for the bench - nd states of the model's state width, a fixed token, has_next on
// (drawn once; the GPU work does not depend on the values).
struct BenchDrafts {
    std::vector<float> states;
    strata::core::M6DraftIn in;
    void init(const M6Model& m, int nd, unsigned seed) {
        in = strata::core::M6DraftIn{};
        if (!m.cfg.draft || nd <= 0) return;
        const int S = m.cfg.draft_state_dim;
        states.resize((size_t)nd * S);
        unsigned x = seed * 2654435761u + 12345u;
        for (float& v : states) { x = x * 1664525u + 1013904223u; v = (float)((x >> 8) & 0xffff) / 6553.6f - 5.0f; }
        in.has_next = true;
        in.tok0 = 1000 % std::max(1, m.cfg.draft_vocab);
        in.nd = nd;
        in.states = states.data();
    }
    const strata::core::M6DraftIn* get(const M6Model& m) const { return m.cfg.draft ? &in : nullptr; }
};

struct Result {
    Stats push, launch, take, lat, seen_at_next;
    std::vector<double> swaps;
    long long rounds = 0, not_ready = 0, samples = 0;
    double wall_us = 0.0;
};

// One pass over the stream.  `serialize` switches between the engine's pipelined shape (collect the previous round
// with wait=false at the next round) and a serialized latency probe (poll round_ready() until it flips).
Result run_pass(const M6Model& m, M6Device& dev, const Args& a, bool serialize) {
    const int NL = m.cfg.n_layers, NE = m.cfg.n_expert, C = m.cfg.ctx_dim;
    Result r;
    dev.reset();
    Synth s;
    s.init(NL, NE, C, a.ids, a.T, a.req_every, a.seed);
    std::vector<uint8_t> res = make_residency(NL, NE, std::min(256, NE), a.seed);
    std::vector<M6Swap> sw;
    BenchDrafts bd;
    bd.init(m, a.drafts, a.seed);
    bool pending = false;                 // a round was launched and not collected yet
    double launch_us = 0.0;               // when that round started (for "ready by the next round")
    const double t_start = now_us();

    for (int w = 0; w < a.windows; ++w) {
        s.next(w);
        const bool rec = w >= a.warm;
        const double t0 = now_us();
        dev.push_window(s.ids.data(), (int)s.ids.size(), s.cnts.data(), s.T, s.new_request, s.ctx.data());
        const double t1 = now_us();
        if (rec) r.push.add(t1 - t0);

        // stand-in for the engine's own work in this window (its decode kernels), so rounds are spaced like they
        // are in a live run instead of back to back
        auto pace = [&](void) {
            if (a.gap_us <= 0) return;
            const double spent = now_us() - t0;
            if (spent < (double)a.gap_us)
                std::this_thread::sleep_for(std::chrono::microseconds((long long)((double)a.gap_us - spent)));
        };
        if ((w + 1) % a.cadence != 0) { pace(); continue; }

        if (!serialize) {
            // collect the PREVIOUS round first, exactly as the engine does: never wait for it.
            if (pending) {
                const bool got = dev.take_swaps(sw, false);
                const double t2 = now_us();
                if (got) {
                    r.take.add(t2 - t1);
                    r.swaps.push_back((double)sw.size());
                    if (rec) r.seen_at_next.add(t2 - launch_us);   // upper bound on the round's GPU time
                    apply_swaps(res, NE, sw);
                } else if (rec) {
                    ++r.not_ready;
                }
            }
            pending = true;
        }

        const double l0 = now_us();
        dev.launch_round(res.data(), m.cfg.ctrl_w, m.cfg.ctrl_theta, m.cfg.ctrl_c, a.budget, bd.get(m));
        const double l1 = now_us();
        launch_us = l0;
        if (rec) { r.launch.add(l1 - l0); ++r.rounds; }

        if (serialize) {                   // the round's GPU latency: poll until round_ready() first says true
            int spins = 0;
            const double p0 = now_us();
            while (!dev.round_ready()) {
                if (++spins % 4096 == 0 && now_us() - p0 > 5.0e6) break;    // never hang the bench on a stuck GPU
            }
            const double l2 = now_us();
            if (rec) r.lat.add(l2 - l0);
            if (dev.take_swaps(sw, true)) { apply_swaps(res, NE, sw); if (rec) r.swaps.push_back((double)sw.size()); }
        }
        pace();
    }
    // the pipelined pass leaves one round in flight; collect it so its swaps are counted too
    if (!serialize && pending && dev.take_swaps(sw, true)) {
        r.swaps.push_back((double)sw.size());
        apply_swaps(res, NE, sw);
    }
    r.wall_us = now_us() - t_start;
    return r;
}

void run_profile(const M6Model& m, M6Device& dev, const Args& a) {
    const int NL = m.cfg.n_layers, NE = m.cfg.n_expert, C = m.cfg.ctx_dim;
    dev.set_profile(true);
    dev.profile_reset();
    dev.reset();
    Synth s;
    s.init(NL, NE, C, a.ids, a.T, a.req_every, a.seed);
    std::vector<uint8_t> res = make_residency(NL, NE, std::min(256, NE), a.seed);
    std::vector<M6Swap> sw;
    BenchDrafts bd;
    bd.init(m, a.drafts, a.seed);
    const int warm_wins = 50 * a.cadence;
    int rounds = 0, folded = 0, fold_fail = 0;
    for (int w = 0; rounds < a.prof_rounds && w < a.cadence * (a.prof_rounds + 60); ++w) {
        s.next(w);
        dev.push_window(s.ids.data(), (int)s.ids.size(), s.cnts.data(), s.T, s.new_request, s.ctx.data());
        if ((w + 1) % a.cadence != 0) continue;
        dev.launch_round(res.data(), m.cfg.ctrl_w, m.cfg.ctrl_theta, m.cfg.ctrl_c, a.budget, bd.get(m));
        if (dev.profile_add_round()) ++folded; else ++fold_fail;   // serializes on purpose: this pass measures the GPU
        if (dev.take_swaps(sw, true)) apply_swaps(res, NE, sw);
        if (w >= warm_wins) ++rounds;                  // let the residency settle before averaging
    }
    std::vector<std::string> names;
    std::vector<double> us;
    long long n = 0;
    if (!dev.profile_report(names, us, n)) {
        std::printf("profile: no rounds folded (%d ok, %d failed) | M6Device: \"%s\"\n", folded, fold_fail,
                    dev.last_error().c_str());
        return;
    }
    double total = 0.0;
    std::printf("\n== GPU time per stage of a round (%d rounds, cadence %d) ==\n", (int)n, a.cadence);
    std::printf("%-34s %10s\n", "stage", "mean us");
    for (size_t i = 0; i < names.size(); ++i) {
        std::printf("%-34s %10.1f\n", names[i].c_str(), us[i]);
        total += us[i];
    }
    std::printf("%-34s %10.1f\n", "TOTAL (sum of stages)", total);
    dev.set_profile(false);
}

bool parse_int(const char* s, int& out) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!end || *end) return false;
    out = (int)v;
    return true;
}

void print_usage() {
    std::printf("usage: secc_m6_bench <seccf2> [--device N] [--windows N] [--cadence 5] [--ids 1500] [--T 6]\n"
                "                      [--seed 1] [--budget 96] [--req-every 384] [--warm N] [--gap-us N]\n"
                "                      [--prof-rounds N] [--drafts N] [--profile]\n");
}

}   // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next_val = [&](int& out) -> bool {
            if (i + 1 >= argc) { std::printf("error: %s needs a value\n", k.c_str()); return false; }
            return parse_int(argv[++i], out);
        };
        if (k == "--device") { if (!next_val(a.device)) return 1; }
        else if (k == "--windows") { if (!next_val(a.windows) || a.windows < 2) return 1; }
        else if (k == "--cadence") { if (!next_val(a.cadence) || a.cadence < 1) return 1; }
        else if (k == "--ids") { if (!next_val(a.ids) || a.ids < 0) return 1; }
        else if (k == "--T") { if (!next_val(a.T) || a.T < 0) return 1; }
        else if (k == "--seed") { int v; if (!next_val(v)) return 1; a.seed = (unsigned)v; }
        else if (k == "--budget") { if (!next_val(a.budget) || a.budget < 0) return 1; }
        else if (k == "--req-every") { if (!next_val(a.req_every)) return 1; }
        else if (k == "--warm") { if (!next_val(a.warm) || a.warm < 0) return 1; }
        else if (k == "--gap-us") { if (!next_val(a.gap_us) || a.gap_us < 0) return 1; }
        else if (k == "--prof-rounds") { if (!next_val(a.prof_rounds) || a.prof_rounds < 1) return 1; }
        else if (k == "--drafts") { if (!next_val(a.drafts) || a.drafts < 0) return 1; }
        else if (k == "--profile") a.profile = true;
        else if (k == "-h" || k == "--help") { print_usage(); return 0; }
        else if (!k.empty() && k[0] == '-') { std::printf("error: unknown option %s\n", k.c_str()); print_usage(); return 1; }
        else if (a.path.empty()) a.path = k;
        else { std::printf("error: unexpected argument %s\n", k.c_str()); return 1; }
    }
    if (a.path.empty()) { print_usage(); return 1; }
    { std::ifstream in(a.path);
      if (!in.good()) { std::printf("SKIP secc_m6_bench: cannot open %s\n", a.path.c_str()); return 77; } }
    if (m6_cuda_device_count() <= 0) {
        std::printf("SKIP secc_m6_bench: no usable CUDA device\n");
        return 77;
    }

    M6Model model;
    std::string err;
    const M6Status st = load_seccf2(a.path, {kM6FeatureContractImplemented}, model, err);
    if (st != M6Status::kOk) { std::printf("FAIL: load_seccf2 %s: %s\n", m6_status_name(st), err.c_str()); return 1; }

    const int NL = model.cfg.n_layers, NE = model.cfg.n_expert, P = NL * NE;
    if (a.ids > P) a.ids = P;
    std::printf("secc_m6_bench: %s\n", a.path.c_str());
    std::printf("  model   L=%d E=%d P=%d ctx_dim=%d dim_e=%d n_topic=%d n_ranges=%d input_width=%d mlp_stages=%zu\n",
                NL, NE, P, model.cfg.ctx_dim, model.cfg.dim_e, model.cfg.n_topic, model.cfg.n_ranges,
                model.cfg.input_width, model.mlp.size());
    std::printf("  ctrl    w=%.4f theta=%.4f c_ms=%.4f | bench budget=%d\n", model.cfg.ctrl_w, model.cfg.ctrl_theta,
                model.cfg.ctrl_c, a.budget);
    std::printf("  stream  windows=%d cadence=%d ids/window~%d T=%d new_request every %d windows seed=%u warm=%d\n",
                a.windows, a.cadence, a.ids, a.T, a.req_every, a.seed, a.warm);
    std::printf("  loop    --gap-us %d stands in for the engine's own work per window (0 = submit as fast as "
                "possible,\n          which fills the packet ring and makes launch_round wait for the GPU)\n",
                a.gap_us);

    // Own the caller's device before creating anything: M6Device then never has to switch it per call, which is
    // what the engine's own decode thread looks like when it works on this same GPU.
    if (cudaSetDevice(a.device) != cudaSuccess) {
        std::printf("FAIL: cudaSetDevice(%d)\n", a.device);
        return 1;
    }
    std::string name = "(unknown)";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, a.device) == cudaSuccess) name = prop.name;
    std::unique_ptr<M6Device> dev = M6Device::create(model, a.device, err);
    if (!dev) {
        if (err.rfind("no-device", 0) == 0) { std::printf("SKIP secc_m6_bench: %s\n", err.c_str()); return 77; }
        std::printf("FAIL: M6Device::create: %s\n", err.c_str());
        return 1;
    }
    std::printf("  device  %d = \"%s\"\n\n", a.device, name.c_str());

    const Result pipe = run_pass(model, *dev, a, false);
    std::printf("== pipelined pass (engine shape: collect the previous round with wait=false) ==\n");
    std::printf("%-34s %10s %9s %9s %9s\n", "metric", "mean us", "p50", "p99", "max");
    std::printf("%s\n", pipe.push.row("push_window").c_str());
    std::printf("%s\n", pipe.launch.row("launch_round (host, returns)").c_str());
    std::printf("%s\n", pipe.take.row("take_swaps(wait=false)").c_str());
    std::printf("%s\n", pipe.seen_at_next.row("round done by next round (<)").c_str());
    std::printf("  rounds %lld, of which not ready at the next round: %lld (%.2f%%)\n", pipe.rounds, pipe.not_ready,
                pipe.rounds ? 100.0 * (double)pipe.not_ready / (double)pipe.rounds : 0.0);
    {
        Stats sw;
        for (double d : pipe.swaps) sw.add(d);
        std::printf("%s\n", sw.row("swaps per round").c_str());
    }
    std::printf("  wall %.2f s over %d windows (%.1f us/window, includes the --gap-us pacing)\n",
                pipe.wall_us / 1e6, a.windows, pipe.wall_us / (double)a.windows);

    const Result ser = run_pass(model, *dev, a, true);
    std::printf("\n== serialized pass (round latency: launch_round -> round_ready() first true) ==\n");
    std::printf("%-34s %10s %9s %9s %9s\n", "metric", "mean us", "p50", "p99", "max");
    std::printf("%s\n", ser.lat.row("round latency").c_str());

    const double amort = pipe.push.mean() + (pipe.launch.mean() + pipe.take.mean()) / (double)a.cadence;
    int fails = 0;
    std::printf("\n== gates ==\n");
    std::printf("amortized host cost per window = mean(push_window) + (mean(launch_round) + mean(take_swaps))"
                "/cadence\n");
    std::printf("                               = %.1f + (%.1f + %.1f)/%d = %.1f us   %s (budget 500 us)\n",
                pipe.push.mean(), pipe.launch.mean(), pipe.take.mean(), a.cadence, amort,
                amort <= 500.0 ? "PASS" : "FAIL");
    if (amort > 500.0) ++fails;
    const double lat_ms = ser.lat.p99() / 1000.0;
    std::printf("round latency p99              = %.2f ms   %s (gate 20 ms)\n", lat_ms,
                lat_ms <= 20.0 ? "PASS" : "FAIL");
    if (lat_ms > 20.0) ++fails;

    if (!dev->last_error().empty()) {
        std::printf("FAIL: M6Device recorded an error: %s\n", dev->last_error().c_str());
        ++fails;
    }
    // > 0 only when a round staged more than the presize (e.g. --cadence 100): legal, but never in engine rounds
    std::printf("packet buffer growths           = %lld\n", dev->packet_grows());
    if (a.profile) run_profile(model, *dev, a);
    return fails;
}
