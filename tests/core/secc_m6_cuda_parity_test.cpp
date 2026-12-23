// The CUDA forecaster (M6Device, src/core/secc_m6_cuda.cu) against the CPU reference (M6Forecaster and m6_choose_swaps) on
// the golden windows of tests/fixtures/secc_m6/.  A pass runs the whole stream with a round after every window, or after
// every 5th, which exercises the device-side replay of several staged windows in order.  At every round it compares
//   1. max |logit_cuda - logit_cpu| over all pairs and ranges (gate 1e-4; the CPU reference itself is within ~2e-5 of the
//      Python one, so a larger gap here is a bug, not round-off), and
//   2. the swaps: M6Device's list against m6_choose_swaps on the CPU forecast with the same residency and the controller
//      parameters of the SECCF2 header (agreement >= 99%; the number of exactly equal rounds is printed).
// The passes cover both pairings (layer, card), rounds with and without the R2 weights, and a small and a large budget.
// Usage: secc_m6_cuda_parity_test <model.seccf2.bin> <golden.bin> [device].  The device index also comes from
// SECC_M6_DEVICE (default 0).  Exits 77 (skipped, SKIP_RETURN_CODE in CMakeLists.txt) when no CUDA device is usable;
// otherwise the exit code is the number of failed checks.
#include "strata/core/secc_m6.hpp"
#include "strata/core/secc_m6_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace strata::core;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { ++g_fail; std::printf("FAIL: %s\n", what.c_str()); } else std::printf("ok: %s\n", what.c_str());
}

namespace {
struct Rdr {
    const uint8_t* p; size_t n, off = 0;
    uint8_t u8() { return p[off++]; }
    int32_t i32() { int32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint32_t u32() { uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    const uint8_t* take(size_t k) { const uint8_t* q = p + off; off += k; return q; }
};

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {(std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()};
}

using SwapT = std::tuple<int, int, int, int>;   // (layer, e_in, e_out, the victim's layer: the same unless card pairing)

// Agreement of two decision sets, as secc_m6_parity_test reports it: twice the intersection over the summed sizes.
double agree_of(const std::set<SwapT>& a, const std::set<SwapT>& b, long long& uni, long long& inter2) {
    uni = (long long)a.size() + (long long)b.size();
    inter2 = 0;
    for (auto& s : a) if (b.count(s)) ++inter2;
    inter2 *= 2;
    return uni ? (double)inter2 / (double)uni : 1.0;
}

std::set<SwapT> set_of(const std::vector<M6Swap>& v) {
    std::set<SwapT> s;
    for (auto& x : v) s.insert({x.layer, x.e_in, x.e_out, x.out_layer()});
    return s;
}

struct PassStats {
    double max_dlogit_cpu = 0.0, max_dlogit_gold = 0.0;
    long long uni = 0, inter2 = 0;
    int rounds = 0, exact = 0, nwin = 0, r2_moved = 0;   // r2_moved: rounds whose CPU decisions R2 changes
    long long cross = 0;                                 // card passes: CUDA swaps whose victim is on another layer
    // diagnostics for a failed gate: where the worst |dlogit| sits and when it first appeared
    int argmax_round = -1, argmax_win = -1, argmax_p = -1, argmax_r = -1, first_bad_round = -1;
    std::vector<double> per_round_max;
};
}   // namespace

int main(int argc, char** argv) {
    std::string model_path = argc > 1 ? argv[1] : "";
    std::string golden_path = argc > 2 ? argv[2] : "";
    int device = 0;
    if (const char* e = std::getenv("SECC_M6_DEVICE")) device = atoi(e);
    if (argc > 3) device = atoi(argv[3]);
    if (model_path.empty() || golden_path.empty()) {
        std::printf("usage: secc_m6_cuda_parity_test <model.seccf2.bin> <golden.bin> [device]\n");
        return 1;
    }
    int ndev = m6_cuda_device_count();
    if (ndev <= 0 || device >= ndev) {
        std::printf("SKIP secc_m6_cuda_parity: no usable CUDA device (%d visible, asked for %d)\n", ndev, device);
        return 77;
    }

    M6Model model; std::string err;
    M6Status st = load_seccf2(model_path, {kM6FeatureContractImplemented}, model, err);
    check(st == M6Status::kOk, std::string("load_seccf2 ") + m6_status_name(st) + " (" + err + ")");
    if (st != M6Status::kOk) return 1;

    std::vector<uint8_t> gb = slurp(golden_path);
    if (gb.size() < 32 || std::memcmp(gb.data(), "SECCGV\x00\x00", 8) != 0) { std::printf("FAIL: golden magic\n"); return 1; }
    Rdr g{gb.data(), gb.size()};
    g.off += 8;
    uint32_t gver = g.u32();
    int nwin = g.i32();
    int nl = g.i32(), ne = g.i32(), cd = g.i32();
    int nr = g.i32(); uint32_t seed = g.u32(); (void)seed;
    check(nl == model.cfg.n_layers && ne == model.cfg.n_expert && cd == model.cfg.ctx_dim && nr == model.cfg.n_ranges,
          "golden geometry matches the model");
    int ncards = g.i32();
    for (int i = 0; i < ncards; ++i) { g.i32(); g.i32(); }   // card ranges (the reference's split covers all layers)
    // version 2 (a draft model's golden): the draft state width, then per window the next decision's draft inputs
    const bool gdraft = gver >= 2;
    const int gS = gdraft ? g.i32() : 0;
    check(gdraft == model.cfg.draft && (!gdraft || gS == model.cfg.draft_state_dim),
          "golden draft inputs match the model's draft option (and state width)");
    if (gdraft != model.cfg.draft) return g_fail;
    const size_t data_start = g.off;
    const long long P = (long long)nl * ne;

    std::unique_ptr<M6Device> dev = M6Device::create(model, device, err);
    if (!dev) {
        if (err.rfind("no-device", 0) == 0) { std::printf("SKIP secc_m6_cuda_parity: %s\n", err.c_str()); return 77; }
        check(false, "M6Device::create: " + err);
        return g_fail;
    }

    M6Forecaster fc(model);

    // card: 0 = layer pairing, 1 = card pairing over m6_default_cards, 2 = card pairing with one card for all layers
    auto run_pass = [&](int cadence, int budget, float r2_in, float r2_out, int card) {
        PassStats s;
        const std::vector<M6Card> cards_used = card == 2 ? std::vector<M6Card>{{0, nl}} : m6_default_cards(nl);
        const M6Pairing pairing = card != 0 ? M6Pairing::kCard : M6Pairing::kLayer;
        dev->set_pairing(pairing, cards_used);
        fc.reset();
        dev->reset();
        Rdr r{gb.data(), gb.size()};
        r.off = data_start;
        std::vector<float> lg_cpu, lg_cuda, F;
        std::vector<M6Swap> sw_cuda;
        std::vector<float> dstates;
        for (int wi = 0; wi < nwin; ++wi) {
            int nu = r.i32();
            const int32_t* ids = (const int32_t*)r.take(4 * (size_t)nu);
            const uint8_t* cnts = r.take((size_t)nu);
            int T = r.i32(); bool new_request = r.u8() != 0;
            const uint16_t* ctx = (const uint16_t*)r.take(2 * (size_t)cd);
            M6DraftIn din;   // the decision after this window reads the next one's drafts (golden v2 only)
            if (gdraft) {
                din.has_next = r.u8() != 0;
                din.tok0 = r.i32();
                din.nd = r.i32();
                const uint16_t* st = (const uint16_t*)r.take(2 * (size_t)din.nd * (size_t)gS);
                dstates.resize((size_t)din.nd * (size_t)gS);
                for (size_t i = 0; i < dstates.size(); ++i) dstates[i] = m6_f16_to_f32(st[i]);
                din.states = dstates.data();
            }
            const float* lg_gold = (const float*)r.take(4 * (size_t)P * (size_t)nr);
            const uint8_t* res = r.take((size_t)P);
            int nsw = r.i32();
            const int32_t* sw_py = (const int32_t*)r.take(12 * (size_t)nsw);

            fc.update(ids, nu, cnts, T, new_request, ctx);
            if (gdraft) fc.set_drafts(din);
            dev->push_window(ids, nu, cnts, T, new_request, ctx);

            if ((wi + 1) % cadence == 0 || wi == nwin - 1) {   // round: replay staged windows and forecast
                dev->launch_round(res, model.cfg.ctrl_w, model.cfg.ctrl_theta, model.cfg.ctrl_c, budget,
                                  gdraft ? &din : nullptr, r2_in, r2_out);
                (void)dev->round_ready();                       // the async poll path (may be false here)
                if (!dev->take_swaps(sw_cuda, true)) { check(false, "take_swaps(wait=true) returned false"); return s; }
                dev->debug_logits(lg_cuda);

                fc.logits(lg_cpu);
                double rm = 0.0, prev_max = s.max_dlogit_cpu;
                int rp = -1, rr = -1;
                for (long long k = 0; k < P * nr; ++k) {
                    double d = (double)std::fabs(lg_cuda[k] - lg_cpu[k]);
                    if (d > rm) { rm = d; rp = (int)(k / nr); rr = (int)(k % nr); }
                    s.max_dlogit_cpu = std::max(s.max_dlogit_cpu, d);
                    s.max_dlogit_gold = std::max(s.max_dlogit_gold, (double)std::fabs(lg_cuda[k] - lg_gold[k]));
                }
                s.per_round_max.push_back(rm);
                if (s.first_bad_round < 0 && rm > 1e-5) s.first_bad_round = s.rounds;   // (rounds incremented below)
                if (rm > prev_max) { s.argmax_round = s.rounds; s.argmax_win = wi; s.argmax_p = rp; s.argmax_r = rr; }
                if (rm > 1e-4 && s.per_round_max.size() <= 6) {   // first bad rounds: raw topic state, both sides
                    std::vector<float> cb, qd;
                    const std::vector<float>& qc = fc.debug_topic_q();
                    std::printf("  tq win %d cpu:", wi); for (float v : qc) std::printf(" %.7f", v);
                    if (dev->debug_topic_state(cb, qd)) {
                        const std::vector<float>& xc = fc.debug_ctx();   // the standardized ctx this window saw
                        for (int k = 0; k < model.cfg.n_topic; ++k) {
                            double nc = 0, dt = 0, nx = 0;
                            for (int c = 0; c < cd; ++c) {
                                double v = cb[(size_t)k * cd + c];
                                nc += v * v; dt += v * xc[c]; nx += (double)xc[c] * xc[c];
                            }
                            std::printf(" | k%d cuda tq %.7f dot %.5f nc %.4f nx %.4f", k, qd[k], dt,
                                        std::sqrt(nc), std::sqrt(nx));
                        }
                    } else std::printf(" | cuda topic_state n/a");
                    std::printf("\n");
                }
                fc.forecast(F);
                std::vector<M6Swap> sw_ref = m6_choose_swaps(F, res, model.cfg, model.cfg.ctrl_w,
                                                             model.cfg.ctrl_theta, model.cfg.ctrl_c, budget, r2_in, r2_out,
                                                             pairing, &cards_used);
                for (const M6Swap& q : sw_cuda) if (q.out_layer() != q.layer) ++s.cross;
                std::set<SwapT> a = set_of(sw_cuda), b = set_of(sw_ref);
                if (r2_in != 0.f || r2_out != 0.f) {   // does R2 really move the decisions (else the pass proves nothing)?
                    std::vector<M6Swap> sw0 = m6_choose_swaps(F, res, model.cfg, model.cfg.ctrl_w,
                                                              model.cfg.ctrl_theta, model.cfg.ctrl_c, budget, 0.f, 0.f,
                                                              pairing, &cards_used);
                    if (set_of(sw0) != b) ++s.r2_moved;
                }
                long long uni = 0, inter2 = 0;
                agree_of(a, b, uni, inter2);
                s.uni += uni; s.inter2 += inter2;
                ++s.rounds;
                if (a == b) ++s.exact;
                (void)sw_py;   // the golden decisions are covered by secc_m6_parity; here CUDA faces the CPU
            }
        }
        s.nwin = nwin;
        return s;
    };

    // Budget 96 is the tier's own round cap; 1536 is a large --secc-m6-budget (the select kernel's cap per layer becomes
    // min(n_expert, budget) and the copy back grows with it).  The last four passes are card pairing: the host selection
    // from the copied-back values against m6_choose_swaps(kCard).
    struct PassCfg { int cadence, budget; float r2_in, r2_out; int card; };
    const PassCfg passes[] = {{1, 96, 0.f, 0.f, 0}, {5, 96, 0.f, 0.f, 0}, {5, 1536, 0.f, 0.f, 0},
                              {1, 96, 0.6667f, 1.0f, 0}, {5, 96, 0.6667f, 1.0f, 0}, {5, 1536, 0.6667f, 1.0f, 0},
                              {1, 96, 0.f, 0.f, 1}, {5, 1536, 0.f, 0.f, 2}, {5, 96, 0.6667f, 1.0f, 1}, {5, 1536, 0.6667f, 1.0f, 2}};
    std::printf("model: SECCF2 v%u, film %s\n", model.cfg.seccf2_version, model.cfg.film ? "on" : "off");
    if (model.cfg.draft)
        std::printf("draft input: state width %d, golden v%u carries the draft inputs of every decision\n",
                    model.cfg.draft_state_dim, gver);
    for (const auto& pb : passes) {
        const int cadence = pb.cadence, budget = pb.budget;
        const float r2_in = pb.r2_in, r2_out = pb.r2_out;
        const int card = pb.card;
        PassStats s = run_pass(cadence, budget, r2_in, r2_out, card);
        double agree = s.uni ? (double)s.inter2 / (double)s.uni : 1.0;
        std::printf("%scadence %d budget %d r2 %.4f,%.4f: %d rounds over %d windows | max|dlogit cuda-cpu| = %.3e (vs golden %.3e) | "
                    "decision agreement %.4f (%lld/%lld), exactly-matching rounds %d/%d\n",
                    card == 0 ? "" : card == 1 ? "[card pairing, 2 cards] " : "[card pairing, 1 card] ",
                    cadence, budget, (double) r2_in, (double) r2_out, s.rounds, s.nwin, s.max_dlogit_cpu, s.max_dlogit_gold, agree, s.inter2 / 2,
                    s.uni / 2, s.exact, s.rounds);
        if (s.max_dlogit_cpu >= 1e-4) {   // diagnostics: worst entry and where the drift first showed up
            int ne = model.cfg.n_expert;
            std::printf("  diag: argmax round %d window %d pair %d (l=%d e=%d) range %d | first round >1e-5: %d\n",
                        s.argmax_round, s.argmax_win, s.argmax_p, s.argmax_p / ne, s.argmax_p % ne, s.argmax_r,
                        s.first_bad_round);
            size_t n = s.per_round_max.size(), a0 = 0;
            while (a0 + 12 < n && s.per_round_max[a0 + 1] <= 1e-5) ++a0;   // first non-clean round onward
            std::printf("  diag per-round max:");
            for (size_t i = a0; i < std::min(n, a0 + 12); ++i) std::printf(" %.2e", s.per_round_max[i]);
            std::printf(" ... last %.3e\n", s.per_round_max.back());
        }
        if (r2_in != 0.f || r2_out != 0.f)
            std::printf("  r2: R2 changes the CPU decisions in %d/%d rounds\n", s.r2_moved, s.rounds);
        std::string tag = " (cadence " + std::to_string(cadence) + ", budget " + std::to_string(budget) +
                          (r2_in != 0.f || r2_out != 0.f ? ", r2 0.6667/1.0" : "") +
                          (card == 0 ? "" : card == 1 ? ", card pairing" : ", card pairing, one card") + ")";
        if (card != 0) {
            std::printf("  card pairing: %lld of the CUDA swaps replace a victim of another layer\n", s.cross);
            check(s.cross > 0, "card pairing chose swaps across layers (the pass exercises it)" + tag);
        }
        if (r2_in != 0.f || r2_out != 0.f)
            check(s.r2_moved > 0, "R2 moves the decisions in at least one round (the r2 pass exercises the R2 term)" + tag);
        check(s.max_dlogit_cpu < 1e-4, "cuda logits within 1e-4 of the CPU reference" + tag);
        check(agree >= 0.99, "cuda swap decisions agree with m6_choose_swaps >= 99%" + tag);
    }
    check(dev->last_error().empty(), "no CUDA/usage errors recorded by M6Device (" + dev->last_error() + ")");
    return g_fail;
}
