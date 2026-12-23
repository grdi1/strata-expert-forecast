// The forecaster's file loader and its CPU reference against golden vectors: a small SECCF2 file and, for a stream of
// windows, the inputs, the logits and the swaps that the Python training code computed from the same file.
//   1. logits: max |difference| within tolerance over every window, pair and range.
//   2. the controller: the swaps chosen from the C++ logits against the golden ones, given the same residency (>= 99 %
//      agreement; layer pairing, R2 unused).
//   3. the loader refuses a feature_contract this binary does not implement, a corrupted tensor (SHA-256), an unknown
//      container version, and (version-2 files) the joint option and unknown option bits.
//   4. card pairing with R2 weights (--secc-m6-pairing card, --secc-m6-r2), which has no golden: every swap must stay in
//      one group, take a resident victim and a non-resident candidate, use no expert twice, and the whole list must equal
//      an independent selection by full stable sorts.
// A model with the FiLM option runs the same checks through its FiLM path.  A model with the draft option reads a version-2
// golden: every window also carries the draft inputs of the decision after it (has_next, the row-0 token, the number of
// drafts, their fp16 MTP states), handed to M6Forecaster::set_drafts.
// Usage: secc_m6_parity_test <model.seccf2.bin> <golden.bin> (tests/fixtures/secc_m6/).  Host only.  The
// exit code is the number of failed checks (0 = all passed).
#include "strata/core/secc_m6.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

using SwapT = std::tuple<int, int, int>;   // (layer, e_in, e_out)

/// Writes `bytes` to a temporary file of this process (several of these tests may run at once), loads it, removes it.
M6Status load_bytes(const std::vector<uint8_t>& bytes, const char* name, M6Model& model, std::string& err) {
    static const long long tag = (long long) std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path p = std::filesystem::temp_directory_path() /
        ("secc_m6_parity_" + std::to_string(tag) + "_" + std::to_string((unsigned long long) (uintptr_t) &bytes) + "_" + name + ".bin");
    { std::ofstream out(p, std::ios::binary); out.write((const char*) bytes.data(), (std::streamsize) bytes.size()); }
    const M6Status st = load_seccf2(p.string(), {kM6FeatureContractImplemented}, model, err);
    std::error_code ec;
    std::filesystem::remove(p, ec);
    return st;
}
}   // namespace

int main(int argc, char** argv) {
    std::string model_path = argc > 1 ? argv[1] : "";
    std::string golden_path = argc > 2 ? argv[2] : "";
    if (model_path.empty() || golden_path.empty()) {
        std::printf("usage: secc_m6_parity_test <model.seccf2.bin> <golden.bin>\n");
        return 1;
    }

    M6Model model; std::string err;
    M6Status st = load_seccf2(model_path, {kM6FeatureContractImplemented}, model, err);
    check(st == M6Status::kOk, std::string("load_seccf2 ") + m6_status_name(st) + " (" + err + ")");
    if (st != M6Status::kOk) return 1;
    // The loader takes every size from the file, so the test checks that the configuration is consistent with itself.
    std::printf("model: %dx%d pairs, ctx %d, dim_e %d, input width %d, %d topic EMAs, contract %d, SECCF2 v%u, "
                "film %s\n",
                model.cfg.n_layers, model.cfg.n_expert, model.cfg.ctx_dim, model.cfg.dim_e, model.cfg.input_width,
                model.cfg.n_topic, model.cfg.feature_contract, model.cfg.seccf2_version, model.cfg.film ? "on" : "off");
    check(model.cfg.film == (model.cfg.seccf2_version == kM6Seccf2VersionOpts && (model.cfg.options & kM6OptFilm)),
          "film flag follows the version-2 option mask");
    if (model.cfg.film)
        check(model.film_c1.in == model.cfg.ctx_dim && model.film_c2.in == model.film_c1.out &&
              model.film_c2.out == 2 * model.mlp.front().out, "FiLM tensors: [F, ctx] and [2*H1, F]");
    check(model.cfg.draft == (model.cfg.seccf2_version == kM6Seccf2VersionOpts && (model.cfg.options & kM6OptDraft)),
          "draft flag follows the version-2 option mask");
    if (model.cfg.draft) {
        const int S = model.cfg.draft_state_dim, R = model.cfg.draft_tok_dim + 2;
        std::printf("draft input: state width %d, token embedding %d x %d, draft_A [%d, %d, %d]%s\n", S,
                    model.cfg.draft_vocab + 1, model.cfg.draft_tok_dim, model.cfg.n_ranges, S, model.cfg.dim_e,
                    model.cfg.film ? ", film_dA/film_d_rest" : "");
        check((int) model.draft_mu.size() == S && (int) model.draft_U_rest.size() == model.cfg.n_ranges * R *
              model.cfg.dim_e && (!model.cfg.film || (model.film_dA.in == S && model.film_d_rest.in == R &&
                                                       model.film_dA.out == model.film_c1.out)),
              "draft tensors: [S], [n_ranges, R, dim_e], film [F, S] / [F, R]");
    }
    check(model.cfg.n_layers > 0 && model.cfg.n_expert > 0 && model.cfg.ctx_dim > 0 && model.cfg.dim_e > 0 &&
          model.cfg.input_width == model.cfg.base_in + model.cfg.n_topic + (model.cfg.req_meta ? 2 : 0),
          "config: input width = base inputs + topic EMAs + request meta");

    M6Model probe; std::string perr;
    check(load_seccf2(model_path, {99}, probe, perr) == M6Status::kUnsupportedContract,
          "refuses an unimplemented feature_contract");
    {
        std::vector<uint8_t> bytes = slurp(model_path);
        bytes[bytes.size() - 100] ^= 0xff;   // corrupt one tensor byte -> SHA-256 must fail
        M6Model tmod; std::string terr;
        check(load_bytes(bytes, "tampered", tmod, terr) == M6Status::kChecksum, "detects a corrupted tensor via SHA-256");
    }
    // The header itself (not covered by the tensor SHA-256s): version at byte 8, the version-2 option mask right
    // after magic(8) + version(4) + contract(4) + feature digest(32) + 13 i32 + 5 f32 = byte 120.
    auto tampered = [&](size_t off, uint32_t value, const char* name) {
        std::vector<uint8_t> bytes = slurp(model_path);
        std::memcpy(bytes.data() + off, &value, 4);
        M6Model tmod; std::string terr;
        M6Status ts = load_bytes(bytes, name, tmod, terr);
        std::printf("  %s -> %s (%s)\n", name, m6_status_name(ts), terr.c_str());
        return ts;
    };
    check(tampered(8, 3u, "version3") == M6Status::kBadVersion, "refuses an unknown SECCF2 version");
    if (model.cfg.seccf2_version == kM6Seccf2VersionOpts) {
        check(tampered(120, model.cfg.options | kM6OptJoint, "joint") == M6Status::kUnsupportedShape,
              "refuses the joint option by name");
        check(tampered(120, model.cfg.options | 8u, "optbit8") == M6Status::kUnsupportedShape,
              "refuses unknown option bits");
        if (model.cfg.film)
            check(tampered(120, 0u, "nofilm") == M6Status::kOk, "a FiLM file read with the option cleared loads as "
                                                              "a plain model (the mask alone selects the path)");
        if (model.cfg.draft)
            check(tampered(120, model.cfg.options & ~kM6OptDraft, "nodraft") == M6Status::kOk,
                  "a draft file read with the draft bit cleared loads without its draft block");
        else
            check(tampered(120, model.cfg.options | kM6OptDraft, "draftbit") == M6Status::kUnsupportedShape,
                  "the draft bit on a file without draft tensors is refused");
    }

    std::vector<uint8_t> gb = slurp(golden_path);
    if (gb.size() < 32 || std::memcmp(gb.data(), "SECCGV\x00\x00", 8) != 0) { std::printf("FAIL: golden magic\n"); return 1; }
    Rdr g{gb.data(), gb.size()};
    g.off += 8;
    uint32_t gver = g.u32();
    int nwin = g.i32();
    int nl = g.i32(), ne = g.i32(), cd = g.i32();
    int nr = g.i32(); uint32_t seed = g.u32(); (void) seed;
    check(nl == model.cfg.n_layers && ne == model.cfg.n_expert && cd == model.cfg.ctx_dim && nr == model.cfg.n_ranges,
          "golden geometry matches the model");
    int ncards = g.i32();
    std::vector<std::pair<int, int>> cards;
    for (int i = 0; i < ncards; ++i) { int lo = g.i32(), hi = g.i32(); cards.push_back({lo, hi}); }
    // version 2 (a draft model's golden): the draft state width, then per window the next decision's draft inputs
    const bool gdraft = gver >= 2;
    const int gS = gdraft ? g.i32() : 0;
    check(gdraft == model.cfg.draft && (!gdraft || gS == model.cfg.draft_state_dim),
          "golden draft inputs match the model's draft option (and state width)");
    if (gdraft != model.cfg.draft) return g_fail;

    M6Forecaster fc(model);
    // a control: the same stream without the draft inputs (every decision "no next window"); its distance from the
    // golden says how much the draft path moves the logits, i.e. that the comparison really covers it
    std::unique_ptr<M6Forecaster> fc0(gdraft ? new M6Forecaster(model) : nullptr);
    std::vector<float> logits0;
    double max_dlogit_nodraft = 0.0;
    const long long P = (long long) nl * ne;
    double max_dlogit = 0.0;
    long long decision_total = 0, decision_agree = 0;
    int mismatched_decision_windows = 0;
    long long d_hn = 0, d_nd = 0;
    std::vector<float> dstates;

    // card pairing and the R2 weights (check 4)
    const float r2_in = 2.f / 3.f, r2_out = 1.f;
    const int kBudget = 96;
    long long r2_moved_windows = 0, card_swaps = 0, card_cross = 0, card_bad = 0, card_naive_diff = 0;
    const std::vector<M6Card> card_cards = m6_default_cards(nl);

    std::vector<float> logits, F;
    for (int wi = 0; wi < nwin; ++wi) {
        int nu = g.i32();
        const int32_t* ids = (const int32_t*) g.take(4 * (size_t) nu);
        const uint8_t* cnts = g.take((size_t) nu);
        int T = g.i32(); bool new_request = g.u8() != 0;
        const uint16_t* ctx = (const uint16_t*) g.take(2 * (size_t) cd);

        fc.update(ids, nu, cnts, T, new_request, ctx);
        if (gdraft) {   // the decision after this window reads the next window's drafts
            M6DraftIn din;
            din.has_next = g.u8() != 0;
            din.tok0 = g.i32();
            din.nd = g.i32();
            const uint16_t* st = (const uint16_t*) g.take(2 * (size_t) din.nd * (size_t) gS);
            dstates.resize((size_t) din.nd * (size_t) gS);
            for (size_t i = 0; i < dstates.size(); ++i) dstates[i] = m6_f16_to_f32(st[i]);
            din.states = dstates.data();
            d_hn += din.has_next ? 1 : 0;
            d_nd += din.nd;
            fc.set_drafts(din);
        }
        fc.logits(logits);
        // golden logits [P*nr] f32
        const uint8_t* lg_bytes = g.take(4 * (size_t) P * (size_t) nr);
        const float* lg_py = (const float*) lg_bytes;
        for (long long k = 0; k < P * nr; ++k) max_dlogit = std::max(max_dlogit, (double) std::fabs(lg_py[k] - logits[k]));
        if (fc0) {
            fc0->update(ids, nu, cnts, T, new_request, ctx);
            fc0->logits(logits0);
            for (long long k = 0; k < P * nr; ++k)
                max_dlogit_nodraft = std::max(max_dlogit_nodraft, (double) std::fabs(lg_py[k] - logits0[k]));
        }

        // residency [P] bytes, and the swaps the Python controller chose
        const uint8_t* res = g.take((size_t) P);
        int nsw = g.i32();
        const int32_t* sw_py = (const int32_t*) g.take(12 * (size_t) nsw);

        fc.forecast(F);
        std::vector<M6Swap> mine = m6_choose_swaps(F, res, model.cfg, model.cfg.ctrl_w, model.cfg.ctrl_theta,
                                                   model.cfg.ctrl_c, 96);
        std::set<SwapT> set_py, set_me;
        for (int i = 0; i < nsw; ++i) set_py.insert({sw_py[i * 3], sw_py[i * 3 + 1], sw_py[i * 3 + 2]});
        for (auto& s : mine) set_me.insert({s.layer, s.e_in, s.e_out});
        long long uni = (long long) set_py.size() + (long long) set_me.size();
        long long inter = 0;
        for (auto& s : set_py) if (set_me.count(s)) ++inter;
        decision_total += uni; decision_agree += 2 * inter;   // Jaccard numerator over the union
        if (set_py != set_me) ++mismatched_decision_windows;
        {
            // two configurations: m6_default_cards, and a mixed one: two interleaved groups of layers on the first card (as
            // when its layers have two blob sizes) and the second card whole
            std::vector<M6Card> mixed;
            {
                M6Card a{0, std::min(21, nl), {}}, b{0, std::min(21, nl), {}};
                for (int l = 0; l < std::min(21, nl); ++l) (l % 3 == 0 ? a : b).layers.push_back(l);
                mixed = {a, b, {std::min(21, nl), nl, {}}};
            }
            for (int cfg_i = 0; cfg_i < 2; ++cfg_i) {
                const std::vector<M6Card>& cards = cfg_i == 0 ? card_cards : mixed;
                std::vector<M6Swap> mine_c = m6_choose_swaps(F, res, model.cfg, model.cfg.ctrl_w, model.cfg.ctrl_theta,
                                                             model.cfg.ctrl_c, kBudget, r2_in, r2_out, M6Pairing::kCard, &cards);
                const float theta = model.cfg.ctrl_theta;
                auto layers_of = [&](const M6Card& cd) {
                    std::vector<int> v = cd.layers;
                    if (v.empty()) for (int l = cd.lo; l < cd.hi; ++l) v.push_back(l);
                    return v;
                };
                auto group_of = [&](int l) {
                    for (size_t k = 0; k < cards.size(); ++k) {
                        const std::vector<int> v = layers_of(cards[k]);
                        if (std::find(v.begin(), v.end(), l) != v.end()) return (int) k;
                    }
                    return -1;
                };
                std::set<std::pair<int, int>> ins, outs;
                float prev = 1e30f;
                for (const M6Swap& sw : mine_c) {
                    const int lo = sw.out_layer();
                    bool bad = lo < 0 || lo >= nl || sw.layer < 0 || sw.layer >= nl || group_of(sw.layer) < 0 ||
                               group_of(sw.layer) != group_of(lo) || sw.e_in < 0 || sw.e_in >= ne || sw.e_out < 0 || sw.e_out >= ne;
                    if (!bad) {
                        bad = res[(size_t) sw.layer * ne + sw.e_in] != 0 || res[(size_t) lo * ne + sw.e_out] == 0 ||
                              !ins.insert({sw.layer, sw.e_in}).second || !outs.insert({lo, sw.e_out}).second ||
                              !(sw.margin > theta) || sw.margin > prev;
                    }
                    prev = sw.margin;
                    if (bad) ++card_bad;
                    if (cfg_i == 0 && lo != sw.layer) ++card_cross;
                }
                if ((int) mine_c.size() > kBudget) ++card_bad;
                if (cfg_i == 0) card_swaps += (long long) mine_c.size();
                // an independent selection over the same V: full stable sorts of each whole group, no partial sort
                std::vector<float> V((size_t) P);
                for (long long q = 0; q < P; ++q) {
                    const float r2 = res[q] ? r2_out : r2_in;
                    V[(size_t) q] = model.cfg.ctrl_c * ((F[(size_t) q * nr + 2] + model.cfg.ctrl_w * F[(size_t) q * nr + 3]) +
                                                        r2 * F[(size_t) q * nr + 1]);
                }
                std::vector<M6Swap> fast = m6_select_card(V.data(), res, nl, ne, cards, theta, kBudget), naive;
                for (const M6Card& cd : cards) {
                    const std::vector<int> gl = layers_of(cd);
                    std::vector<std::pair<float, int>> cand, vict;
                    for (int i = 0; i < (int) gl.size() * ne; ++i) {
                        const size_t q = (size_t) gl[(size_t) (i / ne)] * ne + (size_t) (i % ne);
                        (res[q] ? vict : cand).emplace_back(V[q], i);
                    }
                    std::stable_sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    std::stable_sort(vict.begin(), vict.end(), [](auto& a, auto& b) { return a.first < b.first; });
                    for (size_t i = 0; i < std::min(cand.size(), vict.size()); ++i) {
                        const float m = cand[i].first - vict[i].first;
                        if (m <= theta) break;
                        M6Swap sw{m, gl[(size_t) (cand[i].second / ne)], cand[i].second % ne, vict[i].second % ne};
                        sw.layer_out = gl[(size_t) (vict[i].second / ne)];
                        naive.push_back(sw);
                    }
                }
                std::stable_sort(naive.begin(), naive.end(), [](const M6Swap& a, const M6Swap& b) { return a.margin > b.margin; });
                if ((int) naive.size() > kBudget) naive.resize((size_t) kBudget);
                const auto same = [](const std::vector<M6Swap>& a, const std::vector<M6Swap>& b) {
                    if (a.size() != b.size()) return false;
                    for (size_t i = 0; i < a.size(); ++i)
                        if (a[i].layer != b[i].layer || a[i].e_in != b[i].e_in || a[i].e_out != b[i].e_out ||
                            a[i].out_layer() != b[i].out_layer() || a[i].margin != b[i].margin) return false;
                    return true;
                };
                if (!same(fast, naive) || !same(mine_c, naive)) ++card_naive_diff;
            }
        }
        {
            const std::vector<M6Swap> m2 = m6_choose_swaps(F, res, model.cfg, model.cfg.ctrl_w, model.cfg.ctrl_theta,
                                                           model.cfg.ctrl_c, kBudget, r2_in, r2_out);
            std::set<SwapT> s2;
            for (auto& s : m2) s2.insert({s.layer, s.e_in, s.e_out});
            if (s2 != set_me) ++r2_moved_windows;
        }
    }

    std::printf("card pairing: %lld swaps over %d windows, %lld of them across layers; invariant violations %lld; "
                "lists that differ from the full-sort reference %lld\n", card_swaps, nwin, card_cross, card_bad, card_naive_diff);
    check(card_swaps > 0 && card_cross > 0, "card pairing chose swaps, and some across layers (the test exercises it)");
    check(card_bad == 0, "card pairing: every swap stays on one card, victims resident, candidates not, no expert twice");
    check(card_naive_diff == 0, "card pairing: m6_choose_swaps and m6_select_card equal the full stable-sort reference");
    if (gdraft) {
        std::printf("draft inputs: %lld/%d decisions with a next window, %lld drafts in all\n", d_hn, nwin, d_nd);
        std::printf("draft path: without the draft inputs max|dlogit| would be %.3e\n", max_dlogit_nodraft);
        check(max_dlogit_nodraft > 10.0 * std::max(max_dlogit, 1e-6),
              "the draft inputs move the logits (> 10x the parity gap): the comparison covers the draft path");
    }
    std::printf("R2 weights %.4f, %.4f: the layer-pairing decisions differ from those without R2 in %lld/%d windows\n",
                r2_in, r2_out, r2_moved_windows, nwin);
    std::printf("max|dlogit| = %.3e over %d windows\n", max_dlogit, nwin);
    double agree = decision_total ? (double) decision_agree / (double) decision_total : 1.0;
    std::printf("decision agreement = %.4f (%lld/%lld pairs), mismatched windows = %d/%d\n", agree, decision_agree / 2,
                decision_total / 2, mismatched_decision_windows, nwin);

    // 1e-4: fp32 round-off of the longest dot products does not grow with the number of windows (1.9e-5 over 3000 windows of
    // a full-size model, which is also what fp32 against fp64 gives in Python)
    check(max_dlogit < 1e-4, "golden-vector logits within tolerance (1e-4)");
    check(agree >= 0.99, "controller-decision agreement >= 99%");
    return g_fail;
}
