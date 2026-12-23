#pragma once
// The expert forecaster: SECCF2 model loader, CPU reference forecaster and swap controller.  No engine, no CUDA.
//
// Names used in this code, its flags and its files:
//   SECC  the speculative expert cache controller: the adaptive tier choosing its swaps from a forecast of which
//         experts the next verify windows will route, instead of from the decayed usage of the past ones.
//   M6    the learned forecaster behind it (the sixth design tried, hence the number).
//   window     one verify pass of speculative decoding: T rows (the last token and T - 1 drafts).
//   pair       one (layer, expert), id = layer * n_expert + expert; P = n_layers * n_expert.
//   R1..R4     the four forecast ranges after window t: t+1; t+2..t+4; t+5..t+16; t+17..t+64.  F[p, r] is the expected
//              number of windows of range r that route pair p: sigmoid(logit) * range length (1, 3, 12, 48).
//   round      one decision of the adaptive tier: the forecast is turned into at most `budget` swaps.
//
// The network, per pair: nine history features (five usage averages of learned half-lives, age, never used, share of the
// last window's rows, static rank), the scores s[r] = <U_r ctx, E_p> of the target model's last hidden state `ctx` against
// a learned expert embedding, the distance of ctx from its own running averages ("topic" inputs) and two request inputs,
// through a small MLP; logits = MLP + s + a bias per pair.  Two options add inputs: FiLM (ctx scales and shifts the first
// hidden layer) and draft (the drafts of the upcoming window).  docs/EXPERT_FORECAST.md describes how it is used.
//
// The arithmetic mirrors the Python trainer (in the showcase repository) step by step; "the trainer" below means that
// code.  tests/fixtures/secc_m6 holds golden vectors exported from it.
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// Feature-semantics version implemented by this binary.  load_seccf2 refuses a file whose contract is not in
// `accepted`; keep this list to the versions whose input *meaning* the code below actually implements.
constexpr int kM6FeatureContractImplemented = 1;

// SECCF2 container versions this loader reads (layout: docs/EXPERT_FORECAST.md).  Version 1 has no architecture option;
// version 2 adds a u32 option mask after the controller scalars.  A loader that knows only version 1 refuses a version-2
// file on the version alone, so it never runs a net with options as a plain one.
constexpr uint32_t kM6Seccf2Version = 1;
constexpr uint32_t kM6Seccf2VersionOpts = 2;
// The option bits of a version-2 file.
constexpr uint32_t kM6OptFilm = 1u;    // FiLM: (1 + gamma) * (W1 x + b1) + beta before the first ReLU
constexpr uint32_t kM6OptJoint = 2u;   // a trainer option this engine does not implement: refused by name
constexpr uint32_t kM6OptDraft = 4u;   // the net also reads the UPCOMING verify window's drafts (M6DraftIn)
constexpr int kM6DraftMaxRows = 16;    // drafts read per decision (the engine drafts at most 8; more are ignored)

enum class M6Status { kOk, kBadMagic, kBadVersion, kUnsupportedContract, kUnsupportedShape, kChecksum, kTruncated };

const char* m6_status_name(M6Status s);

struct M6Config {
    int n_layers = 0, n_expert = 0, ctx_dim = 0, dim_e = 0;
    int d_feat = 0, n_ranges = 0, input_width = 0, n_topic = 0, base_in = 0;
    bool hist_ctx = false, score_in = false, req_meta = false, learn_decay = false;
    float hl_min = 0.f, hl_max = 0.f;
    float ctrl_w = 0.f, ctrl_theta = 0.f, ctrl_c = 0.f;   // swap-controller parameters from the file
    int feature_contract = 0;
    uint32_t seccf2_version = 0;   // the container version read (1 or 2)
    uint32_t options = 0;          // version-2 option mask (0 for version 1)
    bool film = false;             // FiLM: M6Model::film_c1 / film_c2 are loaded
    bool draft = false;            // draft input: M6Model::draft_* / tok_emb (and film_dA / film_d_rest with film) loaded
    int draft_state_dim = 0;       // ... the width of one MTP chain state (the engine's MTP hidden, = ctx_dim)
    int draft_tok_dim = 0;         // ... the row-0 token embedding width
    int draft_vocab = 0;           // ... tokens with an embedding row; row draft_vocab is the pad ("no next window")
    long long n_pairs() const { return (long long) n_layers * n_expert; }
};

// Draft input: what the engine knows about window t+1 at the decision after window t is committed, before verifying it.
//   has_next  window t+1 exists in the same request (M6RequestTracker's rule); when false nothing else is read
//   tok0      its row-0 token (sampled at the end of verify t); outside [0, draft_vocab) reads the pad row
//   nd        the number of MTP drafts it verifies (0..kM6DraftMaxRows; more are ignored)
//   states    [nd, draft_state_dim] f32: for draft j the MTP chain step's final mixer output that produced it
//             (secc_hidden.hpp's row j >= 1), as the drafter left it; rounded to fp16 (RNE) before use, as the
//             .hidden dump the net was trained on stored them.  Only read during the call that takes it.
// The net's draft vector: m = mean_j LN(s_j) (population std clamped at 1e-6), x = m - mu (zeros when nd = 0),
// dv = [x through the folded PCA ; tok_emb[tok] ; nd / 3 ; has_next].
struct M6DraftIn {
    bool has_next = false;
    int32_t tok0 = -1;
    int nd = 0;
    const float* states = nullptr;
};

// One dense f32 matrix (row-major).  The MLP is a list of these + biases.
struct M6Dense {
    int out = 0, in = 0;
    std::vector<float> w;   // [out * in]
    std::vector<float> bias;
};

struct M6Model {
    M6Config cfg;
    std::vector<float> E;          // [P, dim_e]
    std::vector<float> b;          // [P, n_ranges]
    std::vector<float> U;          // [n_ranges, ctx_dim, dim_e]
    std::vector<float> theta;      // [n_layers, 5]  (log half-lives)
    std::vector<float> rank_log;   // [P]
    std::vector<float> topic_hls;  // [n_topic]
    std::vector<M6Dense> mlp;      // Linear/ReLU alternating; last has no ReLU
    std::vector<float> range_len;  // [n_ranges]
    // FiLM (cfg.film): gb = film_c2(relu(film_c1(ctx_t))) per window, ctx_t the standardized context the scores
    // use; gamma = gb[0:H1], beta = gb[H1:2*H1] (H1 = mlp[0].out) and the first hidden layer becomes
    // relu((1 + gamma) * (W1 x + b1) + beta) - one gamma/beta for every pair.
    M6Dense film_c1;               // [F, ctx_dim]
    M6Dense film_c2;               // [2*H1, F]
    // Draft input (cfg.draft): the exporter folds the draft vector's PCA into the weights that read it (S = state
    // width, R = draft_tok_dim + 2 = the token embedding, nd / 3 and has_next rows):
    //   u[t,r] = U_r ctx_t + [nd > 0] draft_A[r]^T (m - draft_mu) + draft_U_rest[r]^T [tok_emb[tok] ; nd/3 ; hn]
    //   FiLM's hidden layer: relu(film_c1 ctx_t + [nd > 0] film_dA (m - draft_mu) + film_d_rest [...])
    std::vector<float> draft_mu;      // [S]
    std::vector<float> draft_A;       // [n_ranges, S, dim_e]
    std::vector<float> draft_U_rest;  // [n_ranges, R, dim_e]
    std::vector<float> tok_emb;       // [draft_vocab + 1, draft_tok_dim]
    M6Dense film_dA;                  // [F, S]  (no bias; empty without film)
    M6Dense film_d_rest;              // [F, R]
};

// Draft-input helpers shared by the CPU reference and the CUDA path's host side.
// The R = draft_tok_dim + 2 "rest" inputs of one decision: [tok_emb[tok] ; nd / 3 ; has_next] (fp32;
// the token is the pad row unless has_next and 0 <= tok0 < draft_vocab).
void m6_draft_rest(const M6Model& m, const M6DraftIn& d, float* rest);
// IEEE f32 -> f16 -> f32, round to nearest even (the .hidden dump's packing of the MTP states).
float m6_round_f16(float v);
// IEEE f16 bits -> f32 (exact), the reference's own conversion (tests read fp16 golden states with it).
float m6_f16_to_f32(uint16_t h);

// Load and verify a SECCF2 file.  Rejects bad magic/version, a feature_contract outside `accepted`, tensor
// shapes inconsistent with the config header, or any tensor whose SHA-256 does not match its stored digest.
M6Status load_seccf2(const std::string& path, const std::vector<int>& accepted_contracts, M6Model& out,
                     std::string& err);

// Streaming CPU reference forecaster: one boot's worth of causal state, advanced window by window.
class M6Forecaster {
  public:
    explicit M6Forecaster(const M6Model& m);

    void reset();

    // Advance with one verify window.  ctx is the fp16 final hidden (n_ctx halves) or null when absent; an
    // all-zero ctx buffer means the same as null: the trainer leaves the context EMAs untouched on a window without a
    // hidden state (it does not decay them), and a real hidden state never standardizes to zero.
    // used_ids[i] in [0, n_pairs), used_counts[i] rows routing that pair (already capped at 255).
    void update(const int32_t* used_ids, int n_used, const uint8_t* used_counts, int T, bool new_request,
                const uint16_t* ctx_fp16);

    // cfg.draft: the upcoming window's drafts for the decision after the window just updated.  update()
    // clears them (has_next = 0, nd = 0: "no next window"), so call this after update() and before logits().  The
    // states are copied (rounded to fp16) here.  A no-op for a model without the draft option.
    void set_drafts(const M6DraftIn& d);

    // forward logits [P, n_ranges] (raw, pre-sigmoid), the parity quantity.
    void logits(std::vector<float>& out) const;
    // contract forecast F = sigmoid(logits) * range_len, [P, n_ranges].
    void forecast(std::vector<float>& out) const;

    // Controller values V[p] = c*(F[R3] + w*F[R4]) from the current forecast.  res is [n_layers,n_expert].
    std::vector<float> values() const;

    // --- parity debugging: the intermediates of the window just updated, in the order the trainer builds them.
    // update() calls none of these and they only read state that logits() already maintains.
    void debug_features(std::vector<float>& out) const;              // [P,9] history features
    void debug_scores(std::vector<float>& out) const;                // [P,n_ranges] s[t,p,r] = <U_r ctx_t, E_p>
    void debug_film(std::vector<float>& out) const;                  // [2*H1] gamma|beta (empty without FiLM)
    const std::vector<float>& debug_draft_x() const { return dx_; }   // [S] m - mu of the drafts set (zeros if none)
    const std::vector<float>& debug_topic_q() const { return tq_; }  // [n_topic] 1 - cos(x_t, cbar before fold)
    const std::vector<float>& debug_ctx() const { return ctx_; }     // [ctx_dim] standardized hidden (zeros if none)
    float debug_new_request_flag() const { return nr_ ? 1.f : 0.f; }
    float debug_since_log() const;                                   // log1p(min(since, 65536)) as the net sees it

  private:
    void fold_topic(const float* x_std, bool has);
    void features(std::vector<float>& f) const;              // [P,9], the MLP input's first nine columns
    void proj_u(std::vector<float>& u) const;                // [n_ranges,dim_e] = U_r^T ctx_t
    void scores(const float* u, std::vector<float>& s) const;   // [P,n_ranges]
    void film_gb(std::vector<float>& gb) const;              // [2*H1] FiLM's gamma|beta for this window (cfg.film)
    const M6Model& m_;
    int P_, C_, K_, NR_;
    std::vector<float> alphas_;              // [P,5] per-pair EMA step (broadcast from theta by layer)
    std::vector<float> ind_;                 // [P,5] indicator EMAs
    std::vector<int64_t> last_use_;          // -1 never used
    std::vector<float> share_;               // [P]
    std::vector<float> ctx_;                 // [C_] standardized (zeros if no hidden)
    std::vector<float> cbar_;                // [K_, C_]
    std::vector<float> tq_;                  // [K_]
    std::vector<float> topic_alpha_;         // [K_]
    bool nr_ = false;
    long since_ = 0;
    long n_updates_ = 0;
    // the decision's draft inputs (set_drafts), cleared by update()
    int dnd_ = 0;                            // drafts used (0: the folded PCA block is skipped)
    std::vector<float> dx_;                  // [S] m - mu
    std::vector<float> drest_;               // [R] tok_emb row, nd/3, has_next
};

// A swap: e_in (layer `layer`) replaces e_out.  Layer mode: e_out is on the same layer (`layer_out` = -1).  Card mode
// (M6Pairing::kCard): e_out may be on another layer of the same card, always set (`layer_out` >= 0).
struct M6Swap {
    float margin;
    int layer, e_in, e_out;
    int layer_out = -1;   // -1: the layer of `layer` (layer mode, and anything that does not know the card pairing)
    int out_layer() const { return layer_out < 0 ? layer : layer_out; }
};

// How the controller pairs a candidate with a victim.  kLayer: within one layer (as the stock adaptive tier does).  kCard
// (--secc-m6-pairing card): within one card, i.e. any non-resident pair of the card's layers [lo, hi) for any resident
// pair of the same card (the card's cache slots then move between its layers).
enum class M6Pairing { kLayer, kCard };
// A group of layers whose experts may replace each other: the layers [lo, hi) one card runs - or, when `layers` is not
// empty, exactly those (ascending) layers of that card.  The engine hands the selection one group per card and expert
// blob size (the models' layers are not all one size: a swap trades a slot and a RAM place of one blob size), which is
// the card itself, one group, whenever the card's layers agree.
struct M6Card { int lo = 0, hi = 0; std::vector<int> layers; };

// The cards used when the caller names none: {0, min(21, n_layers)}, {min(21, n_layers), n_layers}.  21 is where the
// trainer's reference machine splits the 48 layers over its two GPUs, and the golden vectors were made with it; the
// engine always passes its own groups.  Layer mode only uses the split as the tie order of equal margins.
std::vector<M6Card> m6_default_cards(int n_layers);

// Card-mode selection over the values V [n_layers * n_expert] (candidate and victim values already chosen by the
// residency, as in m6_choose_swaps) and the residency res [n_layers * n_expert] bytes: per card, the non-resident pairs
// by V desc (ties: id asc, id = l*n_expert + e within the card's flattened index) paired i-th for i-th with the resident
// pairs by V asc (same ties) while V_in - V_out > theta, stopping at the first failure; then every card's swaps by
// margin desc (stable: card order, then pair order) cut to `budget`.  Shared by the CPU reference and M6Device (whose
// card-mode round selects on the host from a D2H of V).
std::vector<M6Swap> m6_select_card(const float* V, const uint8_t* res, int n_layers, int n_expert,
                                   const std::vector<M6Card>& cards, float theta, int budget);
// The same list, element for element (tests/core/secc_m6_select_test.cpp), in one pass that keeps only the `budget` best
// candidates and victims of a card instead of copying and sorting every pair.  V must hold no NaN.
std::vector<M6Swap> m6_select_card_fast(const float* V, const uint8_t* res, int n_layers, int n_expert,
                                        const std::vector<M6Card>& cards, float theta, int budget);

// The controller: V from the forecast, best non-resident for worst resident while V_in - V_out > theta, collected per
// card then across layers, sorted by margin desc (stable), capped at `budget`.  res is [n_layers,n_expert] bytes.
//
// V = c*(F[R3] + w*F[R4]): the near ranges count for little because a swapped-in expert arrives a few windows later.
// r2_in / r2_out (--secc-m6-r2 IN,OUT) add F[R2] to the value of a candidate (non-resident pair) and of a victim
// (resident pair): V = c*((F[R3] + w*F[R4]) + r2_x*F[R2]).
//
// `pairing` kCard pairs across the layers of a card (`cards`, default m6_default_cards) and returns swaps with
// layer_out set; kLayer (the default) pairs within a layer.
std::vector<M6Swap> m6_choose_swaps(const std::vector<float>& F, const uint8_t* res, const M6Config& cfg,
                                    float w, float theta, float c_ms, int budget, float r2_in = 0.f,
                                    float r2_out = 0.f, M6Pairing pairing = M6Pairing::kLayer,
                                    const std::vector<M6Card>* cards = nullptr);

}   // namespace strata::core
