// src/core/secc_m6.cpp - see include/strata/core/secc_m6.hpp.
#include "strata/core/secc_m6.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace strata::core {

const char* m6_status_name(M6Status s) {
    switch (s) {
        case M6Status::kOk: return "ok";
        case M6Status::kBadMagic: return "bad-magic";
        case M6Status::kBadVersion: return "bad-version";
        case M6Status::kUnsupportedContract: return "unsupported-feature-contract";
        case M6Status::kUnsupportedShape: return "unsupported-shape";
        case M6Status::kChecksum: return "checksum-mismatch";
        case M6Status::kTruncated: return "truncated";
    }
    return "unknown";
}

// ------------------------------------------------------------------ SHA-256 (self-contained, no deps)
namespace {
constexpr uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
                     0x5be0cd19u};
    uint64_t bitlen = (uint64_t) len * 8ull;
    size_t i = 0;
    auto block = [&](const uint8_t* p) {
        uint32_t w[64];
        for (int t = 0; t < 16; ++t)
            w[t] = ((uint32_t) p[t * 4] << 24) | ((uint32_t) p[t * 4 + 1] << 16) | ((uint32_t) p[t * 4 + 2] << 8) |
                   (uint32_t) p[t * 4 + 3];
        for (int t = 16; t < 64; ++t) {
            uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 64; ++t) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K256[t] + w[t];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    for (; i + 64 <= len; i += 64) block(data + i);
    uint8_t tail[128];
    size_t rem = len - i;
    std::memcpy(tail, data + i, rem);
    tail[rem] = 0x80;
    size_t pad = (rem < 56) ? 64 : 128;
    std::memset(tail + rem + 1, 0, pad - rem - 1);
    for (int t = 0; t < 8; ++t) tail[pad - 8 + t] = (uint8_t) (bitlen >> (56 - 8 * t));
    block(tail);
    if (pad == 128) block(tail + 64);
    for (int t = 0; t < 8; ++t) {
        out[t * 4] = (uint8_t) (h[t] >> 24); out[t * 4 + 1] = (uint8_t) (h[t] >> 16);
        out[t * 4 + 2] = (uint8_t) (h[t] >> 8); out[t * 4 + 3] = (uint8_t) h[t];
    }
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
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

inline float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// f32 -> f16 bits, round to nearest even: the same rule as secc_hidden.cpp's secc_f32_to_f16 (the .hidden dump's
// packing), kept here so this file stays free of the engine's sources (the parity tests build it alone).
inline uint16_t f32_to_f16_rne(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000u);
    const int32_t e32 = (int32_t) ((bits >> 23) & 0xFF);
    const uint32_t m = bits & 0x7FFFFF;
    if (e32 == 0xFF) return (uint16_t) (sign | (m ? 0x7E00u : 0x7C00u));
    const int32_t e = e32 - 127 + 15;
    if (e < 1) {
        const uint32_t mag = (uint32_t) std::llrint(std::ldexp(std::fabs(v), 24));
        return (uint16_t) (sign | (uint16_t) mag);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00);
    uint32_t keep = m >> 13;
    const uint32_t rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (keep & 1))) {
        keep += 1;
        if (keep == 0x400) return (uint16_t) (sign | (uint16_t) ((e + 1) << 10));
    }
    return (uint16_t) (sign | (uint16_t) ((uint32_t) e << 10) | (uint16_t) keep);
}
}   // namespace

float m6_round_f16(float v) { return fp16_to_f32(f32_to_f16_rne(v)); }
float m6_f16_to_f32(uint16_t h) { return fp16_to_f32(h); }

void m6_draft_rest(const M6Model& m, const M6DraftIn& d, float* rest) {
    const M6Config& c = m.cfg;
    const int td = c.draft_tok_dim, V = c.draft_vocab;
    const int64_t tok = (d.has_next && d.tok0 >= 0 && d.tok0 < V) ? (int64_t) d.tok0 : (int64_t) V;   // V: the pad row
    const float* row = &m.tok_emb[(size_t) tok * (size_t) td];
    for (int k = 0; k < td; ++k) rest[k] = row[k];
    const int nd = (d.has_next && d.states != nullptr) ? std::min(std::max(d.nd, 0), kM6DraftMaxRows) : 0;
    rest[td] = (float) nd / 3.0f;                  // fp32, as the trainer
    rest[td + 1] = d.has_next ? 1.f : 0.f;
}

// ------------------------------------------------------------------ SECCF2 loader
namespace {
struct Reader {
    const uint8_t* p; size_t n, off = 0;
    bool need(size_t k) const { return off + k <= n; }
    uint8_t u8() { return p[off++]; }
    int32_t i32() { int32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint32_t u32() { uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint64_t u64() { uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
    float f32() { uint32_t v = u32(); float f; std::memcpy(&f, &v, 4); return f; }
    std::string str() { int len = (int) (uint16_t) ((p[off]) | (p[off + 1] << 8)); off += 2; std::string s((const char*) p + off, len); off += len; return s; }
};

size_t dtype_size(uint8_t dt) { return (dt == 0 || dt == 2) ? 4 : (dt == 1 ? 2 : 1); }
}   // namespace

M6Status load_seccf2(const std::string& path, const std::vector<int>& accepted_contracts, M6Model& out,
                     std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path; return M6Status::kTruncated; }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    Reader r{buf.data(), buf.size()};
    if (!r.need(8 + 4 + 4 + 32)) { err = "short header"; return M6Status::kTruncated; }
    if (std::memcmp(r.p, "SECCF2\x00\x00", 8) != 0) { err = "bad magic"; return M6Status::kBadMagic; }
    r.off += 8;
    uint32_t version = r.u32();
    if (version != kM6Seccf2Version && version != kM6Seccf2VersionOpts) {
        err = "SECCF2 version " + std::to_string(version);
        return M6Status::kBadVersion;
    }
    int contract = (int) r.u32();
    r.off += 32;   // the trainer's digest of its feature definitions (informative; `contract` is what is checked)
    if (std::find(accepted_contracts.begin(), accepted_contracts.end(), contract) == accepted_contracts.end()) {
        err = "feature_contract " + std::to_string(contract) + " not implemented";
        return M6Status::kUnsupportedContract;
    }
    out.cfg.feature_contract = contract;
    if (!r.need(13 * 4 + 5 * 4)) { err = "short config"; return M6Status::kTruncated; }
    M6Config& c = out.cfg;
    c.n_layers = r.i32(); c.n_expert = r.i32(); c.ctx_dim = r.i32(); c.dim_e = r.i32(); c.d_feat = r.i32();
    c.n_ranges = r.i32(); c.input_width = r.i32(); c.n_topic = r.i32();
    c.hist_ctx = r.i32() != 0; c.score_in = r.i32() != 0; c.req_meta = r.i32() != 0; c.learn_decay = r.i32() != 0;
    c.base_in = r.i32();
    c.hl_min = r.f32(); c.hl_max = r.f32(); c.ctrl_w = r.f32(); c.ctrl_theta = r.f32(); c.ctrl_c = r.f32();
    c.seccf2_version = version;
    c.options = 0;
    if (version >= kM6Seccf2VersionOpts) {   // version 2: the option mask (version 1 has none: every option off)
        if (!r.need(4)) { err = "short option mask"; return M6Status::kTruncated; }
        c.options = r.u32();
    }
    if (c.options & kM6OptJoint) { err = "the joint option is not implemented in this loader"; return M6Status::kUnsupportedShape; }
    const uint32_t known_opts = kM6OptFilm | kM6OptDraft;
    if (c.options & ~known_opts) {
        err = "unknown SECCF2 option bits " + std::to_string(c.options & ~known_opts) +
              " (this loader knows film and draft)";
        return M6Status::kUnsupportedShape;
    }
    c.film = (c.options & kM6OptFilm) != 0;
    c.draft = (c.options & kM6OptDraft) != 0;
    c.draft_state_dim = c.draft_tok_dim = c.draft_vocab = 0;
    if (c.hist_ctx) { err = "the hist_ctx option is not implemented in this loader"; return M6Status::kUnsupportedShape; }
    if (c.n_ranges < 4) { err = "controller needs >= 4 ranges"; return M6Status::kUnsupportedShape; }

    uint32_t n_tensors = r.u32();

    // Read all tensors into a name -> (bytes, shape, dtype) table, verifying each SHA-256.
    struct Raw { std::vector<uint8_t> bytes; std::vector<int64_t> dims; uint8_t dt; };
    std::vector<std::pair<std::string, Raw>> table;
    for (uint32_t t = 0; t < n_tensors; ++t) {
        if (!r.need(2)) { err = "truncated tensor name"; return M6Status::kTruncated; }
        std::string name = r.str();
        uint8_t dt = r.u8(); uint8_t nd = r.u8();
        std::vector<int64_t> dims; long long cnt = 1;
        for (int d = 0; d < nd; ++d) { int32_t s = r.i32(); dims.push_back(s); cnt *= s; }
        uint64_t nbytes = r.u64();
        if (!r.need(32 + nbytes)) { err = "truncated tensor " + name; return M6Status::kTruncated; }
        const uint8_t* sha = r.p + r.off; r.off += 32;
        const uint8_t* data = r.p + r.off; r.off += nbytes;
        if ((uint64_t) cnt * dtype_size(dt) != nbytes) { err = "shape/size mismatch in " + name; return M6Status::kUnsupportedShape; }
        uint8_t got[32]; sha256(data, nbytes, got);
        if (std::memcmp(got, sha, 32) != 0) { err = "sha256 mismatch: " + name; return M6Status::kChecksum; }
        Raw raw; raw.bytes.assign(data, data + nbytes); raw.dims = dims; raw.dt = dt;
        table.emplace_back(name, std::move(raw));
    }

    auto find = [&](const std::string& nm) -> const Raw* {
        for (auto& kv : table) if (kv.first == nm) return &kv.second;
        return nullptr;
    };
    auto as_f32 = [&](const Raw* raw, std::vector<float>& dst) {
        size_t n = raw->bytes.size() / 4; dst.resize(n);
        std::memcpy(dst.data(), raw->bytes.data(), raw->bytes.size());
    };

    const long long P = c.n_pairs();
    struct Expect { const char* name; std::vector<int64_t> dims; bool req; };
    // shape-generic: build expectations from the config read above (no size is hard-coded).
    if (!find("E") || !find("b") || !find("U") || !find("theta") || !find("rank_log")) { err = "missing core tensor"; return M6Status::kUnsupportedShape; }
    auto chk_dims = [&](const char* nm, const Raw* raw, std::vector<int64_t> want) -> bool {
        if (!raw) { err = std::string("missing ") + nm; return false; }
        if (raw->dims != want) { err = std::string("shape ") + nm; return false; }
        return true;
    };
    if (!chk_dims("E", find("E"), {P, c.dim_e})) return M6Status::kUnsupportedShape;
    if (!chk_dims("b", find("b"), {P, c.n_ranges})) return M6Status::kUnsupportedShape;
    if (!chk_dims("U", find("U"), {c.n_ranges, c.ctx_dim, c.dim_e})) return M6Status::kUnsupportedShape;
    if (!chk_dims("theta", find("theta"), {c.n_layers, 5})) return M6Status::kUnsupportedShape;
    if (!chk_dims("rank_log", find("rank_log"), {P})) return M6Status::kUnsupportedShape;
    if (c.n_topic > 0 && !chk_dims("topic_hls", find("topic_hls"), {c.n_topic})) return M6Status::kUnsupportedShape;

    as_f32(find("E"), out.E); as_f32(find("b"), out.b); as_f32(find("U"), out.U);
    as_f32(find("theta"), out.theta); as_f32(find("rank_log"), out.rank_log);
    if (c.n_topic > 0) as_f32(find("topic_hls"), out.topic_hls);

    // MLP: consecutive mlp.{i}.weight/bias for i = 0,2,4,... present. Validate widths against input_width and n_ranges.
    out.mlp.clear();
    for (int i = 0;; i += 2) {
        std::string wn = "mlp." + std::to_string(i) + ".weight";
        const Raw* w = find(wn);
        if (!w) break;
        const Raw* bb = find("mlp." + std::to_string(i) + ".bias");
        if (!bb || w->dims.size() != 2 || bb->dims[0] != w->dims[0]) { err = "bad mlp layer " + wn; return M6Status::kUnsupportedShape; }
        M6Dense d; d.out = (int) w->dims[0]; d.in = (int) w->dims[1];
        as_f32(w, d.w); as_f32(bb, d.bias);
        out.mlp.push_back(std::move(d));
    }
    if (out.mlp.empty()) { err = "no mlp tensors"; return M6Status::kUnsupportedShape; }
    if (out.mlp.front().in != c.input_width) { err = "mlp input width mismatch"; return M6Status::kUnsupportedShape; }
    if (out.mlp.back().out != c.n_ranges) { err = "mlp output range count mismatch"; return M6Status::kUnsupportedShape; }

    // FiLM: film_c1 [F, ctx_dim] + bias, film_c2 [2*H1, F] + bias, H1 = the first layer's width.
    out.film_c1 = M6Dense{};
    out.film_c2 = M6Dense{};
    if (c.film) {
        if (out.mlp.size() < 2) { err = "film needs a hidden first layer (an mlp of >= 2 stages)"; return M6Status::kUnsupportedShape; }
        const int64_t h1 = out.mlp.front().out;
        const Raw* w1 = find("film_c1.weight");
        const Raw* b1 = find("film_c1.bias");
        const Raw* w2 = find("film_c2.weight");
        const Raw* b2 = find("film_c2.bias");
        if (!w1 || !b1 || !w2 || !b2) { err = "film option set but film_c1/film_c2 tensors missing"; return M6Status::kUnsupportedShape; }
        if (w1->dims.size() != 2 || w1->dims[1] != c.ctx_dim || w1->dims[0] < 1) { err = "shape film_c1.weight"; return M6Status::kUnsupportedShape; }
        const int64_t f = w1->dims[0];
        if (!chk_dims("film_c1.bias", b1, {f})) return M6Status::kUnsupportedShape;
        if (!chk_dims("film_c2.weight", w2, {2 * h1, f})) return M6Status::kUnsupportedShape;
        if (!chk_dims("film_c2.bias", b2, {2 * h1})) return M6Status::kUnsupportedShape;
        if (w1->dt != 0 || b1->dt != 0 || w2->dt != 0 || b2->dt != 0) { err = "film tensors must be f32"; return M6Status::kUnsupportedShape; }
        out.film_c1.out = (int) f; out.film_c1.in = c.ctx_dim;
        as_f32(w1, out.film_c1.w); as_f32(b1, out.film_c1.bias);
        out.film_c2.out = (int) (2 * h1); out.film_c2.in = (int) f;
        as_f32(w2, out.film_c2.w); as_f32(b2, out.film_c2.bias);
    }

    // draft input: draft_mu [S], draft_A [n_ranges, S, dim_e], draft_U_rest [n_ranges, R, dim_e], tok_emb [V + 1, R - 2];
    // with FiLM also film_dA [F, S] and film_d_rest [F, R] (F = film_c1's width).  Every size comes from the tensors.
    out.draft_mu.clear(); out.draft_A.clear(); out.draft_U_rest.clear(); out.tok_emb.clear();
    out.film_dA = M6Dense{};
    out.film_d_rest = M6Dense{};
    if (c.draft) {
        const Raw* mu = find("draft_mu");
        const Raw* da = find("draft_A");
        const Raw* dr = find("draft_U_rest");
        const Raw* te = find("tok_emb");
        if (!mu || !da || !dr || !te) { err = "draft option set but draft_mu/draft_A/draft_U_rest/tok_emb missing"; return M6Status::kUnsupportedShape; }
        if (mu->dims.size() != 1 || mu->dims[0] < 1) { err = "shape draft_mu"; return M6Status::kUnsupportedShape; }
        const int64_t S = mu->dims[0];
        if (!chk_dims("draft_A", da, {c.n_ranges, S, c.dim_e})) return M6Status::kUnsupportedShape;
        if (dr->dims.size() != 3 || dr->dims[0] != c.n_ranges || dr->dims[1] < 3 || dr->dims[2] != c.dim_e) {
            err = "shape draft_U_rest"; return M6Status::kUnsupportedShape;
        }
        const int64_t R = dr->dims[1];
        if (te->dims.size() != 2 || te->dims[0] < 1 || te->dims[1] != R - 2) { err = "shape tok_emb"; return M6Status::kUnsupportedShape; }
        if (mu->dt != 0 || da->dt != 0 || dr->dt != 0 || te->dt != 0) { err = "draft tensors must be f32"; return M6Status::kUnsupportedShape; }
        as_f32(mu, out.draft_mu); as_f32(da, out.draft_A); as_f32(dr, out.draft_U_rest); as_f32(te, out.tok_emb);
        if (c.film) {
            const Raw* fa = find("film_dA");
            const Raw* fr = find("film_d_rest");
            const int64_t f = out.film_c1.out;
            if (!fa || !fr) { err = "draft + film but film_dA/film_d_rest missing"; return M6Status::kUnsupportedShape; }
            if (!chk_dims("film_dA", fa, {f, S})) return M6Status::kUnsupportedShape;
            if (!chk_dims("film_d_rest", fr, {f, R})) return M6Status::kUnsupportedShape;
            if (fa->dt != 0 || fr->dt != 0) { err = "draft tensors must be f32"; return M6Status::kUnsupportedShape; }
            out.film_dA.out = (int) f; out.film_dA.in = (int) S; as_f32(fa, out.film_dA.w);
            out.film_d_rest.out = (int) f; out.film_d_rest.in = (int) R; as_f32(fr, out.film_d_rest.w);
        }
        c.draft_state_dim = (int) S;
        c.draft_tok_dim = (int) (R - 2);
        c.draft_vocab = (int) (te->dims[0] - 1);
    }

    out.range_len.assign({1.f, 3.f, 12.f, 48.f});   // windows in R1..R4 (fixed by the feature contract)
    if (c.n_ranges != 4) { err = "exactly 4 forecast ranges are implemented"; return M6Status::kUnsupportedShape; }
    return M6Status::kOk;
}

// ------------------------------------------------------------------ streaming forecaster
M6Forecaster::M6Forecaster(const M6Model& m) : m_(m) {
    P_ = (int) m.cfg.n_pairs(); C_ = m.cfg.ctx_dim; K_ = m.cfg.n_topic; NR_ = m.cfg.n_ranges;
    alphas_.assign((size_t) P_ * 5, 0.f);
    for (int l = 0; l < m.cfg.n_layers; ++l) {
        for (int j = 0; j < 5; ++j) {
            double hl = std::exp(m.theta[l * 5 + j]);
            hl = std::min(std::max(hl, (double) m.cfg.hl_min), (double) m.cfg.hl_max);
            float a = (float) (1.0 - std::pow(0.5, 1.0 / hl));
            for (int e = 0; e < m.cfg.n_expert; ++e) alphas_[(size_t) (l * m.cfg.n_expert + e) * 5 + j] = a;
        }
    }
    topic_alpha_.resize(K_);
    for (int k = 0; k < K_; ++k) topic_alpha_[k] = (float) (1.0 - std::pow(0.5, 1.0 / m.topic_hls[k]));
    if (m.cfg.draft) {
        dx_.assign((size_t) m.cfg.draft_state_dim, 0.f);
        drest_.assign((size_t) m.cfg.draft_tok_dim + 2, 0.f);
    }
    reset();
}

// Draft input: m = mean_j LN(round_f16(s_j)), x = m - mu; rest = [token embedding ; nd/3 ; has_next].  LN as the context
// standardization in update() (double sums, fp32 result); the mean over drafts adds the rows in order in fp32 and
// divides by nd, as numpy's mean(0) does in the trainer.
void M6Forecaster::set_drafts(const M6DraftIn& d) {
    const M6Config& c = m_.cfg;
    if (!c.draft) return;
    const int S = c.draft_state_dim;
    m6_draft_rest(m_, d, drest_.data());
    const int nd = (d.has_next && d.states != nullptr) ? std::min(std::max(d.nd, 0), kM6DraftMaxRows) : 0;
    dnd_ = nd;
    std::fill(dx_.begin(), dx_.end(), 0.f);
    if (nd == 0) return;
    std::vector<float> acc((size_t) S, 0.f), v((size_t) S);
    for (int j = 0; j < nd; ++j) {
        const float* s = d.states + (size_t) j * (size_t) S;
        double sum = 0.0;
        for (int i = 0; i < S; ++i) { v[i] = m6_round_f16(s[i]); sum += (double) v[i]; }
        const float mu = (float) (sum / S);
        double ss = 0.0;
        for (int i = 0; i < S; ++i) { const double dd = (double) v[i] - mu; ss += dd * dd; }
        float sd = (float) std::sqrt(ss / S); if (sd < 1e-6f) sd = 1e-6f;
        for (int i = 0; i < S; ++i) acc[i] += (v[i] - mu) / sd;
    }
    const float fnd = (float) nd;
    for (int i = 0; i < S; ++i) dx_[i] = acc[i] / fnd - m_.draft_mu[i];
}

void M6Forecaster::reset() {
    ind_.assign((size_t) P_ * 5, 0.f);
    last_use_.assign(P_, -1);
    share_.assign(P_, 0.f);
    ctx_.assign(C_, 0.f);
    cbar_.assign((size_t) K_ * C_, 0.f);
    tq_.assign(K_, 0.f);
    nr_ = false; since_ = 0; n_updates_ = 0;
    if (m_.cfg.draft) set_drafts(M6DraftIn{});   // "no next window" until a caller says otherwise
}

void M6Forecaster::update(const int32_t* used_ids, int n_used, const uint8_t* used_counts, int T, bool new_request,
                          const uint16_t* ctx_fp16) {
    // indicator EMAs: decay all toward 0, then add alpha to used ids.
    for (int j = 0; j < 5; ++j) {
        for (int p = 0; p < P_; ++p) {
            float& h = ind_[(size_t) p * 5 + j];
            float a = alphas_[(size_t) p * 5 + j];
            h -= a * h;
        }
    }
    for (int i = 0; i < n_used; ++i) {
        int32_t u = used_ids[i];
        if (u < 0 || u >= P_) continue;
        for (int j = 0; j < 5; ++j) ind_[(size_t) u * 5 + j] += alphas_[(size_t) u * 5 + j];
    }
    long t = n_updates_;   // the index of this window (starts at 0)
    for (int i = 0; i < n_used; ++i) { int32_t u = used_ids[i]; if (u >= 0 && u < P_) last_use_[u] = t; }
    std::fill(share_.begin(), share_.end(), 0.f);
    if (T > 0) for (int i = 0; i < n_used; ++i) { int32_t u = used_ids[i]; if (u >= 0 && u < P_) share_[u] = (float) used_counts[i] / (float) T; }

    // ctx: standardize the fp16 final hidden (zeros when absent), population std clamp 1e-6, fp32.
    bool present = ctx_fp16 != nullptr;
    if (present) {
        double sum = 0.0;
        for (int c = 0; c < C_; ++c) sum += (double) fp16_to_f32(ctx_fp16[c]);
        float mu = (float) (sum / C_);
        double ss = 0.0;
        for (int c = 0; c < C_; ++c) { double d = (double) fp16_to_f32(ctx_fp16[c]) - mu; ss += d * d; }
        float sd = (float) std::sqrt(ss / C_); if (sd < 1e-6f) sd = 1e-6f;
        for (int c = 0; c < C_; ++c) ctx_[c] = ((float) fp16_to_f32(ctx_fp16[c]) - mu) / sd;
    } else {
        std::fill(ctx_.begin(), ctx_.end(), 0.f);
    }
    // The trainer folds the context EMAs only at windows that *have* a hidden state, and leaves cbar untouched
    // elsewhere - it does not decay it toward zero.  A caller may express "no hidden state"
    // either by passing null or by passing zeros (what the golden vectors store), and both must give the same
    // state, so fold only when the standardized context is not all zeros.  A real hidden state standardizes to a
    // nonzero vector, so this cannot drop a genuine window.
    bool nonzero_ctx = false;
    for (int c = 0; c < C_ && !nonzero_ctx; ++c) nonzero_ctx = ctx_[c] != 0.f;
    fold_topic(ctx_.data(), present && nonzero_ctx);

    // request inputs (since uses the pre-increment n_updates, as the trainer).
    since_ = (n_updates_ == 0 || new_request) ? 0 : since_ + 1;
    nr_ = new_request;
    n_updates_++;
    if (m_.cfg.draft) set_drafts(M6DraftIn{});   // this decision's drafts are set after the update
}

void M6Forecaster::fold_topic(const float* x_std, bool has) {
    const double eps = 1e-12;
    double nx = 0.0; for (int c = 0; c < C_; ++c) nx += (double) x_std[c] * x_std[c];
    nx = std::sqrt(nx);
    for (int k = 0; k < K_; ++k) {
        float* cb = &cbar_[(size_t) k * C_];
        double dot = 0.0, nc = 0.0;
        for (int c = 0; c < C_; ++c) { dot += (double) cb[c] * x_std[c]; nc += (double) cb[c] * cb[c]; }
        nc = std::sqrt(nc);
        bool ok = has && nc > eps && nx > eps;
        tq_[k] = ok ? (float) (1.0 - dot / std::max(nc * nx, eps)) : 0.f;
        if (has) { float a = topic_alpha_[k]; for (int c = 0; c < C_; ++c) cb[c] += a * (x_std[c] - cb[c]); }
    }
}

// The nine history features of every pair, in the trainer's order: the five indicator EMAs, log1p(age) (age capped at
// 4096, never-used pairs get the cap), the never-used flag, the row share and log1p(rank).
void M6Forecaster::features(std::vector<float>& f) const {
    f.assign((size_t) P_ * 9, 0.f);
    long t = n_updates_ - 1;                       // the index of the window just updated
    for (int p = 0; p < P_; ++p) {
        float* row = &f[(size_t) p * 9];
        int q = 0;
        for (int j = 0; j < 5; ++j) row[q++] = ind_[(size_t) p * 5 + j];
        long lu = last_use_[p];
        float age = (lu >= 0) ? (float) (t - lu) : 4096.0f;
        if (age > 4096.f) age = 4096.f;
        row[q++] = std::log1pf(age);
        row[q++] = (lu < 0) ? 1.f : 0.f;
        row[q++] = share_[p];
        row[q++] = m_.rank_log[p];
    }
}

// u[r][d] = sum_c ctx[c] * U[r,c,d]  (shared by all pairs).
void M6Forecaster::proj_u(std::vector<float>& u) const {
    const int dim_e = m_.cfg.dim_e;
    u.assign((size_t) NR_ * dim_e, 0.f);
    for (int r = 0; r < NR_; ++r)
        for (int d = 0; d < dim_e; ++d) {
            double acc = 0.0; const float* Urd = &m_.U[((size_t) r * C_) * dim_e + d];
            for (int cc = 0; cc < C_; ++cc) acc += (double) ctx_[cc] * Urd[(size_t) cc * dim_e];
            u[(size_t) r * dim_e + d] = (float) acc;
        }
    // draft input: + draft_A^T x + draft_U_rest^T rest as one fp32 term of its own; draft_A only with drafts
    if (m_.cfg.draft) {
        const int S = m_.cfg.draft_state_dim, R = m_.cfg.draft_tok_dim + 2;
        for (int r = 0; r < NR_; ++r)
            for (int d = 0; d < dim_e; ++d) {
                double acc = 0.0;
                if (dnd_ > 0) {
                    const float* A = &m_.draft_A[((size_t) r * S) * dim_e + d];
                    for (int i = 0; i < S; ++i) acc += (double) dx_[i] * A[(size_t) i * dim_e];
                }
                const float* B = &m_.draft_U_rest[((size_t) r * R) * dim_e + d];
                for (int k = 0; k < R; ++k) acc += (double) drest_[k] * B[(size_t) k * dim_e];
                u[(size_t) r * dim_e + d] = u[(size_t) r * dim_e + d] + (float) acc;
            }
    }
}

// s[t,p,r] = <u_r, E_p>.
void M6Forecaster::scores(const float* u, std::vector<float>& s) const {
    const int dim_e = m_.cfg.dim_e;
    s.assign((size_t) P_ * NR_, 0.f);
    for (int p = 0; p < P_; ++p) {
        const float* Ep = &m_.E[(size_t) p * dim_e];
        for (int r = 0; r < NR_; ++r) {
            double acc = 0.0; const float* ur = &u[(size_t) r * dim_e];
            for (int d = 0; d < dim_e; ++d) acc += (double) ur[d] * Ep[d];
            s[(size_t) p * NR_ + r] = (float) acc;
        }
    }
}

float M6Forecaster::debug_since_log() const { return std::log1pf((float) std::min(since_, 65536L)); }

// FiLM: gb = film_c2(relu(film_c1(ctx_t))), [gamma | beta], each 2*H1 / 2 long.  Both dot products accumulate in
// double from the bias, ascending in the input index (as the MLP below and proj_u do), then round to fp32.  ctx_t is
// the standardized context (zeros at a window without a hidden state).
void M6Forecaster::film_gb(std::vector<float>& gb) const {
    const M6Dense& A = m_.film_c1;
    const M6Dense& B = m_.film_c2;
    std::vector<float> h(A.out);
    for (int o = 0; o < A.out; ++o) {
        double acc = A.bias[o];
        const float* row = &A.w[(size_t) o * A.in];
        for (int i = 0; i < A.in; ++i) acc += (double) row[i] * ctx_[i];
        float v = (float) acc;
        if (m_.cfg.draft) {   // draft input: its own fp32 term
            const int S = m_.cfg.draft_state_dim, R = m_.cfg.draft_tok_dim + 2;
            double ad = 0.0;
            if (dnd_ > 0) {
                const float* fa = &m_.film_dA.w[(size_t) o * S];
                for (int i = 0; i < S; ++i) ad += (double) fa[i] * dx_[i];
            }
            const float* fr = &m_.film_d_rest.w[(size_t) o * R];
            for (int k = 0; k < R; ++k) ad += (double) fr[k] * drest_[k];
            v = v + (float) ad;
        }
        h[o] = v > 0.f ? v : 0.f;
    }
    gb.assign(B.out, 0.f);
    for (int o = 0; o < B.out; ++o) {
        double acc = B.bias[o];
        const float* row = &B.w[(size_t) o * B.in];
        for (int i = 0; i < B.in; ++i) acc += (double) row[i] * h[i];
        gb[o] = (float) acc;
    }
}

void M6Forecaster::debug_film(std::vector<float>& out) const {
    if (m_.cfg.film) film_gb(out);
    else out.clear();
}

void M6Forecaster::debug_features(std::vector<float>& out) const { features(out); }
void M6Forecaster::debug_scores(std::vector<float>& out) const {
    std::vector<float> u;
    proj_u(u);
    scores(u.data(), out);
}

void M6Forecaster::logits(std::vector<float>& out) const {
    const M6Config& c = m_.cfg;
    int base = c.base_in, n_extra = K_ + (c.req_meta ? 2 : 0);
    int in_w = base + n_extra;   // == c.input_width
    out.assign((size_t) P_ * NR_, 0.f);

    std::vector<float> f, u, s;
    features(f);
    proj_u(u);
    scores(u.data(), s);

    float meta0 = nr_ ? 1.f : 0.f;
    float meta1 = debug_since_log();
    std::vector<float> gb;                 // FiLM: [gamma | beta] of the first hidden layer, shared by every pair
    if (c.film) film_gb(gb);
    const int film_h = c.film ? m_.film_c2.out / 2 : 0;

    std::vector<float> xin(in_w), tmp;
    for (int p = 0; p < P_; ++p) {
        int q = 0;
        const float* feat = &f[(size_t) p * 9];
        for (int i = 0; i < 9; ++i) xin[q++] = feat[i];
        if (c.score_in) for (int r = 0; r < 4; ++r) xin[q++] = s[(size_t) p * NR_ + r];
        for (int k = 0; k < K_; ++k) xin[q++] = tq_[k];
        if (c.req_meta) { xin[q++] = meta0; xin[q++] = meta1; }

        // MLP forward (relu between layers, none after the last).
        const float* cur = xin.data(); tmp.clear();
        for (size_t li = 0; li < m_.mlp.size(); ++li) {
            const M6Dense& L = m_.mlp[li];
            std::vector<float> nxt(L.out);
            for (int o = 0; o < L.out; ++o) {
                double acc = L.bias[o]; const float* row = &L.w[(size_t) o * L.in];
                for (int ixi = 0; ixi < L.in; ++ixi) acc += (double) row[ixi] * cur[ixi];
                nxt[o] = (float) acc;
            }
            if (li == 0 && film_h > 0)   // FiLM: (1 + gamma) * (W1 x + b1) + beta in fp32
                for (int o = 0; o < L.out && o < film_h; ++o) nxt[o] = (1.0f + gb[o]) * nxt[o] + gb[film_h + o];
            if (li + 1 < m_.mlp.size()) for (float& v : nxt) v = v > 0.f ? v : 0.f;
            tmp = std::move(nxt); cur = tmp.data();
        }
        for (int r = 0; r < NR_; ++r)
            out[(size_t) p * NR_ + r] = cur[r] + s[(size_t) p * NR_ + r] + m_.b[(size_t) p * NR_ + r];
    }
}

void M6Forecaster::forecast(std::vector<float>& out) const {
    logits(out);
    for (int p = 0; p < P_; ++p)
        for (int r = 0; r < NR_; ++r) out[(size_t) p * NR_ + r] = sigmoidf_(out[(size_t) p * NR_ + r]) * m_.range_len[r];
}

std::vector<float> M6Forecaster::values() const {
    std::vector<float> F; forecast(F);
    std::vector<float> V(P_);
    float w = m_.cfg.ctrl_w, cms = m_.cfg.ctrl_c;
    for (int p = 0; p < P_; ++p) V[p] = cms * (F[(size_t) p * NR_ + 2] + w * F[(size_t) p * NR_ + 3]);
    return V;
}

std::vector<M6Card> m6_default_cards(int n_layers) {
    const int mid = std::min(21, n_layers);
    return {{0, mid}, {mid, n_layers}};
}

std::vector<M6Swap> m6_select_card(const float* V, const uint8_t* res, int n_layers, int n_expert,
                                   const std::vector<M6Card>& cards, float theta, int budget) {
    std::vector<M6Swap> swaps;
    std::vector<std::pair<float, int>> cand, vict;   // (V, index within the group's flattened layers)
    std::vector<int> grp;                            // the group's layers, ascending
    for (const M6Card& cd : cards) {
        grp.clear();
        if (!cd.layers.empty()) { for (const int l : cd.layers) if (l >= 0 && l < n_layers) grp.push_back(l); }
        else for (int l = std::max(cd.lo, 0); l < std::min(cd.hi, n_layers); ++l) grp.push_back(l);
        if (grp.empty()) continue;
        const int n = (int) grp.size() * n_expert;
        cand.clear();
        vict.clear();
        for (int i = 0; i < n; ++i) {
            const size_t p = (size_t) grp[(size_t) (i / n_expert)] * (size_t) n_expert + (size_t) (i % n_expert);
            if (res[p]) vict.emplace_back(V[p], i); else cand.emplace_back(V[p], i);
        }
        if (cand.empty() || vict.empty()) continue;
        // np.argsort(kind="stable") of -V (candidates) / V (victims) over the ascending flattened ids = the strict total
        // order (V, id).  Only the first `budget` pairs can survive the global cut (a card's list is margin-descending
        // and the cut keeps the top `budget` by margin, ties in card order then pair order), so a partial sort of that
        // many gives the same list as the full stable sort.
        const size_t m = std::min(cand.size(), vict.size());
        const size_t k = std::min(m, (size_t) std::max(budget, 0));
        std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t) k, cand.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) k, vict.end(), [](const auto& a, const auto& b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        });
        for (size_t i = 0; i < k; ++i) {
            const float margin = cand[i].first - vict[i].first;
            if (margin <= theta) break;
            M6Swap s{margin, grp[(size_t) (cand[i].second / n_expert)], cand[i].second % n_expert, vict[i].second % n_expert};
            s.layer_out = grp[(size_t) (vict[i].second / n_expert)];
            swaps.push_back(s);
        }
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const M6Swap& a, const M6Swap& b) { return a.margin > b.margin; });
    if ((int) swaps.size() > budget) swaps.resize((size_t) std::max(budget, 0));
    return swaps;
}

namespace {
// The k first of a stream of (value, id) in the order (value best first, id ascending), the ids arriving ascending.
// Once k are held, a later value equal to the worst of them has the larger id, so only strictly better ones enter.
template <bool kMax>
struct M6TopK {
    std::vector<std::pair<float, int>> buf;
    size_t k = 0, cap = 0;
    float worst = 0.f;
    bool full = false;
    static bool before(const std::pair<float, int>& a, const std::pair<float, int>& b) {
        if (a.first != b.first) return kMax ? a.first > b.first : a.first < b.first;
        return a.second < b.second;
    }
    void reset(size_t k_) { k = k_; cap = std::max<size_t>(4 * k_, 256); buf.clear(); buf.reserve(cap); full = false; }
    bool enters(float v) const { return !full | (kMax ? v > worst : v < worst); }
    void add(float v, int id) {
        buf.emplace_back(v, id);
        if (buf.size() >= cap) shrink();
    }
    void shrink() {   // k >= 1 and buf.size() >= k
        std::nth_element(buf.begin(), buf.begin() + (ptrdiff_t) (k - 1), buf.end(), before);
        buf.resize(k);
        worst = buf[k - 1].first;
        full = true;
    }
    void finish() {
        if (buf.size() > k) shrink();
        std::sort(buf.begin(), buf.end(), before);
    }
};
}   // namespace

std::vector<M6Swap> m6_select_card_fast(const float* V, const uint8_t* res, int n_layers, int n_expert,
                                        const std::vector<M6Card>& cards, float theta, int budget) {
    std::vector<M6Swap> swaps;
    if (budget <= 0) return swaps;
    M6TopK<true> cand;
    M6TopK<false> vict;
    std::vector<int> grp;
    for (const M6Card& cd : cards) {
        grp.clear();
        if (!cd.layers.empty()) { for (const int l : cd.layers) if (l >= 0 && l < n_layers) grp.push_back(l); }
        else for (int l = std::max(cd.lo, 0); l < std::min(cd.hi, n_layers); ++l) grp.push_back(l);
        if (grp.empty()) continue;
        cand.reset((size_t) budget);
        vict.reset((size_t) budget);
        for (size_t gi = 0; gi < grp.size(); ++gi) {
            const float* Vl = V + (size_t) grp[gi] * (size_t) n_expert;
            const uint8_t* rl = res + (size_t) grp[gi] * (size_t) n_expert;
            const int base = (int) gi * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const bool r = rl[e] != 0;
                if ((r & vict.enters(Vl[e])) | (!r & cand.enters(Vl[e]))) {   // rare once both lists are full
                    if (r) vict.add(Vl[e], base + e); else cand.add(Vl[e], base + e);
                }
            }
        }
        cand.finish();
        vict.finish();
        const size_t k = std::min(cand.buf.size(), vict.buf.size());   // = min(all candidates, all victims, budget)
        for (size_t i = 0; i < k; ++i) {
            const float margin = cand.buf[i].first - vict.buf[i].first;
            if (margin <= theta) break;
            const int ci = cand.buf[i].second, vi = vict.buf[i].second;
            M6Swap s{margin, grp[(size_t) (ci / n_expert)], ci % n_expert, vi % n_expert};
            s.layer_out = grp[(size_t) (vi / n_expert)];
            swaps.push_back(s);
        }
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const M6Swap& a, const M6Swap& b) { return a.margin > b.margin; });
    if ((int) swaps.size() > budget) swaps.resize((size_t) budget);
    return swaps;
}

std::vector<M6Swap> m6_choose_swaps(const std::vector<float>& F, const uint8_t* res, const M6Config& cfg, float w,
                                    float theta, float c_ms, int budget, float r2_in, float r2_out, M6Pairing pairing,
                                    const std::vector<M6Card>* cards_in) {
    int NL = cfg.n_layers, NE = cfg.n_expert, NRr = cfg.n_ranges;
    std::vector<float> V((size_t) NL * NE);
    if (r2_in == 0.f && r2_out == 0.f) {
        for (int p = 0; p < NL * NE; ++p) V[p] = c_ms * (F[(size_t) p * NRr + 2] + w * F[(size_t) p * NRr + 3]);
    } else {   // candidates use r2_in, victims (resident) r2_out
        for (int p = 0; p < NL * NE; ++p) {
            const float r2 = res[p] ? r2_out : r2_in;
            V[p] = c_ms * ((F[(size_t) p * NRr + 2] + w * F[(size_t) p * NRr + 3]) + r2 * F[(size_t) p * NRr + 1]);
        }
    }

    if (pairing == M6Pairing::kCard)   // across the layers of a card
        return m6_select_card(V.data(), res, NL, NE, cards_in != nullptr ? *cards_in : m6_default_cards(NL), theta, budget);

    std::vector<M6Swap> swaps;
    const int cards[][2] = {{0, std::min(21, NL)}, {std::min(21, NL), NL}};   // as m6_default_cards
    for (auto& card : cards) {
        for (int l = card[0]; l < card[1]; ++l) {
            const float* Vl = &V[(size_t) l * NE]; const uint8_t* rl = res + (size_t) l * NE;
            std::vector<std::pair<float, int>> cand, vict;
            for (int e = 0; e < NE; ++e) { if (rl[e]) vict.emplace_back(Vl[e], e); else cand.emplace_back(Vl[e], e); }
            if (cand.empty() || vict.empty()) continue;
            std::stable_sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::stable_sort(vict.begin(), vict.end(), [](auto& a, auto& b) { return a.first < b.first; });
            int m = (int) std::min(cand.size(), vict.size());
            for (int i = 0; i < m; ++i) {
                float margin = cand[i].first - vict[i].first;
                if (margin <= theta) break;
                swaps.push_back({margin, l, cand[i].second, vict[i].second});
            }
        }
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const M6Swap& a, const M6Swap& b) { return a.margin > b.margin; });
    if ((int) swaps.size() > budget) swaps.resize(budget);
    return swaps;
}

}   // namespace strata::core
