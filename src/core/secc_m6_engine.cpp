// src/core/secc_m6_engine.cpp - see include/strata/core/secc_m6_engine.hpp (the round log's format is documented there).
#include "strata/core/secc_m6_engine.hpp"

#include "strata/core/secc_hidden.hpp"   // secc_f32_to_f16: the round-to-nearest-even half the .hidden pack uses

#include <algorithm>
#include <cstdlib>

namespace strata::core {

void m6_hidden_to_f16(uint16_t* dst, const float* src, int n) {
    if (dst == nullptr || n <= 0) return;
    if (src == nullptr) {
        std::fill(dst, dst + n, (uint16_t) 0);
        return;
    }
    for (int i = 0; i < n; ++i) dst[i] = secc_f32_to_f16(src[i]);
}

// ---- the window's used set ------------------------------------------------------------------------------

void M6WindowCapture::init(int32_t n_layers, int32_t n_expert, int32_t max_rows, int32_t k) {
    if (n_layers <= 0 || n_expert <= 0) return;
    const int32_t P = n_layers * n_expert;
    if (P_ == P) {   // the same shape (a restart of the serve loop): keep what is already allocated
        n_layers_ = n_layers; n_expert_ = n_expert;
        return;
    }
    n_layers_ = n_layers; n_expert_ = n_expert; P_ = P;
    cnt_.assign((size_t) P, (uint16_t) 0);
    // a window routes at most rows*k ids per layer; that is the reservation, capped by the pair count itself
    const size_t cap = std::min((size_t) P, (size_t) std::max(1, max_rows) * (size_t) std::max(1, k) * (size_t) n_layers);
    touched_.reserve(cap);
    counts_.reserve(cap);
    hits_ = 0; layers_seen_ = 0;
}

void M6WindowCapture::begin() {
    // Clear only what the last window touched: the table is n_layers*n_expert wide (24 576 for a 48 x 512 grid) and a
    // window touches a few thousand of it, so this is O(touched), not O(P).  No allocation.
    for (const int32_t p : touched_) cnt_[p] = 0;
    touched_.clear();
    hits_ = 0; layers_seen_ = 0;
}

void M6WindowCapture::layer(int64_t layer, int64_t n_tok, int64_t k, const int32_t* ids) {
    if (P_ <= 0 || ids == nullptr || n_tok <= 0 || k <= 0) return;
    if (layer < 0 || layer >= n_layers_) return;   // a stray call must not poison another layer's pairs
    const int32_t base = (int32_t) layer * n_expert_;
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t* row = ids + t * k;
        for (int64_t j = 0; j < k; ++j) {
            const int32_t e = row[j];
            if (e < 0 || e >= n_expert_) continue;
            const int32_t p = base + e;
            if (cnt_[p] == 0) touched_.push_back(p);
            if (cnt_[p] < 255) ++cnt_[p];   // the trainer caps the counts at 255
            ++hits_;
        }
    }
    ++layers_seen_;
}

void M6WindowCapture::finish(const int32_t*& ids, int& n_ids, const uint8_t*& counts) {
    // ascending pair id, as in the training arrays
    std::sort(touched_.begin(), touched_.end());
    counts_.resize(touched_.size());
    for (size_t i = 0; i < touched_.size(); ++i) counts_[i] = (uint8_t) cnt_[touched_[i]];
    ids = touched_.empty() ? nullptr : touched_.data();
    n_ids = (int) touched_.size();
    counts = touched_.empty() ? nullptr : counts_.data();
}

// ---- new-request rule -----------------------------------------------------------------------------------

bool M6RequestTracker::update(int64_t win, int64_t pos, int keep) {
    const bool nr = !have_ || win != prev_win_ + 1 || std::llabs(pos - (prev_pos_ + prev_keep_)) > 1;
    prev_win_ = win; prev_pos_ = pos; prev_keep_ = keep; have_ = true;
    ++windows_;
    return nr;
}

// ---- the shadow/apply log ------------------------------------------------------------------------------

const char* m6_fallback_name(M6Fallback f) {
    switch (f) {
        case M6Fallback::kNone: return "none";
        case M6Fallback::kWarmup: return "warmup";
        case M6Fallback::kError: return "device-error";
        case M6Fallback::kNotLaunched: return "not-launched";
        case M6Fallback::kNotReady: return "not-ready";
    }
    return "unknown";
}

namespace {

template <class T>
bool put(std::FILE* f, const T& v) {
    return std::fwrite(&v, sizeof(T), 1, f) == 1;
}

bool put_i32(std::FILE* f, int32_t v) { return put(f, v); }
bool put_i64(std::FILE* f, int64_t v) { return put(f, v); }
bool put_f32(std::FILE* f, float v) { return put(f, v); }

}   // namespace

bool M6RoundLog::open(const std::string& path, M6Mode mode, int32_t n_layers, int32_t n_expert, int32_t budget,
                      float ctrl_w, float ctrl_theta, float ctrl_c, std::string& err) {
    close();
    f_ = std::fopen(path.c_str(), "wb");
    if (f_ == nullptr) { err = "cannot write " + path; return false; }
    const char magic[8] = {'S', 'E', 'C', 'C', 'M', '6', 'L', '1'};
    if (std::fwrite(magic, 1, 8, f_) != 8 ||
        !put_i32(f_, 1) || !put_i32(f_, (int32_t) mode) || !put_i32(f_, n_layers) || !put_i32(f_, n_expert) ||
        !put_i32(f_, budget) || !put_f32(f_, ctrl_w) || !put_f32(f_, ctrl_theta) || !put_f32(f_, ctrl_c)) {
        err = "cannot write the round-log header to " + path;
        close();
        return false;
    }
    rounds_written = 0;
    complained_ = false;
    return true;
}

void M6RoundLog::write_round(int64_t round, int64_t win, M6Mode mode, M6Fallback fallback, bool not_ready,
                             bool applied, const std::vector<M6SwapRec>& prod, const std::vector<M6SwapRec>& m6) {
    if (f_ == nullptr) return;
    bool ok = put_i64(f_, round) && put_i64(f_, win) && put_i32(f_, (int32_t) mode) &&
              put_i32(f_, (int32_t) fallback) &&
              put_i32(f_, (not_ready ? 1 : 0) | (applied ? 2 : 0)) &&
              put_i32(f_, (int32_t) prod.size()) && put_i32(f_, (int32_t) m6.size());
    for (const M6SwapRec& s : prod) ok = ok && put_i32(f_, s.layer) && put_i32(f_, s.in) && put_i32(f_, s.out);
    for (const M6SwapRec& s : m6)
        ok = ok && put_i32(f_, s.layer) && put_i32(f_, s.in) && put_i32(f_, s.out) && put_f32(f_, s.margin);
    if (ok && std::fflush(f_) != 0) ok = false;   // the round log must survive a crash mid-session
    if (!ok) {
        if (!complained_) {
            complained_ = true;
            std::fprintf(stderr, "strata serve: the M6 round log write failed at round %lld (turning it off)\n",
                         (long long) round);
        }
        close();
        return;
    }
    ++rounds_written;
}

bool M6LogitsLog::open(const std::string& path, std::string& err) {
    close();
    f_ = std::fopen(path.c_str(), "wb");
    if (f_ == nullptr) { err = "cannot write " + path; return false; }
    records_written = 0;
    complained_ = false;
    return true;
}

void M6LogitsLog::write(int64_t round, int64_t win, const float* logits, int32_t n_pairs, int32_t n_ranges) {
    if (f_ == nullptr || logits == nullptr || n_pairs <= 0 || n_ranges <= 0) return;
    bool ok = put_i64(f_, round) && put_i64(f_, win) && put_i32(f_, n_pairs) && put_i32(f_, n_ranges);
    const size_t n = (size_t) n_pairs * (size_t) n_ranges;
    ok = ok && std::fwrite(logits, sizeof(float), n, f_) == n;
    if (ok && std::fflush(f_) != 0) ok = false;
    if (!ok) {
        if (!complained_) {
            complained_ = true;
            std::fprintf(stderr, "strata serve: the M6 logits log write failed at round %lld (turning it off)\n",
                         (long long) round);
        }
        close();
        return;
    }
    ++records_written;
}

}   // namespace strata::core
