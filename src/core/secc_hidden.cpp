// src/core/secc_hidden.cpp - the .hidden stream writer/reader (format: include/strata/core/secc_hidden.hpp).
#include "strata/core/secc_hidden.hpp"

#include <cmath>
#include <cstring>

namespace strata::core {

uint16_t secc_f32_to_f16(float v) {
    // round-to-nearest-even f32 -> f16, no F16C dependency (the commit-boundary pack runs on the host at
    // window rate; a few hundred thousand scalar conversions per second is nothing next to the window)
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000u);
    const int32_t e32 = (int32_t) ((bits >> 23) & 0xFF);
    const uint32_t m = bits & 0x7FFFFF;
    if (e32 == 0xFF) return (uint16_t) (sign | (m ? 0x7E00u : 0x7C00u));            // NaN / inf
    const int32_t e = e32 - 127 + 15;
    if (e < 1) {                                             // zero or subnormal in f16: round in denormal units
        const uint32_t mag = (uint32_t) std::llrint(std::ldexp(std::fabs(v), 24));   // FE_TONEAREST = ties to even;
        return (uint16_t) (sign | (uint16_t) mag);           // a carry to 1024 lands exactly on the smallest normal
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00);                                  // overflow to inf
    uint32_t keep = m >> 13;                                                          // drop the low 13 bits
    const uint32_t rem = m & 0x1FFF;                                                  // nearest, ties to even
    if (rem > 0x1000 || (rem == 0x1000 && (keep & 1))) {
        keep += 1;
        if (keep == 0x400) return (uint16_t) (sign | (uint16_t) ((e + 1) << 10));    // mantissa overflow: next exp
    }
    return (uint16_t) (sign | (uint16_t) ((uint32_t) e << 10) | (uint16_t) keep);
}

bool SeccHiddenSink::open(const std::string& path, int32_t n_layers, int32_t n_expert, int64_t d_model,
                          int64_t mtp_hidden, int32_t topk, std::string& err) {
    close();
    f_ = std::fopen(path.c_str(), "wb");
    if (f_ == nullptr) {
        err = "cannot open " + path + " for writing";
        return false;
    }
    n_layers_ = n_layers; n_expert_ = n_expert; d_model_ = d_model; mtp_hidden_ = mtp_hidden; topk_ = topk;
    const char magic[8] = {'S', 'E', 'C', 'C', 'H', 'I', 'D', '1'};
    const int32_t hdr[6] = {1, n_layers, n_expert, (int32_t) d_model, (int32_t) mtp_hidden, topk};
    if (std::fwrite(magic, 1, 8, f_) != 8 || std::fwrite(hdr, 4, 6, f_) != 6) {
        err = "cannot write the .hidden header to " + path;
        close();
        return false;
    }
    return true;
}

bool SeccHiddenSink::write_window(int64_t win, int32_t T, const float* final_h, const int32_t* row_tok,
                                  const uint8_t* accepted, const float* const* mtp_h, const uint16_t* top_id,
                                  const uint16_t* top_val) {
    if (f_ == nullptr || T <= 0) return false;
    // thread_local scratch: the fp16 pack runs at window rate on the decode thread; per-window vectors
    // malloc'd ~24 KB four times a window. Same bytes, no allocator traffic.
    static thread_local std::vector<uint16_t> f16;
    static thread_local std::vector<uint16_t> m;
    f16.resize((size_t) d_model_);
    for (int64_t i = 0; i < d_model_; ++i) f16[(size_t) i] = secc_f32_to_f16(final_h != nullptr ? final_h[i] : 0.0f);
    if (std::fwrite(&win, 8, 1, f_) != 1 || std::fwrite(&T, 4, 1, f_) != 1 ||
        std::fwrite(f16.data(), 2, (size_t) d_model_, f_) != (size_t) d_model_)
        return false;
    for (int32_t j = 0; j < T; ++j) {
        const uint8_t pres = mtp_h[j] != nullptr ? 1 : 0;
        if (std::fwrite(&row_tok[j], 4, 1, f_) != 1 || std::fwrite(&accepted[j], 1, 1, f_) != 1 ||
            std::fwrite(&pres, 1, 1, f_) != 1)
            return false;
        if (pres) {
            m.resize((size_t) mtp_hidden_);
            for (int64_t i = 0; i < mtp_hidden_; ++i) m[(size_t) i] = secc_f32_to_f16(mtp_h[j][i]);
            if (std::fwrite(m.data(), 2, (size_t) mtp_hidden_, f_) != (size_t) mtp_hidden_) return false;
        }
        const size_t n = (size_t) n_layers_ * topk_;
        if (top_id == nullptr || top_val == nullptr ||
            std::fwrite(top_id + (size_t) j * n, 2, n, f_) != n ||
            std::fwrite(top_val + (size_t) j * n, 2, n, f_) != n)
            return false;
    }
    std::fflush(f_);   // the trace must survive a crash mid-session (as the .windows sidecar does)
    ++windows_written;
    return true;
}

bool SeccHiddenReader::open(const std::string& path, std::string& err) {
    close();
    f_ = std::fopen(path.c_str(), "rb");
    if (f_ == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    char magic[8];
    int32_t hdr[6];
    if (std::fread(magic, 1, 8, f_) != 8 || std::memcmp(magic, "SECCHID1", 8) != 0) {
        err = path + ": not a SECC hidden stream";
        close();
        return false;
    }
    if (std::fread(hdr, 4, 6, f_) != 6 || hdr[0] != 1) {
        err = path + ": unsupported .hidden version";
        close();
        return false;
    }
    h_[0] = hdr[1]; h_[1] = hdr[2]; h_[2] = hdr[3]; h_[3] = hdr[4]; h_[4] = hdr[5];
    return true;
}

bool SeccHiddenReader::read(Window& w) {
    if (f_ == nullptr) return false;
    int64_t win;
    int32_t T;
    if (std::fread(&win, 8, 1, f_) != 1) return false;   // clean EOF
    if (std::fread(&T, 4, 1, f_) != 1 || T <= 0) return false;
    w = Window{};
    w.win = win; w.T = T;
    w.final_h.resize((size_t) d_model());
    if (std::fread(w.final_h.data(), 2, w.final_h.size(), f_) != w.final_h.size()) return false;
    const size_t n = (size_t) n_layers() * topk();
    for (int32_t j = 0; j < T; ++j) {
        int32_t tok; uint8_t acc, pres;
        if (std::fread(&tok, 4, 1, f_) != 1 || std::fread(&acc, 1, 1, f_) != 1 || std::fread(&pres, 1, 1, f_) != 1)
            return false;
        w.token.push_back(tok); w.accepted.push_back(acc); w.mtp_present.push_back(pres);
        if (pres) {
            const size_t o = w.mtp_h.size();
            w.mtp_h.resize(o + (size_t) mtp_hidden());
            if (std::fread(w.mtp_h.data() + o, 2, (size_t) mtp_hidden(), f_) != (size_t) mtp_hidden()) return false;
        }
        const size_t o = w.top_id.size();
        w.top_id.resize(o + n); w.top_val.resize(o + n);
        if (std::fread(w.top_id.data() + o, 2, n, f_) != n || std::fread(w.top_val.data() + o, 2, n, f_) != n)
            return false;
    }
    return true;
}

}   // namespace strata::core
