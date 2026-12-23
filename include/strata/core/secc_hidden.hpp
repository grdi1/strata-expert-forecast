// include/strata/core/secc_hidden.hpp - --dump-hidden: the `.hidden` sidecar of a --dump-routing trace, with the
// per-verify-row hidden states and router logits the expert forecaster (secc_m6.hpp) is trained on.
// Pure host code: the engine fills plain host buffers (mapped pinned, written by the verify/MTP graphs)
// and hands them here at the commit boundary; this module only packs and writes bytes.
//
// Layout (little-endian, byte-packed):
//   header: "SECCHID1" i32 version(=1) i32 n_layers i32 n_expert i32 d_model i32 mtp_hidden i32 topk
//   then one record per verify window, written AT COMMIT (the accepted flags are known only there):
//     i64 win                      - the same numbering as the .windows sidecar
//     i32 T                        - rows verified in this window
//     f16[d_model]                 - the target model's final hidden state of the LAST ACCEPTED row
//     for each row j in [0, T):
//       i32 token                  - the row's input token id (the draft token being verified; row 0 = bonus)
//       u8 accepted                - 1: the row is part of n_keep
//       u8 mtp_present             - 1: an MTP hidden state follows for this row
//       [f16[mtp_hidden]]          - the MTP hidden state that produced THIS row's draft token.  For
//                                    j >= 1 it is the MTP chain step j-1's final mixer output; for j == 0
//                                    there is no producing step: it is the PREVIOUS window's last accepted
//                                    final hidden, or absent (mtp_present = 0) in a request's first window.
//       [u16 expert_id, u16 logit(fp16 bits)] x topk   - this row's router logits at each layer, in layer
//                                    order 0..n_layers-1; the pairs are DESCENDING by logit (ties by id).
// Records are self-describing given the header; no padding anywhere.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

/// The capture buffers attached to the verifier and the drafter: --dump-hidden fills all of them, --secc-m6 alone only
/// h_final (and h_mtp for a model with draft input); a null pointer means "not captured".  All host pointers are
/// cudaHostAlloc'd mapped pinned memory: the recorded graph kernels write them across PCIe directly.
struct SeccHiddenCapture {
    int32_t max_rows = 0;        ///< window-row capacity (kVerifyMaxT)
    int32_t n_layers = 0, n_expert = 0, topk = 32;
    int64_t d_model = 0, mtp_hidden = 0;
    uint16_t* h_top_id = nullptr;     ///< [max_rows * n_layers * topk]   (row-major by window row)
    uint16_t* h_top_val = nullptr;    ///< same shape, fp16 bit patterns
    uint16_t* d_top_id = nullptr;     ///< ... the device aliases of the two mapped buffers (kernel args)
    uint16_t* d_top_val = nullptr;
    float* h_final = nullptr;         ///< [max_rows * d_model]  the verifier's final mixer output per row
    float* h_mtp = nullptr;           ///< [max_drafts * mtp_hidden] slot j = the MTP graph that produced draft j
                                      ///  (the round graph drafts from its row 0, so one hidden row per slot)
};

/// f32 -> IEEE 754 half bit pattern, round-to-nearest-even (host side; CUDA's __float2half for the kernel).
uint16_t secc_f32_to_f16(float v);

class SeccHiddenSink {
public:
    ~SeccHiddenSink() { close(); }
    bool open(const std::string& path, int32_t n_layers, int32_t n_expert, int64_t d_model, int64_t mtp_hidden,
              int32_t topk, std::string& err);
    void close() { if (f_ != nullptr) { std::fclose(f_); f_ = nullptr; } }
    bool ok() const { return f_ != nullptr; }
    /// Write one window record.  `final_h` (d_model floats, the last accepted row), `row_tok[T]`,
    /// `accepted[T]`; `mtp_h[j]` may be null (absent).  `top_id/top_val` are the capture buffer's arrays
    /// ([max_rows*n_layers*topk]); only rows [0,T) are written.
    bool write_window(int64_t win, int32_t T, const float* final_h, const int32_t* row_tok, const uint8_t* accepted,
                      const float* const* mtp_h, const uint16_t* top_id, const uint16_t* top_val);
    int64_t windows_written = 0;

private:
    std::FILE* f_ = nullptr;
    int32_t n_layers_ = 0, n_expert_ = 0, topk_ = 0;
    int64_t d_model_ = 0, mtp_hidden_ = 0;
};

/// A minimal reader, for the round-trip test and as a reference for other readers.
class SeccHiddenReader {
public:
    ~SeccHiddenReader() { close(); }
    void close() { if (f_ != nullptr) { std::fclose(f_); f_ = nullptr; } }
    bool open(const std::string& path, std::string& err);
    int32_t n_layers() const { return h_[0]; }
    int32_t n_expert() const { return h_[1]; }
    int64_t d_model() const { return h_[2]; }
    int64_t mtp_hidden() const { return h_[3]; }
    int32_t topk() const { return (int32_t) h_[4]; }
    struct Window {
        int64_t win = 0;
        int32_t T = 0;
        std::vector<uint16_t> final_h;                    // f16 bits, d_model
        std::vector<int32_t> token;                       // T
        std::vector<uint8_t> accepted, mtp_present;       // T
        std::vector<uint16_t> mtp_h;                      // sum(mtp_present)*mtp_hidden, f16 bits
        std::vector<uint16_t> top_id, top_val;            // T*n_layers*topk each
    };
    bool read(Window& w);   ///< false at EOF or on a malformed record

private:
    std::FILE* f_ = nullptr;
    int64_t h_[5] = {0, 0, 0, 0, 0};
};

}   // namespace strata::core
