// src/core/secc_trace.cpp - see include/strata/core/secc_trace.hpp.
#include "strata/core/secc_trace.hpp"

#include <cstdlib>

namespace strata::core {

bool secc_sidecar_write_header(std::FILE* f, int spec_max, int n_layers) {
    if (f == nullptr) return false;
    const char magic[8] = {'S', 'E', 'C', 'C', 'W', 'I', 'D', 'X'};
    const int32_t ver = 1, smax = spec_max, nl = n_layers;
    return std::fwrite(magic, 1, sizeof magic, f) == 8 &&
           std::fwrite(&ver, sizeof ver, 1, f) == 1 &&
           std::fwrite(&smax, sizeof smax, 1, f) == 1 &&
           std::fwrite(&nl, sizeof nl, 1, f) == 1;
}

void secc_sidecar_write_window(std::FILE* f, const SeccWindowInfo& w) {
    if (f == nullptr || w.T <= 0) return;
    const int32_t T = w.T, keep = w.n_keep, nd = w.n_drafts;
    std::fwrite(&w.win, sizeof w.win, 1, f);
    std::fwrite(&w.pos, sizeof w.pos, 1, f);
    std::fwrite(&T, sizeof T, 1, f);
    std::fwrite(&keep, sizeof keep, 1, f);
    std::fwrite(&w.t_open_us, sizeof w.t_open_us, 1, f);
    std::fwrite(&w.t_commit_us, sizeof w.t_commit_us, 1, f);
    if (w.row_in != nullptr) std::fwrite(w.row_in, sizeof(int32_t), (size_t) T, f);
    if (w.row_out != nullptr) std::fwrite(w.row_out, sizeof(int32_t), (size_t) T, f);
    if (nd > 0 && w.drafts != nullptr) std::fwrite(w.drafts, sizeof(int32_t), (size_t) nd, f);
    if (nd > 0 && w.dprobs != nullptr) std::fwrite(w.dprobs, sizeof(float), (size_t) nd, f);
}

bool secc_prof_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SECC_PROF"); return v != nullptr && v[0] == '1'; }();
    return on;
}

SeccProf& secc_prof() {
    static SeccProf p;
    return p;
}

void SeccProf::emit(std::FILE* out) const {
    auto mean = [](int64_t us, int64_t n) { return n > 0 ? (double) us / (double) n : 0.0; };
    if (sidecar_n > 0 || hidrec_n > 0)
        std::fprintf(out, "strata serve: secc prof: sidecar_win=%lld sidecar_us=%lld (%.0f us/win) hidrec_win=%lld "
                          "hidrec_us=%lld (%.0f us/win)\n",
                     (long long) sidecar_n, (long long) sidecar_us, mean(sidecar_us, sidecar_n),
                     (long long) hidrec_n, (long long) hidrec_us, mean(hidrec_us, hidrec_n));
    if (m6_upd_n > 0 || m6_fc_n > 0 || m6_ctl_n > 0)
        std::fprintf(out, "strata serve: secc prof m6: upd_win=%lld upd_us=%lld (%.0f us/win) fc_round=%lld fc_us=%lld "
                          "(%.0f us/round) ctl_round=%lld ctl_us=%lld (%.0f us/round)\n",
                     (long long) m6_upd_n, (long long) m6_upd_us, mean(m6_upd_us, m6_upd_n),
                     (long long) m6_fc_n, (long long) m6_fc_us, mean(m6_fc_us, m6_fc_n),
                     (long long) m6_ctl_n, (long long) m6_ctl_us, mean(m6_ctl_us, m6_ctl_n));
}

}   // namespace strata::core
