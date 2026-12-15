// tb_dpe.cpp - Verilator testbench of dpe/rtl/nldpe.v (spec: dpe/spec/xbar.md).
//
//   Vdpe MODE PASSES SEED      MODE = REGULAR | ACTIVATION | EXP | LOG
//
// Size and extent are compile time (TB_R, TB_C, TB_P, TB_RU, TB_CU from the Makefile). Random weights and inputs
// (pass 0 at the extremes, pass 1 all zero), random gaps between passes, some back to back. Each pass starts at the
// expected start cycle; every cycle the outputs MSB_SA_Ready, reg_full, data_out, shift_add_done and dpe_done are
// compared with the expected values. At the end the RTL's error flag must be clear.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "Vdpe.h"
#include "Vdpe___024root.h"

constexpr int R = TB_R, C = TB_C, P = TB_P, RU = TB_RU, CU = TB_CU;
using Bits = std::vector<uint32_t>;   // a port value, 32 bits per word

// Write and read ports of any width (Verilator: an integer up to 64 bits, an array of 32-bit words above).
template <class T> void put(T& port, const Bits& v) {
    if constexpr (std::is_integral_v<T>) port = T(v[0] | (v.size() > 1 ? uint64_t(v[1]) << 32 : 0));
    else for (size_t i = 0; i < v.size(); i++) port[i] = v[i];
}
template <class T> Bits get(const T& port, int n) {
    Bits v((n + 31) / 32);
    for (size_t i = 0; i < v.size(); i++) {
        if constexpr (std::is_integral_v<T>) v[i] = uint32_t(uint64_t(port) >> (32 * i));
        else v[i] = port[i];
    }
    return v;
}

// Bit b of every element, as a word of n bits.
Bits plane(const std::vector<int>& x, int b) {
    Bits v((x.size() + 31) / 32, 0);
    for (size_t i = 0; i < x.size(); i++) v[i / 32] |= uint32_t((x[i] >> b) & 1) << (i % 32);
    return v;
}

// Expected output of one pass (spec §4): per column, the ACAM form of the dot product, clamped to int32, low P bits;
// 0 for columns >= CU.
std::vector<int> expected(const std::vector<int>& W, const std::vector<int>& x, int mode) {
    std::vector<int> out(C, 0);
    for (int c = 0; c < CU; c++) {
        int64_t y = 0;
        for (int r = 0; r < RU; r++) y += int64_t(W[r * C + c]) * x[r];
        int64_t z = mode == 0 ? y                       // REGULAR
                  : mode == 1 ? std::max<int64_t>(y, 0) // ACTIVATION
                  : mode == 2 ? 1 + y + y * y / 2       // EXP
                              : y - 1;                  // LOG
        out[c] = int(std::clamp<int64_t>(z, INT32_MIN, INT32_MAX) & ((1 << P) - 1));
    }
    return out;
}

uint64_t rngState;
int rnd(int lo, int hi) {   // splitmix64, inclusive range
    uint64_t z = (rngState += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return lo + int((z ^ (z >> 31)) % uint64_t(hi - lo + 1));
}

int main(int argc, char** argv) {
    const char* modes[] = {"REGULAR", "ACTIVATION", "EXP", "LOG"};
    int mode = -1;
    for (int i = 0; i < 4 && argc > 1; i++) if (!std::strcmp(argv[1], modes[i])) mode = i;
    if (mode < 0 || argc < 4) { std::fprintf(stderr, "usage: Vdpe MODE PASSES SEED\n"); return 2; }
    const int M = std::atoi(argv[2]);
    rngState = std::strtoull(argv[3], nullptr, 10) * 4 + mode;

    // Stimulus.
    const int lo = -(1 << (P - 1)), hi = (1 << (P - 1)) - 1;
    std::vector<int> W(R * C);
    for (int& w : W) w = rnd(lo, hi);
    for (int c = 0; c < C; c++) W[c] = lo;                          // row 0 at the minimum
    std::vector<std::vector<int>> X(M, std::vector<int>(R));
    for (auto& x : X) for (int& v : x) v = rnd(lo, hi);
    for (int r = 0; r < R; r++) X[0][r] = (r % 2) ? hi : lo;        // pass 0 at the extremes
    if (M > 1) std::fill(X[1].begin(), X[1].end(), 0);              // pass 1 all zero

    // Expected: each pass's start cycle, and the outputs in every cycle.
    std::vector<int> start(M);
    for (int m = 0, offer = 0, ready = 0; m < M; m++) {
        int gap = rnd(0, 99);
        offer += gap < 40 ? 0 : gap < 85 ? rnd(1, P + 4) : rnd(P + 5, 60);
        start[m] = std::max(offer, ready);
        ready = start[m] + P + 2;                                   // earliest next burst
    }
    const int T = start[M - 1] + 2 * P + 6;
    std::vector<char> ready(T, 1), full(T, 0), sad(T, 0), done(T, 0);
    std::vector<Bits> out(T, Bits((C + 31) / 32, 0));
    for (int m = 0; m < M; m++) {
        const int s = start[m];                                     // plane 0 on data_in (spec §5.3)
        ready[s + P] = ready[s + P + 1] = 0;                        // MSB_SA_Ready low at the MSB fire and the ACAM
        sad[s + P + 1] = 1;                                         // shift_add_done in the ACAM cycle
        done[s + 2 * P + 2] = 1;                                    // dpe_done after the last output plane
        const std::vector<int> y = expected(W, X[m], mode);
        for (int b = 0; b < P; b++) {                               // output plane b at P + 2 + b
            full[s + P + 2 + b] = 1;
            out[s + P + 2 + b] = plane(y, b);
        }
    }

    // Reset, then load the weights and mode through the hierarchy.
    auto ctx = std::make_unique<VerilatedContext>();
    ctx->commandArgs(argc, argv);
    auto top = std::make_unique<Vdpe>(ctx.get());
    auto tick = [&] { top->clk = 1; top->eval(); top->clk = 0; top->eval(); };
    top->reset = 1;
    top->eval();
    for (int i = 0; i < 3; i++) tick();
    top->reset = 0;
    if (ctx->gotFinish()) { std::printf("FAIL: the block rejected its parameters\n"); return 1; }
    for (int k = 0; k < R * C; k++) top->rootp->dpe__DOT__weights[k] = W[k] & ((1 << P) - 1);
    top->rootp->dpe__DOT__mode_q = mode;

    // Run: drive each burst at its expected start; compare the outputs every cycle (cycle 0 = first after reset).
    int errors = 0, m = 0, b = -1;
    auto check = [&](int t, const char* name, uint64_t got, uint64_t want) {
        if (got != want && errors++ < 10) std::printf("  cycle %d %s: rtl %llu, expected %llu\n", t, name,
                                                      (unsigned long long)got, (unsigned long long)want);
    };
    for (int t = 0; t < T; t++) {
        top->w_buf_en = 0;
        put(top->data_in, Bits((R + 31) / 32, 0));
        if (b < 0 && m < M && t == start[m]) b = 0;
        if (b >= 0) {
            top->w_buf_en = 1;
            put(top->data_in, plane(X[m], b));
            if (++b == P) { b = -1; m++; }
        }
        top->eval();
        check(t, "MSB_SA_Ready", top->MSB_SA_Ready, ready[t]);
        check(t, "reg_full", top->reg_full, full[t]);
        check(t, "shift_add_done", top->shift_add_done, sad[t]);
        check(t, "dpe_done", top->dpe_done, done[t]);
        if (get(top->data_out, C) != out[t] && errors++ < 10) std::printf("  cycle %d data_out differs\n", t);
        tick();
    }
    if (top->rootp->dpe__DOT__err) { errors++; std::printf("  error flag set\n"); }
    top->final();
    std::printf("%s %dx%d P=%d rows %d cols %d %s: %d passes, %d cycles\n", errors ? "FAIL" : "PASS", R, C, P, RU, CU,
                modes[mode], M, T);
    return errors ? 1 : 0;
}
