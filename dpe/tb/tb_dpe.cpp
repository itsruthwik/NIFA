// tb_dpe.cpp - the testbench of the `dpe` behavior model (dpe/rtl/nldpe.v, dpe/spec/xbar.md) under Verilator. The block's
// size is compile time (TB_R, TB_C, TB_P, TB_RU, TB_CU, set by the Makefile); the mode, the passes and the seed are
// arguments. golden.h is the reference: every event and every drained plane is compared with it in the cycle it happens.
//
//   tb_dpe --name N --out PREFIX --mode REGULAR|ACTIVATION|EXP|LOG --offers fixed|random [--passes M] [--seed S]
//          [+verilator+rand+reset+2 +verilator+seed+K]
//
// The producer: pass m is offered at cycle offer_m; its burst starts at the first cycle >= offer_m with MSB_SA_Ready high
// and no burst in progress: P plane words, one per cycle, under w_buf_en (plane b = bit b of every input). Cycle 0 is the
// first one after reset. Weights and mode are preloaded through the hierarchy (the names are frozen, nldpe.v header).
// Besides the verdict (stdout, exit code) the bench writes PREFIX.trace (what the RTL did, one `EV cycle pass event` or
// `OUT pass plane hex` line each), PREFIX.expect (the same lines from the golden), PREFIX.stim (the stimulus) and
// PREFIX.cov (coverage), for debugging.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <type_traits>

#include "Vdpe.h"
#include "Vdpe___024root.h"
#include "golden.h"

using golden::Words;
constexpr int R = TB_R, C = TB_C, P = TB_P, RU = TB_RU, CU = TB_CU;
constexpr int FIXED_PASSES = 6;
constexpr int FIXED_OFFERS[FIXED_PASSES] = {0, 0, 0, 37, 38, 120};   // three back to back, one late, one early (waits), one long after

// ---- ports of any width: a bit vector as 32-bit words -------------------------------------------------------------------
template <class T> void put(T& port, const Words& w) {
    if constexpr (std::is_integral_v<T>) {
        uint64_t v = 0;
        for (size_t i = 0; i < w.size() && i < 2; i++) v |= uint64_t(w[i]) << (32 * i);
        port = T(v);
    } else {
        for (size_t i = 0; i < w.size(); i++) port[i] = w[i];
    }
}

template <class T> Words get(const T& port, int bits) {
    Words w((bits + 31) / 32);
    for (size_t i = 0; i < w.size(); i++) {
        if constexpr (std::is_integral_v<T>) w[i] = uint32_t(uint64_t(port) >> (32 * i));
        else w[i] = port[i];
    }
    return w;
}

std::string hex(const Words& w, int bits) {
    std::string s;
    for (int d = (bits + 3) / 4 - 1; d >= 0; d--) s += "0123456789abcdef"[(w[d / 8] >> (4 * (d % 8))) & 0xF];
    return s;
}

// ---- stimulus: seeded, int8-style extremes in pass 0 and row 0, an all-zero pass 1, random offers on request -----------
struct Rng {
    uint64_t s;
    uint64_t next() {                                  // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int range(int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); }   // inclusive
};

struct Stimulus {
    std::vector<int> W;                                // [R*C], row-major
    std::vector<std::vector<int>> X;                   // [M][R]
    std::vector<int> offers;                           // [M]
};

Stimulus makeStimulus(uint64_t seed, int mode, bool randomOffers, int M) {
    Rng rng{seed * 4 + mode};
    const int lo = -(1 << (P - 1)), hi = (1 << (P - 1)) - 1;
    Stimulus st;
    st.W.resize(R * C);
    for (int& w : st.W) w = rng.range(lo, hi);
    for (int c = 0; c < C; c++) st.W[c] = lo;          // row 0 at the minimum
    st.W[1 * C + 0] = hi;
    st.W[2 * C + 1] = 0;
    st.X.assign(M, std::vector<int>(R));
    for (auto& x : st.X) for (int& v : x) v = rng.range(lo, hi);
    for (int r = 0; r < R; r++) st.X[0][r] = (r % 2) ? hi : lo;
    std::fill(st.X[1].begin(), st.X[1].end(), 0);
    int t = 0;
    for (int m = 0; m < M; m++) {
        if (!randomOffers) { st.offers.push_back(FIXED_OFFERS[m]); continue; }
        int pick = rng.range(0, 99);                   // mostly back to back or just short of it, now and then a long wait
        t += pick < 40 ? 0 : pick < 85 ? rng.range(1, P + 4) : rng.range(P + 5, 60);
        st.offers.push_back(t);
    }
    return st;
}

// ---- the checker -------------------------------------------------------------------------------------------------------
struct Checker {
    std::vector<golden::Events> want;                  // per pass
    std::vector<std::vector<Words>> wantPlanes;        // per pass, per plane
    std::ofstream trace;
    int seen[golden::NUM_EVENTS] = {};                 // events observed so far, by kind: the next one belongs to this pass
    int drainPass = 0, drainPlane = 0, errors = 0;

    void complain(const std::string& msg) { if (errors++ < 20) std::printf("  %s\n", msg.c_str()); }
    void event(int cycle, int kind) {
        const golden::EventName& e = golden::EVENTS[kind];
        int m = seen[kind]++;
        trace << "EV " << cycle << ' ' << m << ' ' << e.name << '\n';
        if (m >= int(want.size())) complain(std::string("stray ") + e.name + " at cycle " + std::to_string(cycle));
        else if (cycle != want[m].*e.cycle)
            complain("pass " + std::to_string(m) + " " + e.name + ": rtl cycle " + std::to_string(cycle) + ", golden " +
                     std::to_string(want[m].*e.cycle));
    }
    void plane(const Words& got) {
        trace << "OUT " << drainPass << ' ' << drainPlane << ' ' << hex(got, C) << '\n';
        if (drainPass >= int(want.size())) { complain("stray drain plane"); return; }
        const Words& w = wantPlanes[drainPass][drainPlane];
        if (got != w)
            complain("pass " + std::to_string(drainPass) + " plane " + std::to_string(drainPlane) + ": rtl " +
                     hex(got, C) + ", golden " + hex(w, C));
    }
};

std::string argOf(int argc, char** argv, const char* key, const char* dflt = nullptr) {
    for (int i = 1; i + 1 < argc; i++) if (!std::strcmp(argv[i], key)) return argv[i + 1];
    if (!dflt) { std::fprintf(stderr, "tb_dpe: %s required\n", key); std::exit(2); }
    return dflt;
}

int main(int argc, char** argv) {
    const std::string name = argOf(argc, argv, "--name"), out = argOf(argc, argv, "--out");
    const std::string modeName = argOf(argc, argv, "--mode");
    const bool randomOffers = argOf(argc, argv, "--offers") == "random";
    const uint64_t seed = std::stoull(argOf(argc, argv, "--seed", "1"));
    const int M = randomOffers ? std::stoi(argOf(argc, argv, "--passes", "100")) : FIXED_PASSES;
    int mode = -1;
    for (int i = 0; i < 4; i++) if (modeName == golden::MODE_NAMES[i]) mode = i;
    if (mode < 0 || M < 2) { std::fprintf(stderr, "tb_dpe: bad --mode or --passes\n"); return 2; }

    // the golden: stimulus, then each pass's events and drain planes
    Stimulus st = makeStimulus(seed, mode, randomOffers, M);
    Checker chk;
    golden::Crossbar xb;
    for (int m = 0; m < M; m++) {
        chk.want.push_back(golden::passEvents(st.offers[m], xb, P));
        std::vector<int> x(st.X[m]);
        auto bytes = golden::passBytes(st.W, x, R, C, RU, CU, mode);
        for (auto& b : bytes) b &= (1 << P) - 1;       // only the low P bits drain
        chk.wantPlanes.emplace_back();
        for (int b = 0; b < P; b++) chk.wantPlanes.back().push_back(golden::drainPlane(bytes, b));
    }
    const int tmax = 3 * chk.want.back().dpe_done + 100;   // the watchdog
    {
        std::ofstream exp(out + ".expect"), stim(out + ".stim");
        stim << R << ' ' << C << ' ' << P << ' ' << RU << ' ' << CU << ' ' << mode << ' ' << M << '\n';
        for (int o : st.offers) stim << o << ' ';
        stim << '\n';
        for (int w : st.W) stim << w << ' ';
        stim << '\n';
        for (auto& x : st.X) { for (int v : x) stim << v << ' '; stim << '\n'; }
        for (int m = 0; m < M; m++) {
            for (auto& e : golden::EVENTS) exp << "EV " << chk.want[m].*e.cycle << ' ' << m << ' ' << e.name << '\n';
            for (int b = 0; b < P; b++) exp << "OUT " << m << ' ' << b << ' ' << hex(chk.wantPlanes[m][b], C) << '\n';
        }
    }

    // the planes of every pass, as the burst drives them
    std::vector<std::vector<Words>> planes(M);
    for (int m = 0; m < M; m++)
        for (int b = 0; b < P; b++) {
            Words w((R + 31) / 32, 0);
            for (int r = 0; r < R; r++) w[r / 32] |= uint32_t((st.X[m][r] >> b) & 1) << (r % 32);
            planes[m].push_back(w);
        }

    auto ctx = std::make_unique<VerilatedContext>();
    ctx->commandArgs(argc, argv);
    auto top = std::make_unique<Vdpe>(ctx.get());
    auto tick = [&] { top->clk = 1; top->eval(); top->clk = 0; top->eval(); };
    top->clk = 0; top->reset = 1; top->nl_dpe_control = 0; top->shift_add_control = 0; top->shift_add_bypass = 0;
    top->load_output_reg = 0; top->load_input_reg = 0; top->w_buf_en = 0;
    put(top->data_in, Words((R + 31) / 32, 0));
    top->eval();
    for (int i = 0; i < 3; i++) tick();
    top->reset = 0;
    for (int k = 0; k < R * C; k++) top->rootp->dpe__DOT__weights[k] = st.W[k] & ((1 << P) - 1);
    top->rootp->dpe__DOT__mode_q = mode;
    top->eval();
    if (ctx->gotFinish()) { std::printf("FAIL %s: the block rejected its extent\n", name.c_str()); return 1; }

    chk.trace.open(out + ".trace");
    namespace g = golden;
    enum { LOAD_START, LOAD_END, COMPUTE_START, MSB_FIRE, ACAM_DONE, DRAIN_START, DRAIN_END, BUSY, READY, SHIFT_ADD_DONE,
           DPE_DONE };
    static_assert(g::NUM_EVENTS == DPE_DONE + 1, "event order");
    bool readyPrev = true, fullPrev = false;
    int sent = 0, plane = -1, tc = 0, extra = 3;       // the pass being sent and its plane (-1: none)
    while (tc < tmax && extra > 0) {
        // -- what the block shows in this cycle (just after the edge) --
        auto* v = top->rootp;
        if (v->dpe__DOT__fire_v && v->dpe__DOT__fire_b == 0) chk.event(tc, COMPUTE_START);
        if (v->dpe__DOT__fire_v && v->dpe__DOT__fire_b == P - 1) chk.event(tc, MSB_FIRE);
        if (v->dpe__DOT__acam_fire) chk.event(tc, ACAM_DONE);
        if (top->reg_full) {
            if (!fullPrev) chk.event(tc, DRAIN_START);
            chk.plane(get(top->data_out, C));
            if (++chk.drainPlane == P) { chk.event(tc, DRAIN_END); chk.drainPass++; chk.drainPlane = 0; }
        }
        fullPrev = top->reg_full;
        if (!top->MSB_SA_Ready && readyPrev) chk.event(tc, BUSY);
        if (top->MSB_SA_Ready && !readyPrev) chk.event(tc, READY);
        readyPrev = top->MSB_SA_Ready;
        if (top->shift_add_done) chk.event(tc, SHIFT_ADD_DONE);
        if (top->dpe_done) chk.event(tc, DPE_DONE);
        if (chk.seen[DPE_DONE] >= M) extra--;          // a late stray event would still be seen
        // -- the producer --
        top->w_buf_en = 0;
        put(top->data_in, Words((R + 31) / 32, 0));
        if (plane < 0 && sent < M && tc >= st.offers[sent] && top->MSB_SA_Ready) { chk.event(tc, LOAD_START); plane = 0; }
        if (plane >= 0) {
            top->w_buf_en = 1;
            put(top->data_in, planes[sent][plane]);
            if (plane == P - 1) { chk.event(tc, LOAD_END); plane = -1; sent++; }
            else plane++;
        }
        tick();
        tc++;
    }
    for (int k = 0; k < g::NUM_EVENTS; k++)
        if (chk.seen[k] < M) chk.complain(std::string(g::EVENTS[k].name) + " seen " + std::to_string(chk.seen[k]) + " of " + std::to_string(M) + " times");
    if (top->rootp->dpe__DOT__err) chk.complain("err flag set");
    if (tc >= tmax) chk.complain("watchdog at cycle " + std::to_string(tc));
    ctx->coveragep()->write((out + ".cov").c_str());
    top->final();
    std::printf("%s %s (%d passes, %d cycles)\n", chk.errors ? "FAIL" : "PASS", name.c_str(), M, tc);
    return chk.errors ? 1 : 0;
}
