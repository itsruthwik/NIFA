// golden.h - the golden model of the `dpe` block (dpe/rtl/nldpe.v, dpe/spec/xbar.md): the values of a pass (§4) and the
// timing of its events (§5). The testbench compares the RTL against it; nothing else uses it. Integer arithmetic only.
//
// Values: the exact MAC in int64 then int32, the four ACAM forms, trunc8 (clamp to int32, keep the low byte), the extent
// (rows >= RU read as zero, columns >= CU drain as zero). Modes 0..3 = nl_dpe_control[1:0].
// Timing: one burst of P planes; a plane fires the cycle after it arrives; the ACAM fires the cycle after the MSB plane;
// the drain's P planes follow; the next burst may start the cycle after the ACAM.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace golden {

using Words = std::vector<uint32_t>;                  // a bit vector, 32 bits per word, bit 0 first

enum Mode { REGULAR, ACTIVATION, EXP, LOG };
constexpr const char* MODE_NAMES[4] = {"REGULAR", "ACTIVATION", "EXP", "LOG"};

inline uint8_t trunc8(int64_t z) {
    return uint8_t(std::min<int64_t>(std::max<int64_t>(z, INT32_MIN), INT32_MAX) & 0xFF);
}

inline uint8_t acam(int32_t y, int mode) {
    int64_t v = y;
    switch (mode) {
        case REGULAR:    return trunc8(v);
        case ACTIVATION: return trunc8(std::max<int64_t>(v, 0));
        case EXP:        return trunc8(1 + v + v * v / 2);     // v*v >= 0: the division floors; int64 holds it
        default:         return trunc8(v - 1);
    }
}

// The output byte of every column for weights W [R*C, row-major] and inputs x [R] (P-bit signed): columns >= CU are 0.
inline std::vector<uint8_t> passBytes(const std::vector<int>& W, const std::vector<int>& x, int R, int C, int RU, int CU,
                                      int mode) {
    std::vector<uint8_t> bytes(C, 0);
    for (int c = 0; c < CU; c++) {
        int64_t y = 0;
        for (int r = 0; r < RU; r++) y += int64_t(W[r * C + c]) * x[r];
        bytes[c] = acam(int32_t(y), mode);
    }
    return bytes;
}

// Drain plane b: bit c is bit b of output byte c (only the low P bits drain).
inline Words drainPlane(const std::vector<uint8_t>& bytes, int b) {
    Words plane((bytes.size() + 31) / 32, 0);
    for (size_t c = 0; c < bytes.size(); c++) plane[c / 32] |= uint32_t((bytes[c] >> b) & 1) << (c % 32);
    return plane;
}

// ---------------------------------------------------------------------------------------------------------------------
constexpr int FIRE_LAT = 1;    // a plane fires the cycle after it arrives
constexpr int ACAM_LAT = 1;    // the ACAM fires the cycle after the MSB plane
constexpr int DRAIN_LAT = 1;   // the first drain plane leaves the cycle after the ACAM
constexpr int RDY_LAT = 1;     // MSB_SA_Ready rises the cycle after the ACAM

struct Events {
    int load_start, load_end, compute_start, msb_fire, acam_done, drain_start, drain_end;
    int busy, ready, shift_add_done, dpe_done;       // MSB_SA_Ready's fall and rise, the two status pulses
};

struct EventName { const char* name; int Events::*cycle; };
constexpr EventName EVENTS[] = {
    {"load_start", &Events::load_start}, {"load_end", &Events::load_end}, {"compute_start", &Events::compute_start},
    {"msb_fire", &Events::msb_fire}, {"acam_done", &Events::acam_done}, {"drain_start", &Events::drain_start},
    {"drain_end", &Events::drain_end}, {"busy", &Events::busy}, {"ready", &Events::ready},
    {"shift_add_done", &Events::shift_add_done}, {"dpe_done", &Events::dpe_done}};
constexpr int NUM_EVENTS = sizeof(EVENTS) / sizeof(EVENTS[0]);

// The crossbar's state between passes: when the next burst may start and when the output register is free (0 at first).
struct Crossbar { int ready_at = 0, out_free = 0; };

// One pass offered at t_ready: its events, and the crossbar's state after it.
inline Events passEvents(int t_ready, Crossbar& xb, int P) {
    Events e;
    e.load_start = std::max(t_ready, xb.ready_at);
    e.load_end = e.load_start + P - 1;
    e.compute_start = e.load_start + FIRE_LAT;
    e.msb_fire = e.compute_start + P - 1;
    e.acam_done = std::max(e.msb_fire + ACAM_LAT, xb.out_free);   // never binds under the burst rule (spec §4)
    e.drain_start = e.acam_done + DRAIN_LAT;
    e.drain_end = e.acam_done + P;
    e.busy = e.load_start + P;
    e.ready = e.acam_done + RDY_LAT;
    e.shift_add_done = e.msb_fire + 1;
    e.dpe_done = e.drain_end + 1;
    xb.ready_at = e.ready;
    xb.out_free = e.drain_end + 1;
    return e;
}

}  // namespace golden
