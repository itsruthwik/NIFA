// golden.h - the golden model of `dpe` (dpe/spec/xbar.md): the output of a pass (§4).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace golden {

enum Mode { REGULAR, ACTIVATION, EXP, LOG };

// The ACAM: the mode's form of y, clamped to int32, low byte.
inline uint8_t acam(int64_t y, int mode) {
    int64_t z = mode == REGULAR    ? y
              : mode == ACTIVATION ? std::max<int64_t>(y, 0)
              : mode == EXP        ? 1 + y + y * y / 2
                                   : y - 1;
    return uint8_t(std::clamp<int64_t>(z, INT32_MIN, INT32_MAX));
}

// One pass: weights W [R*C, row-major], inputs x [R]; the low P bits of each column's byte, 0 for columns >= cu.
inline std::vector<uint8_t> pass(const std::vector<int>& W, const std::vector<int>& x, int C, int P, int ru, int cu,
                                 int mode) {
    std::vector<uint8_t> out(C, 0);
    for (int c = 0; c < cu; c++) {
        int64_t y = 0;
        for (int r = 0; r < ru; r++) y += int64_t(W[r * C + c]) * x[r];
        out[c] = acam(y, mode) & ((1 << P) - 1);
    }
    return out;
}

}  // namespace golden
