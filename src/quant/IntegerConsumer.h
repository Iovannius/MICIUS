#pragma once
#include "WeightFormat.h"

namespace micius::quant {
// Private synchronous view. Codes/scales are prepared by the existing I1
// quantizer; sum32 is computed once per input and reused across output rows.
struct A8View {
    const int8_t* codes{};
    const double* scales{};
    const int32_t* sum32{};
    uint32_t cols{};
};
// No allocation, floating weight shadow, or weight requantization.
// Q4: group32 affine correction. Q6: two group16 scales per A8 block32.
// Caller owns validated immutable matrix storage and non-aliasing output.
bool MultiplyInteger(const Matrix&,const A8View&,float*) noexcept;
}
