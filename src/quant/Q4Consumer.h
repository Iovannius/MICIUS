#pragma once
#include <cstdint>
namespace micius::quant::detail {
// Internal only. Caller checks pointers, finite input, block-aligned columns.
// Consumes only a multiple of four rows. Original scalar code handles the tail.
bool Q4Rows4(const uint8_t* weights,uint32_t rows,uint32_t cols,
             const float* input,float* output) noexcept;
}
