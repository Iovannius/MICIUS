#pragma once
#include <immintrin.h>

namespace micius::integer {
// Shared I13 primitive. a in [-127,127], w in [-128,127].
// abs(-128) is unsigned 128; each pair is <= 2*128*127=32512.
// The order of abs/sign operands is part of the overflow proof.
inline __m256i DotPartials(__m256i a,__m256i w) noexcept {
    const auto pair=_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(a,w));
    return _mm256_madd_epi16(pair,_mm256_set1_epi16(1));
}
}
