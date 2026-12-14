#include "Q4Consumer.h"
#include "app/MiciusTensorCodec.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <limits>

namespace micius::quant::detail {
static float Half(const uint8_t* p) noexcept {
    uint16_t bits;std::memcpy(&bits,p,2);
    return MiciusTensorCodec::DecodeFloat16(bits);
}
static int Scale(const uint8_t* s,unsigned g) noexcept {
    return g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
}
static int Minimum(const uint8_t* s,unsigned g) noexcept {
    return g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
}
template<int Shift>
static inline __m256d Column(__m256d sums,__m128i codes,__m128 ds,__m128 ms,float x) noexcept {
    const auto q=_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(codes,Shift)));
    // Match the two F32 roundings of the frozen dequantizer exactly.
    const auto weights=_mm_sub_ps(_mm_mul_ps(ds,q),ms);
    const auto product=_mm256_mul_pd(_mm256_cvtps_pd(weights),_mm256_set1_pd(double(x)));
    // One lane per output row: no horizontal reduction or reassociation.
    return _mm256_add_pd(sums,product);
}
static inline __m256d FourColumns(__m256d sum,__m128i q,__m128 ds,__m128 ms,const float* x) noexcept {
    sum=Column<0>(sum,q,ds,ms,x[0]);sum=Column<4>(sum,q,ds,ms,x[1]);
    sum=Column<8>(sum,q,ds,ms,x[2]);return Column<12>(sum,q,ds,ms,x[3]);
}
bool Q4Rows4(const uint8_t* weights,uint32_t rows,uint32_t cols,const float* x,float* y) noexcept {
    const size_t rb=size_t(cols/256)*144;
    for(uint32_t row=0;row<rows;row+=4) {
        __m256d sum=_mm256_setzero_pd();
        for(uint32_t col=0;col<cols;col+=256) {
            const auto* p0=weights+size_t(row)*rb+size_t(col/256)*144;
            const uint8_t* p[4]={p0,p0+rb,p0+2*rb,p0+3*rb};
            float d[4],dm[4];
            for(unsigned k=0;k<4;++k){d[k]=Half(p[k]);dm[k]=Half(p[k]+2);}
            for(unsigned g=0;g<8;++g) {
                float scales[4],mins[4];
                for(unsigned k=0;k<4;++k){scales[k]=d[k]*Scale(p[k]+4,g);mins[k]=dm[k]*Minimum(p[k]+4,g);}
                const auto ds=_mm_loadu_ps(scales),ms=_mm_loadu_ps(mins);
                for(unsigned start=0;start<32;start+=16) {
                    __m128i q[4];
                    for(unsigned k=0;k<4;++k){
                        q[k]=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p[k]+16+(g/2)*32+start));
                        if(g&1)q[k]=_mm_srli_epi16(q[k],4);
                        q[k]=_mm_and_si128(q[k],_mm_set1_epi8(15));
                    }
                    const auto a=_mm_unpacklo_epi8(q[0],q[1]),b=_mm_unpacklo_epi8(q[2],q[3]);
                    const auto c=_mm_unpackhi_epi8(q[0],q[1]),e=_mm_unpackhi_epi8(q[2],q[3]);
                    const float* in=x+col+g*32+start;
                    sum=FourColumns(sum,_mm_unpacklo_epi16(a,b),ds,ms,in);
                    sum=FourColumns(sum,_mm_unpackhi_epi16(a,b),ds,ms,in+4);
                    sum=FourColumns(sum,_mm_unpacklo_epi16(c,e),ds,ms,in+8);
                    sum=FourColumns(sum,_mm_unpackhi_epi16(c,e),ds,ms,in+12);
                }
            }
        }
        alignas(32) double result[4];_mm256_store_pd(result,sum);
        for(unsigned k=0;k<4;++k){
            if(!std::isfinite(result[k])||std::abs(result[k])>std::numeric_limits<float>::max())return false;
            y[row+k]=static_cast<float>(result[k]);
        }
    }
    return true;
}
}
