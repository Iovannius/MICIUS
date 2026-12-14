#include "IntegerConsumer.h"
#include "integer/ByteDot.h"
#include "app/MiciusTensorCodec.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "QK integer consumption requires strict floating point"
#endif
namespace micius::quant {
namespace {
float Half(const uint8_t* p) noexcept {uint16_t h;std::memcpy(&h,p,2);return MiciusTensorCodec::DecodeFloat16(h);}
int Signed(uint8_t b) noexcept {return b<128?b:int(b)-256;}
int Scale(const uint8_t* p,unsigned g) noexcept {return g<4?p[g]&63:(p[g+4]&15)|((p[g-4]>>6)<<4);}
int Minimum(const uint8_t* p,unsigned g) noexcept {return g<4?p[g+4]&63:(p[g+4]>>4)|((p[g]>>6)<<4);}
__m128i Sum4(__m128i a,__m128i b,__m128i c,__m128i d) noexcept {
    return _mm_hadd_epi32(_mm_hadd_epi32(a,b),_mm_hadd_epi32(c,d));
}
__m128i Fold(__m256i v) noexcept {return _mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));}
}
bool MultiplyInteger(const Matrix& m,const A8View& x,float* out) noexcept {
    if(!m.data || !m.rows || !m.cols || m.cols%256 || m.cols!=x.cols || !x.codes || !x.scales ||
       !x.sum32 || !out || (m.type!=Type::Q4_K && m.type!=Type::Q6_K) ||
       (_mm_getcsr()&0xffc0U)!=0x1f80U)return false;
    const size_t stride=RowBytes(m.type,m.cols),block=m.type==Type::Q4_K?144:210;
    if(!stride || size_t(m.rows)>SIZE_MAX/stride || m.bytes!=size_t(m.rows)*stride)return false;
    const auto* data=static_cast<const uint8_t*>(m.data);
    const auto nibble=_mm256_set1_epi8(15),highmask=_mm256_set1_epi8(3);
    for(uint32_t row=0;row<m.rows;row+=4) {
        const unsigned count=std::min(4U,m.rows-row);
        auto total=_mm256_setzero_pd();
        for(uint32_t col=0;col<m.cols;col+=256) {
            const uint8_t* p[4];float d[4],dm[4];
            for(unsigned r=0;r<4;++r) {
                p[r]=data+size_t(row+std::min(r,count-1))*stride+size_t(col/256)*block;
                d[r]=Half(p[r]+(m.type==Type::Q4_K?0:208));
                dm[r]=m.type==Type::Q4_K?Half(p[r]+2):0;
            }
            for(unsigned g=0;g<8;++g) {
                const auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.codes+col+32*g));
                __m256i partial[4];float s0[4],s1[4];
                for(unsigned r=0;r<4;++r) {
                    __m256i q;
                    if(m.type==Type::Q4_K) {
                        q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[r]+16+(g/2)*32));
                        if(g&1)q=_mm256_srli_epi16(q,4);
                        q=_mm256_and_si256(q,nibble);
                        s0[r]=d[r]*Scale(p[r]+4,g);s1[r]=dm[r]*Minimum(p[r]+4,g);
                    } else {
                        const unsigned half=g/4,sub=g%4;
                        auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[r]+half*64+(sub%2)*32));
                        if(sub>=2)lo=_mm256_srli_epi16(lo,4);
                        lo=_mm256_and_si256(lo,nibble);
                        const auto hi0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[r]+128+half*32));
                        const auto hi=_mm256_and_si256(_mm256_srl_epi16(hi0,_mm_cvtsi32_si128(int(2*sub))),highmask);
                        q=_mm256_sub_epi8(_mm256_or_si256(lo,_mm256_slli_epi16(hi,4)),_mm256_set1_epi8(32));
                        s0[r]=d[r]*Signed(p[r][192+2*g]);s1[r]=d[r]*Signed(p[r][193+2*g]);
                    }
                    partial[r]=integer::DotPartials(a,q);
                }
                const auto as=_mm256_set1_pd(x.scales[(col+32*g)/32]);
                const auto scale0=_mm256_cvtps_pd(_mm_loadu_ps(s0));
                const auto scale1=_mm256_cvtps_pd(_mm_loadu_ps(s1));
                if(m.type==Type::Q4_K) {
                    // |dot|<=32*15*127=60960, |sum32|<=4064. No saturation.
                    const auto dot=_mm256_cvtepi32_pd(Sum4(Fold(partial[0]),Fold(partial[1]),Fold(partial[2]),Fold(partial[3])));
                    const auto correction=_mm256_mul_pd(scale1,_mm256_set1_pd(x.sum32[(col+32*g)/32]));
                    const auto weighted=_mm256_sub_pd(_mm256_mul_pd(dot,scale0),correction);
                    total=_mm256_add_pd(total,_mm256_mul_pd(weighted,as));
                } else {
                    // Each half has 16 signed 6-bit weights: |dot16|<=65024.
                    const auto lo=_mm256_cvtepi32_pd(Sum4(_mm256_castsi256_si128(partial[0]),_mm256_castsi256_si128(partial[1]),
                        _mm256_castsi256_si128(partial[2]),_mm256_castsi256_si128(partial[3])));
                    const auto hi=_mm256_cvtepi32_pd(Sum4(_mm256_extracti128_si256(partial[0],1),_mm256_extracti128_si256(partial[1],1),
                        _mm256_extracti128_si256(partial[2],1),_mm256_extracti128_si256(partial[3],1)));
                    total=_mm256_add_pd(total,_mm256_mul_pd(_mm256_mul_pd(lo,scale0),as));
                    total=_mm256_add_pd(total,_mm256_mul_pd(_mm256_mul_pd(hi,scale1),as));
                }
            }
        }
        alignas(32) double result[4];_mm256_store_pd(result,total);
        for(unsigned r=0;r<count;++r) {
            if(!std::isfinite(result[r]) || std::abs(result[r])>std::numeric_limits<float>::max())return false;
            out[row+r]=static_cast<float>(result[r]);
        }
    }
    return true;
}
}
