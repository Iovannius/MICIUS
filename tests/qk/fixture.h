#pragma once
#include "common.h"
#include "quant/WeightFormat.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
namespace fixture {
inline uint32_t next(uint32_t& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
inline double even(double x) {
    const double v=std::abs(x),lo=std::floor(v),frac=v-lo;
    const double r=frac>.5 || (frac==.5 && std::fmod(lo,2.0)!=0)?lo+1:lo;
    return std::copysign(r,x);
}
inline float half(uint16_t h) {
    const int e=(h>>10)&31,m=h&1023;
    const float x=e?std::ldexp(float(1024+m),e-25):std::ldexp(float(m),-24);
    return h&0x8000?-x:x;
}
inline void put(unsigned char* p,uint16_t h){std::memcpy(p,&h,2);}
struct Data {
    std::vector<unsigned char> raw;
    micius::quant::Matrix m;
    std::vector<float> x;
    std::vector<int8_t> codes;
    std::vector<double> scales;
    std::array<std::vector<float>,3> expected;
    Data(unsigned rows,unsigned cols,unsigned type,unsigned seed,unsigned pattern=0):
        raw(size_t(rows)*(cols/256)*(type==12?144:210)),m{raw.data(),raw.size(),rows,cols,static_cast<micius::quant::Type>(type)},
        x(cols),codes(cols),scales(cols/32) {
        for(auto& y:expected)y.resize(rows);
        for(unsigned i=0;i<cols;++i) {
            const auto v=next(seed);
            x[i]=pattern==1?0:std::ldexp(float(int(v%2001)-1000),pattern==2?-140:pattern==3?8:-9);
        }
        for(unsigned b=0;b<cols/32;++b) {
            double a=0;for(unsigned k=0;k<32;++k)a=std::max(a,std::abs(double(x[b*32+k])));
            scales[b]=a/127.;
            for(unsigned k=0;k<32;++k)codes[b*32+k]=static_cast<int8_t>(a?std::clamp(even(double(x[b*32+k])/scales[b]),-127.,127.):0);
        }
        for(unsigned row=0;row<rows;++row) {
            double sums[3]{};
            for(unsigned col=0;col<cols;col+=256) {
                unsigned char* p=raw.data()+(size_t(row)*(cols/256)+col/256)*(type==12?144:210);
                const uint16_t hd=uint16_t((pattern==4?1:0x1400)|(next(seed)&1023)|(pattern==5?0x8000:0));
                const uint16_t hm=uint16_t(0x1000|(next(seed)&1023));const float d=half(hd),dm=half(hm);
                std::array<int,256> q{};std::array<float,256> vals{};std::array<int,16> s{},mins{};
                for(unsigned g=0;g<(type==12?8U:16U);++g){s[g]=type==12?int(next(seed)%64):int(next(seed)%256)-128;mins[g]=int(next(seed)%64);}
                if(type==12) {
                    put(p,hd);put(p+2,hm);
                    for(unsigned g=0;g<4;++g){p[4+g]=s[g]|((s[g+4]>>4)<<6);p[8+g]=mins[g]|((mins[g+4]>>4)<<6);p[12+g]=(s[g+4]&15)|((mins[g+4]&15)<<4);}
                } else {put(p+208,hd);for(unsigned g=0;g<16;++g)p[192+g]=static_cast<uint8_t>(s[g]);}
                for(unsigned i=0;i<256;++i) {
                    const unsigned v=next(seed);q[i]=type==12?int(v%16):int(v%64)-32;
                    if(type==12){const unsigned g=i/32;p[16+(g/2)*32+i%32]|=unsigned(q[i])<<(4*(g%2));vals[i]=(d*s[g])*q[i]-dm*mins[g];}
                    else {const unsigned h=i/128,sub=i%128/32,j=i%32,z=unsigned(q[i]+32);p[h*64+(sub%2)*32+j]|=(z&15)<<(4*(sub/2));p[128+h*32+j]|=(z>>4)<<(2*sub);vals[i]=(d*s[i/16])*q[i];}
                    sums[0]+=double(vals[i])*double(x[col+i]);
                }
                for(unsigned g=0;g<8;++g) {
                    int64_t dot=0,sa=0,dl=0,dh=0;double maxw=0;
                    for(unsigned k=0;k<32;++k){const unsigned i=g*32+k;const int a=codes[col+i];dot+=int64_t(q[i])*a;sa+=a;if(k<16)dl+=int64_t(q[i])*a;else dh+=int64_t(q[i])*a;maxw=std::max(maxw,std::abs(double(vals[i])));}
                    const double as=scales[col/32+g];
                    if(type==12){const float a=d*s[g],b=dm*mins[g];const double weighted=double(dot)*double(a)-double(sa)*double(b);sums[1]+=weighted*as;}
                    else {const float a=d*s[g*2],b=d*s[g*2+1];sums[1]+=(double(dl)*double(a))*as;sums[1]+=(double(dh)*double(b))*as;}
                    const float ws=static_cast<float>(maxw/127.);int64_t dq=0;
                    for(unsigned k=0;k<32;++k){const int wq=ws?int(std::clamp(even(double(vals[g*32+k])/double(ws)),-127.,127.)):0;dq+=int64_t(wq)*codes[col+g*32+k];}
                    sums[2]+=(double(dq)*double(ws))*as;
                }
            }
            for(unsigned v=0;v<3;++v)expected[v][row]=static_cast<float>(sums[v]);
        }
    }
};
}
