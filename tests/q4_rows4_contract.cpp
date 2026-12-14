// Logical Q4 encoder and IEEE binary16 oracle inherited from the sealed WP2 tests.
#include "quant/WeightFormat.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
static void need(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
namespace q=micius::quant;
static uint32_t rng(uint32_t& s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
// Independent IEEE binary16 conversion, not the production codec.
static float half_value(uint16_t b){
    const unsigned e=(b>>10)&31,m=b&1023;need(e!=31,"nonfinite fixture half");
    const float v=e?std::ldexp(float(1024+m),int(e)-25):std::ldexp(float(m),-24);
    return b&0x8000?-v:v;
}
static void put16(uint8_t* p,uint16_t b){std::memcpy(p,&b,2);}
struct Fixture {
    std::vector<uint8_t> raw;
    std::vector<float> input,expected;
    q::Matrix matrix;
    Fixture(uint32_t rows,uint32_t cols,uint32_t seed,bool broad):raw(size_t(rows)*cols/256*144+1),input(cols),expected(rows){
        auto* data=raw.data()+1; // Intentionally unaligned source.
        matrix={data,raw.size()-1,rows,cols,q::Type::Q4_K};
        for(auto& x:input){const int value=int(rng(seed)%4097)-2048;x=std::ldexp(float(value),-10-int(rng(seed)%8));}
        const uint16_t edges[]={0,0x8000,1,0x3ff,0x400,0x3555,0x3c00,0x7bff,0xbc00,0xfbff};
        for(uint32_t r=0;r<rows;++r){
            double sum=0;
            for(uint32_t c=0;c<cols;c+=256){
                auto* p=data+(size_t(r)*cols+c)/256*144;
                const uint16_t dh=broad?edges[rng(seed)%10]:uint16_t(0x2400+(rng(seed)%9)*0x100);
                const uint16_t mh=broad?edges[rng(seed)%10]:uint16_t(0x2000+(rng(seed)%9)*0x100);
                const float d=half_value(dh),dm=half_value(mh);put16(p,dh);put16(p+2,mh);
                unsigned scales[8],mins[8];
                for(unsigned g=0;g<8;++g){scales[g]=rng(seed)%64;mins[g]=rng(seed)%64;}
                for(unsigned g=0;g<4;++g){
                    p[4+g]=uint8_t(scales[g]|((scales[g+4]>>4)<<6));
                    p[8+g]=uint8_t(mins[g]|((mins[g+4]>>4)<<6));
                    p[12+g]=uint8_t((scales[g+4]&15)|((mins[g+4]&15)<<4));
                }
                float logical[256];
                for(unsigned g=0;g<8;++g){
                    const float ds=d*float(scales[g]),ms=dm*float(mins[g]);
                    for(unsigned j=0;j<32;++j){
                        const unsigned code=rng(seed)%16;
                        p[16+(g/2)*32+j]|=uint8_t(code<<(4*(g%2)));
                        const float product=ds*float(code);logical[g*32+j]=product-ms;
                    }
                }
                if(broad){float decoded[256];need(q::Decode(q::Type::Q4_K,p,144,decoded,256),"decode failed");
                    need(std::memcmp(decoded,logical,sizeof(logical))==0,"independent logical-weight oracle mismatch");}
                for(unsigned j=0;j<256;++j)sum+=double(logical[j])*double(input[c+j]);
            }
            expected[r]=static_cast<float>(sum);
        }
    }
    void check(const float* y) const {need(std::memcmp(y,expected.data(),expected.size()*4)==0,"Q4 independent ordered oracle mismatch");}
};
#ifdef _WIN32
struct Guard {
    void* base{};void* data{};
    explicit Guard(size_t bytes){
        SYSTEM_INFO s{};GetSystemInfo(&s);const size_t n=(bytes+s.dwPageSize-1)/s.dwPageSize*s.dwPageSize;
        base=VirtualAlloc(nullptr,n+s.dwPageSize,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);need(base!=nullptr,"guard allocation failed");
        DWORD old=0;need(VirtualProtect(static_cast<char*>(base)+n,s.dwPageSize,PAGE_NOACCESS,&old)!=0,"guard page failed");
        data=static_cast<char*>(base)+n-bytes;
    }
    ~Guard(){if(base)VirtualFree(base,0,MEM_RELEASE);}
};
#endif
static void selftest(){
    std::vector<float> all;unsigned cases=0;
    for(uint32_t rows:{1U,2U,3U,4U,5U,7U,8U,9U,17U})
        for(uint32_t cols:{256U,512U,768U,1024U,2304U})
            for(uint32_t seed:{1U,0x12345678U,0xfedcba98U,0x7f800001U}){
                Fixture f(rows,cols,seed,true);need(f.matrix.Valid(),"valid fixture rejected");
                std::vector<float> y(rows+2,1234567.0f);
                need(f.matrix.Multiply(f.input.data(),y.data()+1),"consume failed");f.check(y.data()+1);
                need(y.front()==1234567.0f&&y.back()==1234567.0f,"output canary damaged");
                all.insert(all.end(),y.begin()+1,y.end()-1);++cases;
            }
    unsigned guard_cases=0;
#ifdef _WIN32
    for(uint32_t rows:{4U,5U,7U,8U}){
        Fixture f(rows,256,rows,true);Guard w(f.matrix.bytes),x(256*4),y(rows*4);
        std::memcpy(w.data,f.matrix.data,f.matrix.bytes);std::memcpy(x.data,f.input.data(),256*4);
        q::Matrix m=f.matrix;m.data=w.data;
        need(m.Multiply(static_cast<float*>(x.data),static_cast<float*>(y.data)),"guarded consume failed");
        f.check(static_cast<float*>(y.data));++guard_cases;
    }

#endif
    Fixture f(4,256,17,false);float y[4];
    for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}){
        auto v=f.input;v[127]=bad;need(!f.matrix.Multiply(v.data(),y),"nonfinite activation accepted");}
    need(!f.matrix.Multiply(nullptr,y)&&!f.matrix.Multiply(f.input.data(),nullptr),"null input accepted");
    auto invalid=f.matrix;invalid.cols=255;need(!invalid.Multiply(f.input.data(),y),"misaligned columns accepted");
    std::fill(f.input.begin(),f.input.end(),0.0f);need(f.matrix.Multiply(f.input.data(),y),"zero input failed");
    for(float v:y)need(v==0.0f,"zero input mismatch");
    // Finite weights/inputs producing a result beyond F32 must fail.
    std::vector<uint8_t> over(4*144,0);for(unsigned r=0;r<4;++r){auto* p=over.data()+r*144;
        put16(p,0x7bff);for(unsigned j=0;j<4;++j){p[4+j]=255;p[12+j]=15;}std::memset(p+16,255,128);}
    q::Matrix large{over.data(),over.size(),4,256,q::Type::Q4_K};need(large.Valid(),"overflow fixture invalid");
    std::vector<float> maxx(256,std::numeric_limits<float>::max());need(!large.Multiply(maxx.data(),y),"output overflow accepted");
    std::cout << "Q4 oracle cases=" << cases << " guard pages=" << guard_cases << " PASS\n";
}
int main() try {
    selftest(); return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}
