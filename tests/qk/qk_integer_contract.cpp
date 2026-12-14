#include "fixture.h"
#include "AI/QKExecution.h"
#include <limits>
struct Guarded {
    unsigned char* base=nullptr;
    unsigned char* data=nullptr;
    explicit Guarded(size_t bytes) {
        SYSTEM_INFO s{};GetSystemInfo(&s);const size_t page=s.dwPageSize;
        need(bytes<=page,"guard allocation too large");
        base=static_cast<unsigned char*>(VirtualAlloc(nullptr,page*3,MEM_RESERVE|MEM_COMMIT,PAGE_NOACCESS));
        need(base!=nullptr,"guard allocation failed");DWORD old=0;
        need(VirtualProtect(base+page,page,PAGE_READWRITE,&old)!=0,"guard protection failed");
        data=base+page*2-bytes;
    }
    ~Guarded(){if(base)VirtualFree(base,0,MEM_RELEASE);}
};
int main() try {
    _mm_setcsr(0x1f80);unsigned cases=0,guard=0;
    for(unsigned type:{12U,14U})for(unsigned rows:{1U,3U,4U,5U,8U})for(unsigned cols:{256U,512U,1024U})for(unsigned pattern=0;pattern<6;++pattern) {
        fixture::Data d(rows,cols,type,19+cases*7919,pattern);need(d.m.Valid(),"logical fixture invalid");
        for(unsigned mode=0;mode<3;++mode) {
            if(mode==2 && rows%4)continue;
            micius::qk::Executor e(mode);need(e.Bind({&d.m}),"bind failed");
            std::vector<float> y(rows+4,1234.5f);auto input=d.x;
            need(e.Multiply(d.m,input.data(),y.data()+2,micius::qk::Role::Q),"consume failed");
            need(std::memcmp(y.data()+2,d.expected[mode].data(),rows*4)==0,"independent INT64/logical oracle mismatch type="+std::to_string(type)+" mode="+std::to_string(mode)+" case="+std::to_string(cases));
            need(y[0]==1234.5f&&y[1]==1234.5f&&y[rows+2]==1234.5f&&y[rows+3]==1234.5f,"output overrun");
            // Preparation cannot be cached merely by input address.
            std::fill(y.begin(),y.end(),0);std::fill(input.begin(),input.end(),0);
            need(e.Multiply(d.m,input.data(),y.data(),micius::qk::Role::Up),"second input failed");
            for(unsigned r=0;r<rows;++r)need(y[r]==0,"stale activation reused");
            ++cases;
        }
    }
    fixture::Data d(4,256,12,123);std::vector<float> out(4);micius::qk::Executor e(1);
    need(e.Bind({&d.m}),"guard bind");
    auto bad=d.x;bad[1]=std::numeric_limits<float>::infinity();need(!e.Multiply(d.m,bad.data(),out.data(),micius::qk::Role::Q),"infinite input accepted");++guard;
    bad[1]=std::numeric_limits<float>::quiet_NaN();need(!e.Multiply(d.m,bad.data(),out.data(),micius::qk::Role::Q),"NaN input accepted");++guard;
    _mm_setcsr(0x9fc0);need(!e.Multiply(d.m,d.x.data(),out.data(),micius::qk::Role::Q),"unsupported MXCSR accepted");_mm_setcsr(0x1f80);++guard;
    micius::qk::Executor small(2);need(!small.Bind({&d.m},1),"pack budget ignored");++guard;
    auto short_m=d.m;--short_m.bytes;
    std::vector<int32_t> sums(8);for(unsigned b=0;b<8;++b)for(unsigned k=0;k<32;++k)sums[b]+=d.codes[b*32+k];
    need(!micius::quant::MultiplyInteger(short_m,{d.codes.data(),d.scales.data(),sums.data(),256},out.data()),"short matrix accepted");++guard;
    // Prepared group reuse counts Q/K/V as one activation preparation.
    micius::qk::Profile profile;micius::qk::Observe(&profile);e.Begin(d.x.data(),256);
    for(auto role:{micius::qk::Role::Q,micius::qk::Role::K,micius::qk::Role::V})need(e.PreparedMultiply(d.m,out.data(),role),"shared input failed");
    micius::qk::Observe(nullptr);need(profile.prepare.calls==1 && profile.kinds[0].calls==3,"preparation reuse broken");++guard;
    // Real inaccessible pages detect reads/writes past the last row or block.
    for(unsigned type:{12U,14U})for(unsigned rows:{1U,3U,4U,5U}) {
        fixture::Data f(rows,256,type,725+rows);Guarded weight(f.raw.size()),codes(256),scales(8*8),sums_page(8*4),output(rows*4);
        std::memcpy(weight.data,f.raw.data(),f.raw.size());std::memcpy(codes.data,f.codes.data(),256);
        std::memcpy(scales.data,f.scales.data(),64);auto* sums32=reinterpret_cast<int32_t*>(sums_page.data);
        for(unsigned b=0;b<8;++b){sums32[b]=0;for(unsigned k=0;k<32;++k)sums32[b]+=f.codes[b*32+k];}
        auto matrix=f.m;matrix.data=weight.data;
        need(micius::quant::MultiplyInteger(matrix,{reinterpret_cast<int8_t*>(codes.data),reinterpret_cast<double*>(scales.data),sums32,256},reinterpret_cast<float*>(output.data)),"guard-page consume failed");
        need(std::memcmp(output.data,f.expected[1].data(),rows*4)==0,"guard-page oracle mismatch");++guard;
    }
    fixture::Data tail(3,256,12,17);micius::qk::Executor panel_tail(2);
    need(!panel_tail.Bind({&tail.m}),"unsupported panel row shape silently accepted");++guard;
    micius::qk::Executor short_panel(2);need(!short_panel.Bind({&short_m}),"truncated source passed to streaming pack");++guard;
    std::cout<<"{\"event\":\"complete\",\"status\":\"INTEGER_CONTRACT_PASS\",\"cases\":"<<cases<<",\"guards\":"<<guard<<"}\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
