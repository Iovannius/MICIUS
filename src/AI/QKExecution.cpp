#include "QKExecution.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#ifndef MICIUS_QK_MODE
#define MICIUS_QK_MODE 0
#endif
namespace micius::qk {
namespace {
using Clock=std::chrono::steady_clock;
thread_local Profile* observer=nullptr;
double Ms(Clock::time_point a,Clock::time_point b) noexcept {return std::chrono::duration<double,std::milli>(b-a).count();}
bool Eligible(const quant::Matrix& m) noexcept {return m.type==quant::Type::Q4_K || m.type==quant::Type::Q6_K;}
struct Generator {
    const quant::Matrix& m;
    std::array<uint32_t,4> cached_rows{UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX};
    std::array<uint32_t,4> cached_blocks{UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX};
    float decoded[4][256]{};
    static bool Get(void* opaque,uint32_t row,uint32_t b,int8_t* out,float* scale) noexcept {
        auto& g=*static_cast<Generator*>(opaque);const unsigned lane=row%4,super=b/8;
        if(g.cached_rows[lane]!=row || g.cached_blocks[lane]!=super) {
            const auto layout=quant::Block(g.m.type);
            const auto* raw=static_cast<const uint8_t*>(g.m.data)+size_t(row)*quant::RowBytes(g.m.type,g.m.cols)+super*layout.bytes;
            if(!quant::Decode(g.m.type,raw,layout.bytes,g.decoded[lane],256))return false;
            g.cached_rows[lane]=row;g.cached_blocks[lane]=super;
        }
        const auto* x=g.decoded[lane]+(b%8)*32;double maximum=0;
        for(unsigned i=0;i<32;++i)maximum=std::max(maximum,std::abs(double(x[i])));
        *scale=static_cast<float>(maximum/127.0);
        if(!std::isfinite(*scale))return false;
        for(unsigned i=0;i<32;++i) {
            const double q=*scale==0?0:std::nearbyint(double(x[i])/double(*scale));
            out[i]=static_cast<int8_t>(std::clamp(q,-127.0,127.0));
        }
        return true;
    }
};
}
void Observe(Profile* p) noexcept {observer=p;}
unsigned Mode() noexcept {return MICIUS_QK_MODE;}
bool Active(const MiciusContext* c) noexcept {const auto s=BindingStats(c);return s.mode && (s.q4_matrices || s.q6_matrices);}
const char* Contract(const MiciusContext* c) noexcept {
    if(c && !Active(c))return "gguf_dequant_f32_ordered_f64_accumulation";
    return Mode()==1?"qk_a8_block32_rne_f64_affine_v1":Mode()==2?"qk_requant_q8_block32_rne_f32_weight_f64_acc_v1":"gguf_dequant_f32_ordered_f64_accumulation";
}
const char* Path(const MiciusContext* c) noexcept {if(c && !Active(c))return "gguf_block_dequant_ordered_f64";return Mode()==1?"gguf_q4_q6_a8_integer":Mode()==2?"gguf_q4_q6_requant_q8_panel4":"gguf_block_dequant_ordered_f64";}
bool Executor::Bind(const std::vector<const quant::Matrix*>& matrices,size_t budget) {
    if(capacity_ || mode_>2 || (_mm_getcsr()&0xffc0U)!=0x1f80U)return false;
    const auto start=Clock::now();stats_.mode=mode_;
    for(const auto* m:matrices) {
        if(!m || !m->data || !m->rows || !m->cols)return false;
        const size_t row_bytes=quant::RowBytes(m->type,m->cols);
        if(!row_bytes || size_t(m->rows)>SIZE_MAX/row_bytes || m->bytes!=size_t(m->rows)*row_bytes)return false;
        capacity_=std::max(capacity_,m->cols);const size_t elements=size_t(m->rows)*m->cols;
        if(m->type==quant::Type::Q4_K){++stats_.q4_matrices;stats_.q4_elements+=elements;}
        else if(m->type==quant::Type::Q6_K){++stats_.q6_matrices;stats_.q6_elements+=elements;}
        else {++stats_.other_matrices;stats_.other_elements+=elements;}
        if(mode_==2 && Eligible(*m)) {
            if(m->cols%256 || m->rows%4 || stats_.payload>budget)return false;
            Generator generator{*m};i23::Matrix panel;
            if(panel.PackGenerated(m->rows,m->cols,&generator,Generator::Get,budget-stats_.payload)!=i23::PackStatus::OK)return false;
            stats_.payload+=panel.payload();stats_.capacity+=panel.capacity_bytes();
            if(!panels_.emplace(m,std::move(panel)).second)return false;
        }
    }
    if(mode_ && (stats_.q4_matrices || stats_.q6_matrices)) {
        codes_.resize(capacity_);scales_.resize((size_t(capacity_)+31)/32);
        if(mode_==1)sums_.resize(scales_.size());
        if(mode_==2)expanded_.resize(size_t(capacity_)*4);
        stats_.scratch=codes_.capacity()+8*scales_.capacity()+4*sums_.capacity()+expanded_.capacity();
    }
    stats_.prepare_ms=Ms(start,Clock::now());return true;
}
bool Executor::EnsurePrepared() noexcept {
    if(ready_)return true;
    if(!input_ || !columns_ || columns_%256 || columns_>capacity_)return false;
    const auto p0=observer?Clock::now():Clock::time_point{};
    if(internal::PrepareW8A8Input({input_,columns_},codes_,scales_,prepared_)!=Q8_32_GEMVStatus::OK)return false;
    if(mode_==1)for(uint32_t b=0;b<columns_/32;++b) {
        int32_t sum=0;for(unsigned k=0;k<32;++k)sum+=codes_[32*b+k];sums_[b]=sum;
    }
    if(observer){observer->prepare.calls++;observer->prepare.elements+=columns_;observer->prepare.milliseconds+=Ms(p0,Clock::now());}
    if(mode_==2) {
        const auto t=observer?Clock::now():Clock::time_point{};
        if(i23::Expand(prepared_,expanded_,expanded_view_)!=Q8_32_GEMVStatus::OK)return false;
        if(observer){observer->expand.calls++;observer->expand.elements+=columns_;observer->expand.milliseconds+=Ms(t,Clock::now());}
    }
    ready_=true;return true;
}
bool Executor::PreparedMultiply(const quant::Matrix& m,float* out,Role role) noexcept {
    if(!input_ || columns_!=m.cols || !out || unsigned(role)>=8)return false;
    const bool fast=mode_ && Eligible(m);
    if(fast && !EnsurePrepared())return false;
    const auto start=observer?Clock::now():Clock::time_point{};
    bool ok=false;
    if(!fast)ok=m.Multiply(input_,out);
    else if(mode_==1)ok=quant::MultiplyInteger(m,{codes_.data(),scales_.data(),sums_.data(),columns_},out);
    else {
        const auto it=panels_.find(&m);
        ok=it!=panels_.end() && i23::Consume(it->second,expanded_view_,{out,m.rows})==Q8_32_GEMVStatus::OK;
    }
    if(observer) {
        const auto elapsed=Ms(start,Clock::now());const unsigned kind=m.type==quant::Type::Q4_K?0:m.type==quant::Type::Q6_K?1:2;
        for(auto* s:{&observer->kinds[kind],&observer->roles[unsigned(role)]}) {
            ++s->calls;s->elements+=uint64_t(m.rows)*m.cols;s->milliseconds+=elapsed;
        }
    }
    return ok;
}
}
