#pragma once
#include "quant/IntegerConsumer.h"
#include "AI/PreparedW8A8Input.h"
#include "AI/i25/PanelGEMV.h"
#include "micius_runtime.h"
#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace micius::qk {
enum class Role : unsigned {Q,K,V,O,Gate,Up,Down,Output,Count};
struct Sample {uint64_t calls{},elements{};double milliseconds{};};
struct Profile {Sample prepare,expand;std::array<Sample,3> kinds{};std::array<Sample,8> roles{};};
// Private synchronous per-thread observer; no I/O or allocation in a hot loop.
// Enabled only in diagnostic runs, never in eligible timing runs.
void Observe(Profile*) noexcept;
struct Stats {
    unsigned mode{};size_t q4_matrices{},q6_matrices{},other_matrices{};
    size_t q4_elements{},q6_elements{},other_elements{},payload{},capacity{},scratch{};
    double prepare_ms{};
};
unsigned Mode() noexcept;
bool Active(const MiciusContext*) noexcept;
const char* Contract(const MiciusContext* = nullptr) noexcept;
const char* Path(const MiciusContext* = nullptr) noexcept;
Stats BindingStats(const MiciusContext*) noexcept;

class Executor {
    unsigned mode_;
    uint32_t capacity_=0;
    std::vector<int8_t> codes_,expanded_;
    std::vector<double> scales_;
    std::vector<int32_t> sums_;
    std::unordered_map<const quant::Matrix*,i23::Matrix> panels_;
    internal::PreparedW8A8Input prepared_;
    i23::Expanded expanded_view_;
    const float* input_=nullptr;uint32_t columns_=0;bool ready_=false;
    Stats stats_;
    bool EnsurePrepared() noexcept;
public:
    explicit Executor(unsigned mode):mode_(mode) {}
    bool Bind(const std::vector<const quant::Matrix*>&,size_t budget=SIZE_MAX);
    void Begin(const float* input,uint32_t cols) noexcept {input_=input;columns_=cols;ready_=false;}
    bool PreparedMultiply(const quant::Matrix&,float*,Role) noexcept;
    bool Multiply(const quant::Matrix& m,const float* x,float* y,Role role) noexcept {
        Begin(x,m.cols);return PreparedMultiply(m,y,role);
    }
    Stats stats() const noexcept {return stats_;}
};
}
