#include "ChatProfile.h"
namespace micius::text {
ChatProfile ResolveChatProfile(std::string_view hash,TemplateFamily family) noexcept {
    // Exact audited identities; GGUF text is never executed as Jinja.
    // SmolLM2
    if(family==TemplateFamily::SmolLM && hash=="872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788")
        return {true,false,"You are a helpful AI assistant named SmolLM, trained by Hugging Face",ChatStyle::ChatML};
    // Qwen2.5-GGUF-double-braces
    if(family==TemplateFamily::Qwen && hash=="d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4")
        return {true,false,"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",ChatStyle::ChatML};
    // Qwen-Qwen3-0.6B
    if(family==TemplateFamily::Qwen && hash=="87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5")
        return {true,true,"",ChatStyle::ChatML};
    // meta-llama-Llama-3.1-8B-Instruct
    if(family==TemplateFamily::Llama && hash=="e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65")
        return {true,false,"Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n",ChatStyle::Llama};
    // meta-llama-Llama-3.2-3B-Instruct
    if(family==TemplateFamily::Llama && hash=="5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4")
        return {true,false,"Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n",ChatStyle::Llama};
    // Qwen-Qwen3-0.6B-slice-filters
    if(family==TemplateFamily::Qwen && hash=="5595e8741bb5500f9d395e05a0aefe6ca1e8d54c5dd8b98bcf7760d895fdc6e6")
        return {true,true,"",ChatStyle::ChatML};
    // Qwen2-Instruct
    if(family==TemplateFamily::Qwen && hash=="793202280c0910ab26bc6eb57c8212c2417324c6d8c4efd0d10d59092ab3e3eb")
        return {true,false,"You are a helpful assistant.",ChatStyle::ChatML};
    // Qwen2.5-Instruct
    if(family==TemplateFamily::Qwen && hash=="cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f")
        return {true,false,"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",ChatStyle::ChatML};
    // Qwen3-range-index
    if(family==TemplateFamily::Qwen && hash=="57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361")
        return {true,true,"",ChatStyle::ChatML};
    // Qwen3-Instruct-2507
    if(family==TemplateFamily::Qwen && hash=="64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326")
        return {true,false,"",ChatStyle::ChatML};
    // DeepSeek-R1-Distill-Qwen
    if(family==TemplateFamily::Qwen && hash=="56a1447ad31926fdc21fb07e56e5642bd9c850c4f52d8c8af7bbe5f079a84f5f")
        return {true,false,"",ChatStyle::DeepSeek};
    // DeepSeek-R1-Distill-Llama
    if(family==TemplateFamily::Llama && hash=="56a1447ad31926fdc21fb07e56e5642bd9c850c4f52d8c8af7bbe5f079a84f5f")
        return {true,false,"",ChatStyle::DeepSeek};
    // Qwen2.5-Math-Instruct
    if(family==TemplateFamily::Qwen && hash=="c564d12c9977b8942423753b0c409a11f50142508ced170e9fe1c2f5b803cf70")
        return {true,false,"Please reason step by step, and put your final answer within \\boxed{}.",ChatStyle::ChatML};
    // Llama-3.0-Instruct-Nous-mirror
    if(family==TemplateFamily::Llama && hash=="ba03a121d097859c7b5b9cd03af99aafe95275210d2876f642ad9929a150f122")
        return {true,false,"",ChatStyle::LlamaPlain};
    return {};
}
}
