#pragma once
#include <string_view>
namespace micius::text {
enum class TemplateFamily {SmolLM,Qwen,Llama};
enum class ChatStyle {ChatML,Llama,DeepSeek,LlamaPlain};
struct ChatProfile {
    bool supported=false;
    bool nonthinking_prefix=false;
    std::string_view system;
    ChatStyle style=ChatStyle::ChatML;
};
ChatProfile ResolveChatProfile(std::string_view sha256,TemplateFamily family) noexcept;
}
