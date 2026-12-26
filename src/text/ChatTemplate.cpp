#include "Tokenizer.h"
#include <stdexcept>
namespace micius::text {
std::vector<uint32_t> Tokenizer::EndTurn() const
{
    auto ids=profile.style!=ChatStyle::ChatML ? std::vector<uint32_t>{} : Encode("\n");
    ids.insert(ids.begin(),end);
    return ids;
}

std::vector<uint32_t> Tokenizer::Prompt(bool first, std::string_view user) const
{
    if (!SupportsChat()) throw std::runtime_error("Unrecognized GGUF chat template");
    std::vector<uint32_t> ids;
    auto append=[&](const std::vector<uint32_t>& v) { ids.insert(ids.end(),v.begin(),v.end()); };
    auto message=[&](const char* role,std::string_view body) {
        ids.push_back(start);
        // Encode the role + newline and content together. Splitting them can
        // change BPE boundaries for whitespace at the start of the message.
        std::string payload(role); payload.push_back('\n'); payload.append(body);
        append(Encode(payload)); append(EndTurn());
    };
    if (profile.style==ChatStyle::DeepSeek) {
        if (first) ids.push_back(bos);
        ids.push_back(start); append(Encode(user)); ids.push_back(assistant);
        append(Encode("<think>\n"));
    } else if (profile.style==ChatStyle::Llama || profile.style==ChatStyle::LlamaPlain) {
        auto header=[&](const char* role) { ids.push_back(start); append(Encode(role)); ids.push_back(header_end); append(Encode("\n\n")); };
        if (first) { ids.push_back(bos); if(!profile.system.empty()) { header("system"); append(Encode(profile.system)); ids.push_back(end); } }
        // Jinja trim for ordinary Unicode whitespace, as used by these profiles.
        // Trim UTF-8 codepoints without altering internal whitespace.
        auto whitespace=[](uint32_t c) { return (c>=9 && c<=13) || (c>=0x1c && c<=0x20) || c==0x85 || c==0xa0 || c==0x1680 || (c>=0x2000 && c<=0x200a) || c==0x2028 || c==0x2029 || c==0x202f || c==0x205f || c==0x3000; };
        size_t first_byte=user.size(), last_byte=0;
        // Encode validates UTF-8 before the small boundary decoder below.
        (void)Encode(user);
        for (size_t p=0;p<user.size();) {
            size_t begin=p; uint32_t c=static_cast<unsigned char>(user[p++]);
            if(c>=0xc0) { unsigned n=c<0xe0?1:c<0xf0?2:3; c&=(1u<<(6-n))-1; while(n--)c=(c<<6)|(static_cast<unsigned char>(user[p++])&63); }
            if(!whitespace(c)) { if(first_byte==user.size())first_byte=begin; last_byte=p; }
        }
        header("user"); if(last_byte)append(Encode(user.substr(first_byte,last_byte-first_byte))); ids.push_back(end); header("assistant");
    } else {
        if (first && !profile.system.empty()) message("system",profile.system);
        message("user",user);
        ids.push_back(start); append(Encode("assistant\n"));
        // Explicit non-thinking, no-tools subset of the recognized Qwen3 template.
        if(profile.nonthinking_prefix)append(Encode("<think>\n\n</think>\n\n"));
    }
    return ids;
}
}
