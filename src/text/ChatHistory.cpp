#include "Tokenizer.h"
#include <algorithm>
#include <stdexcept>

namespace micius::text {
namespace {
// Generated tokens may end midway through a UTF-8 sequence at a reply limit.
// This decoder never reads outside the byte span; invalid bytes remain opaque.
size_t Codepoint(std::string_view text, size_t pos, uint32_t& value)
{
    const auto c=static_cast<unsigned char>(text[pos]); value=c;
    if(c<0x80)return 1;
    const unsigned count=c>=0xc2 && c<=0xdf?2:c>=0xe0 && c<=0xef?3:c>=0xf0 && c<=0xf4?4:0;
    if(!count || text.size()-pos<count)return 0;
    uint32_t cp=c&((1u<<(7-count))-1);
    for(unsigned i=1;i<count;++i) {
        const auto next=static_cast<unsigned char>(text[pos+i]);
        if((next&0xc0)!=0x80)return 0;
        cp=(cp<<6)|(next&63);
    }
    if((count==2 && cp<0x80) || (count==3 && cp<0x800) || (count==4 && cp<0x10000) ||
       cp>0x10ffff || (cp>=0xd800 && cp<=0xdfff))return 0;
    value=cp; return count;
}
bool Whitespace(uint32_t c)
{
    return (c>=9 && c<=13) || (c>=0x1c && c<=0x20) || c==0x85 || c==0xa0 ||
        c==0x1680 || (c>=0x2000 && c<=0x200a) || c==0x2028 || c==0x2029 ||
        c==0x202f || c==0x205f || c==0x3000;
}
std::string_view Trim(std::string_view text)
{
    size_t first=text.size(),last=0;
    for(size_t i=0;i<text.size();) {
        uint32_t cp; const size_t n=Codepoint(text,i,cp);
        if(!n || !Whitespace(cp)) { first=std::min(first,i);last=i+(n?n:1); }
        i+=n?n:1;
    }
    return last?text.substr(first,last-first):std::string_view{};
}
void Require(bool ok) { if(!ok)throw std::invalid_argument("Invalid committed chat history for template"); }
}

std::vector<uint32_t> Tokenizer::CanonicalAssistant(const std::vector<uint32_t>& content) const
{
    if(!RewritesHistory())return content;
    std::string text;
    for(auto id:content)text.append(Piece(id));
    std::string_view retained=text;
    if(profile.style==ChatStyle::DeepSeek) {
        const auto close=retained.rfind("</think>");
        if(close!=retained.npos)retained.remove_prefix(close+8);
    } else retained=Trim(retained);
    std::vector<uint32_t> result;
    auto encode=[&](std::string_view span) {
        auto ids=Encode(span);result.insert(result.end(),ids.begin(),ids.end());
    };
    size_t begin=0;
    for(size_t pos=0;pos<retained.size();) {
        uint32_t cp;const size_t n=Codepoint(retained,pos,cp);
        if(n) { pos+=n;continue; }
        encode(retained.substr(begin,pos-begin));
        const auto id=bytes[static_cast<unsigned char>(retained[pos])];
        Require(id!=UINT32_MAX);result.push_back(id);begin=++pos;
    }
    encode(retained.substr(begin));
    return result;
}

std::vector<uint32_t> Tokenizer::ReplayHistory(const std::vector<uint32_t>& history) const
{
    if(!RewritesHistory() || history.empty())return history;
    Require(history.front()==bos);
    std::vector<uint32_t> result{bos};size_t pos=1;
    auto take=[&](uint32_t id) { Require(pos<history.size() && history[pos]==id);result.push_back(history[pos++]); };
    auto header=[&](const char* role) {
        take(start);for(auto id:Encode(role))take(id);take(header_end);for(auto id:Encode("\n\n"))take(id);
    };
    while(pos<history.size()) {
        if(profile.style==ChatStyle::DeepSeek)take(start);else header("user");
        const auto user_end=profile.style==ChatStyle::DeepSeek?assistant:end;
        while(pos<history.size() && history[pos]!=user_end) {
            (void)Piece(history[pos]);result.push_back(history[pos++]);
        }
        take(user_end);
        if(profile.style!=ChatStyle::DeepSeek)header("assistant");
        const size_t begin=pos;
        while(pos<history.size() && history[pos]!=end) { (void)Piece(history[pos]);++pos; }
        Require(pos<history.size());
        auto body=CanonicalAssistant({history.begin()+begin,history.begin()+pos});
        result.insert(result.end(),body.begin(),body.end());take(end);
    }
    return result;
}
}
