#include "app/MiciusGGUFParser.h"
#include "text/Tokenizer.h"
#include "text/Conversation.h"
#include "gguf/FileReader.h"
#include "micius_gguf.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <cstring>
#include <stdexcept>
using namespace micius::text;
static void Check(bool ok,const char* message) { if(!ok)throw std::runtime_error(message); }
static std::vector<uint32_t> Read(const char* file) {
    std::ifstream f(file,std::ios::binary);Check(bool(f),"input");
    std::string b{std::istreambuf_iterator<char>(f),{}};Check(b.size()%4==0,"token alignment");
    std::vector<uint32_t> v(b.size()/4);if(!b.empty())std::memcpy(v.data(),b.data(),b.size());return v;
}
static void Write(const char* file,const std::vector<uint32_t>& v) {
    std::ofstream f(file,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*4);f.close();Check(bool(f),"output");
}
static void SameKV(MiciusContext* a,MiciusContext* b,const MiciusConfig* c) {
    auto n=Micius_GetSequenceLengthV1(a);Check(n==Micius_GetSequenceLengthV1(b),"KV length");
    const size_t w=size_t(c->num_kv_heads)*c->head_dim;
    std::vector<float> ak(w),av(w),bk(w),bv(w);
    for(uint32_t l=0;l<c->num_layers;++l)for(uint32_t p=0;p<n;++p)
        Check(Micius_CopyReferenceKVV1(a,l,p,ak.data(),av.data(),w) &&
              Micius_CopyReferenceKVV1(b,l,p,bk.data(),bv.data(),w) && ak==bk && av==bv,"KV contents");
}
static void ConversationCheck(const char* path) {
    const MiciusGGUFParserV1* parsers[]={Micius_LlamaParserV1(),Micius_Qwen2ParserV1()};
    MiciusGGUFOpenOptionsV1 opts{MICIUS_GGUF_FILE_ABI,sizeof(opts),path,nullptr,parsers,2,512};
    auto open=[&]() {
        char error[512]{};auto m=std::unique_ptr<MiciusFileModel,decltype(&Micius_CloseGGUFV1)>(Micius_OpenGGUFV1(&opts,error,sizeof(error)),Micius_CloseGGUFV1);
        if(!m)throw std::runtime_error(error);return m;
    };
    auto active=open(),ref=open();auto a=Micius_FileEngineV1(active.get()),b=Micius_FileEngineV1(ref.get());
    Tokenizer t(micius::gguf::FileReader(*active));Conversation chat(a,512,t);
    std::atomic<bool> cancel=false;std::string output;
    auto emit=[&](std::string_view text){output.append(text);};
    // Controlled synthetic head emits reasoning, a closing marker and an answer.
    auto first=chat.Reply("first",32,cancel,emit);
    Check(first.reason==Finish::End && output=="why</think> OK", "controlled EOS/text");
    auto saved=chat.Tokens();auto rng=chat.RandomState();
    auto canonical=t.ReplayHistory(saved);Check(canonical!=saved,"history rewrite exercised");
    Check(t.ReplayHistory(canonical)==canonical,"canonical history idempotent");
    auto replay=[&]() {
        Check(Micius_ResetEngineV1(b),"reference reset");
        for(auto id:chat.Tokens())Check(Micius_PrefillTokenV1(b,id)==MICIUS_STATE_TOKEN_ACCEPTED,"reference replay");
        SameKV(a,b,Micius_FileConfigV1(active.get()));
    };
    // Cancellation after normalization and after output must retain the old commit.
    cancel=true;Check(chat.Reply("cancel-before",32,cancel,emit).reason==Finish::Interrupted,"cancel before");
    Check(chat.Tokens()==saved && chat.RandomState()==rng,"cancel commit");chat.EnsureClean();replay();
    cancel=false;Check(chat.Reply("cancel-during",32,cancel,[&](std::string_view){cancel=true;}).reason==Finish::Interrupted,"cancel during");
    Check(chat.Tokens()==saved && chat.RandomState()==rng,"cancel output commit");chat.EnsureClean();replay();
    cancel=false;bool threw=false;
    try {chat.Reply(std::string(1000,'x'),1,cancel,emit);}catch(const std::length_error&){threw=true;}
    Check(threw && chat.Tokens()==saved,"capacity rejection");replay();
    output.clear();Check(chat.Reply("next",32,cancel,emit).reason==Finish::End,"second EOS");
    Check(output=="why</think> OK","second output");replay();
    chat.Reset();output.clear();chat.Reply("first",32,cancel,emit);
    Check(chat.Tokens()==saved && chat.RandomState()==rng,"reset parity");replay();
    // Interrupted UTF-8 in a completed limited reply must remain resumable.
    auto body=t.Encode("<think>why</think>");body.push_back(0xe4);body.push_back(0xbd);
    auto canonical_body=t.CanonicalAssistant(body);Check(canonical_body==std::vector<uint32_t>({0xe4,0xbd}),"partial UTF8 history");
    std::cout<<"WP9_CONVERSATION_PASS EOS rewrite KV rollback reset capacity partial-UTF8\n";
}
int main(int argc,char** argv) {
    try {
        if(argc==3 && std::string_view(argv[1])=="conversation") {ConversationCheck(argv[2]);return 0;}
        if(argc!=5)return 2;
        GGUFParser reader(argv[2]);Check(reader.ParseHeaders(),"GGUF header");Tokenizer t(reader);
        Check(t.SupportsChat(),"template unsupported");auto ids=Read(argv[3]);
        if(std::string_view(argv[1])=="history")Write(argv[4],t.ReplayHistory(ids));
        else if(std::string_view(argv[1])=="assistant")Write(argv[4],t.CanonicalAssistant(ids));
        else return 2;
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
