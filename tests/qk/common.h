#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>

inline void need(bool ok,const std::string& message) { if(!ok) throw std::runtime_error(message); }
inline std::string quote(const std::string& s) {
    std::string o="\"";const char* hex="0123456789abcdef";
    for(char raw:s) {
        const auto c=static_cast<unsigned char>(raw);
        if(c=='"'||c=='\\'){o+='\\';o+=static_cast<char>(c);}
        else if(c<32){o+="\\u00";o+=hex[c>>4];o+=hex[c&15];}
        else o+=static_cast<char>(c);
    } return o+'"';
}
inline uint32_t number(const char* s,uint32_t hi=1048576) {
    std::string v(s);need(!v.empty()&&v.find_first_not_of("0123456789")==std::string::npos,"invalid unsigned number");
    const auto n=std::stoull(v);need(n<=hi,"number outside bound");return static_cast<uint32_t>(n);
}
inline void pin(uint32_t cpu) {
    #ifdef _WIN32
    need(cpu<sizeof(DWORD_PTR)*8,"CPU outside process group");
    DWORD_PTR process=0,system=0;need(GetProcessAffinityMask(GetCurrentProcess(),&process,&system)!=0,"affinity query failed");
    const auto mask=DWORD_PTR(1)<<cpu;need((process&mask)!=0,"selected CPU is unavailable");
    need(SetThreadAffinityMask(GetCurrentThread(),mask)!=0,"affinity setting failed");
    need(GetCurrentProcessorNumber()==cpu,"affinity not effective");
    #else
    need(cpu<CPU_SETSIZE,"CPU outside affinity set");cpu_set_t allowed,chosen;CPU_ZERO(&chosen);
    need(sched_getaffinity(0,sizeof(allowed),&allowed)==0 && CPU_ISSET(cpu,&allowed),"selected CPU unavailable");
    CPU_SET(cpu,&chosen);need(sched_setaffinity(0,sizeof(chosen),&chosen)==0 && sched_getcpu()==int(cpu),"affinity not effective");
    #endif
    _mm_setcsr(0x1f80);
}
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
inline void memory(const char* phase){
    #ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX m{};m.cb=sizeof(m);
    need(GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m),sizeof(m))!=0,"memory query failed");
    std::cout<<"{\"event\":\"memory\",\"phase\":"<<quote(phase)<<",\"private_usage\":"<<m.PrivateUsage
      <<",\"peak_pagefile_usage\":"<<m.PeakPagefileUsage<<",\"working_set_size\":"<<m.WorkingSetSize
      <<",\"peak_working_set_size\":"<<m.PeakWorkingSetSize<<"}\n"<<std::flush;
    #else
    struct rusage r{};need(getrusage(RUSAGE_SELF,&r)==0,"memory query failed");
    std::cout<<"{\"event\":\"memory\",\"phase\":"<<quote(phase)
      <<",\"peak_working_set_size\":"<<uint64_t(r.ru_maxrss)*1024
      <<",\"platform\":\"linux\",\"private_usage\":null}\n"<<std::flush;
    #endif
}
inline std::filesystem::path native_path(const std::string& s){
    #ifdef _WIN32
    const int size=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.c_str(),-1,nullptr,0);
    need(size>0,"invalid UTF-8 path");std::wstring w(size,L'\0');
    need(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.c_str(),-1,w.data(),size)>0,"path conversion");w.pop_back();
    auto absolute=std::filesystem::absolute(std::filesystem::path(w)).lexically_normal().wstring();
    if(absolute.rfind(L"\\\\?\\",0)==0)return absolute;
    if(absolute.rfind(L"\\\\",0)==0)return L"\\\\?\\UNC\\"+absolute.substr(2);
    return L"\\\\?\\"+absolute;
    #else
    return std::filesystem::absolute(std::filesystem::path(s)).lexically_normal();
    #endif
}

template<class T> std::vector<T> read_binary(const char* path){
    std::ifstream f(native_path(path),std::ios::binary|std::ios::ate);need(bool(f),"input open failed");
    auto n=f.tellg();need(n>=0&&static_cast<uint64_t>(n)%sizeof(T)==0&&n<=128*1024*1024,"invalid input size");
    std::vector<T> v(static_cast<size_t>(n)/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n);need(bool(f),"input read failed");return v;
}
template<class T> void write_binary(const std::string& path,const std::vector<T>& v){
    std::ofstream f(native_path(path),std::ios::binary);need(bool(f),"output open failed");
    f.write(reinterpret_cast<const char*>(v.data()),static_cast<std::streamsize>(v.size()*sizeof(T)));f.close();need(bool(f),"output write failed");
}
inline uint64_t hash_bytes(const void* p,size_t n){
    auto* b=static_cast<const unsigned char*>(p);uint64_t h=14695981039346656037ULL;
    for(size_t i=0;i<n;++i){h^=b[i];h*=1099511628211ULL;}return h;
}
