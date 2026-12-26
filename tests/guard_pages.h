#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
// Right-aligned payload: its final byte immediately precedes an inaccessible page.
struct GuardPages {
    unsigned char* base=nullptr;
    unsigned char* data=nullptr;
    size_t extent=0;
    explicit GuardPages(size_t bytes) {
#ifdef _WIN32
        SYSTEM_INFO si{};GetSystemInfo(&si);const size_t page=si.dwPageSize;
#else
        const long query=sysconf(_SC_PAGESIZE);if(query<=0)throw std::runtime_error("page size");
        const size_t page=static_cast<size_t>(query);
#endif
        if(!bytes || bytes>SIZE_MAX-3*page)throw std::runtime_error("guard size");
        const size_t n=(bytes+page-1)/page*page;extent=n+2*page;
#ifdef _WIN32
        base=static_cast<unsigned char*>(VirtualAlloc(nullptr,extent,MEM_RESERVE|MEM_COMMIT,PAGE_NOACCESS));
        if(!base)throw std::runtime_error("guard allocation");DWORD old=0;
        if(!VirtualProtect(base+page,n,PAGE_READWRITE,&old)){VirtualFree(base,0,MEM_RELEASE);base=nullptr;throw std::runtime_error("guard protection");}
#else
        void* p=mmap(nullptr,extent,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(p==MAP_FAILED)throw std::runtime_error("guard allocation");base=static_cast<unsigned char*>(p);
        if(mprotect(base+page,n,PROT_READ|PROT_WRITE)){munmap(base,extent);base=nullptr;throw std::runtime_error("guard protection");}
#endif
        data=base+page+n-bytes;
    }
    GuardPages(const GuardPages&)=delete;
    GuardPages& operator=(const GuardPages&)=delete;
    ~GuardPages(){if(base){
#ifdef _WIN32
        VirtualFree(base,0,MEM_RELEASE);
#else
        munmap(base,extent);
#endif
    }}
};
