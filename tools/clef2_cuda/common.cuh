#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_TRY(expr) do { cudaError_t err_=(expr); if (err_!=cudaSuccess) throw std::runtime_error(std::string(#expr ": ")+cudaGetErrorString(err_)); } while(0)
#define BLAS_TRY(expr) do { cublasStatus_t err_=(expr); if (err_!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(#expr ": ")+cublasGetStatusString(err_)); } while(0)

namespace clef {
using B = __nv_bfloat16;
struct Entry {
    const void *ptr;
    bool packed=false;
    int dtype=0;
    int location=1;
    size_t count=0;
};
using Table = std::unordered_map<std::string, Entry>;
struct Weights {
    const Table& table;
    std::string prefix;
    const Entry& get(const std::string& name) const {
        auto it=table.find(prefix+name);
        if (it==table.end()) throw std::runtime_error("Missing "+prefix+name);
        return it->second;
    }
    const B* operator()(const std::string& name) const {
        const auto& e=get(name);
        if(e.dtype!=0) throw std::runtime_error("Expected BF16 "+prefix+name);
        return static_cast<const B*>(e.ptr);
    }
    const float* f(const std::string& name) const {
        const auto& e=get(name);
        if(e.dtype!=1) throw std::runtime_error("Expected FP32 "+prefix+name);
        return static_cast<const float*>(e.ptr);
    }
    bool packed(const std::string& name) const {return get(name).packed;}
};
// Two ranks split one record: each runs half the routed experts and one attention KV group, then they trade
// those rows. `swap` sends `send` to the other rank and receives its rows into `recv`, ordered on `stream`.
using Swap=int (*)(void* ctx,const void* send,uint64_t send_bytes,void* recv,uint64_t recv_bytes,void* stream);
struct Split {
    // Expert rows go out in this many pieces, each as soon as its experts finish, on the trade stream.
    static constexpr int pieces=4;
    int rank=0, world=1;
    Swap swap=nullptr;
    void* ctx=nullptr;
    cudaStream_t stream=nullptr;
    cudaEvent_t ready[pieces+1]={};
    Split()=default;
    Split(const Split&)=delete;
    Split& operator=(const Split&)=delete;
    bool on() const {return world==2;}
    void open(int r,Swap s,void* c){
        rank=r; world=2; swap=s; ctx=c;
        if(!stream)CUDA_TRY(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for(auto& e:ready) if(!e)CUDA_TRY(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    }
    ~Split(){
        for(auto e:ready) if(e)cudaEventDestroy(e);
        if(stream)cudaStreamDestroy(stream);
    }
    void trade(const void* send,size_t send_bytes,void* recv,size_t recv_bytes,cudaStream_t on_stream=nullptr) const {
        if(swap(ctx,send,send_bytes,recv,recv_bytes,on_stream)!=0)throw std::runtime_error("Clef-2 rank exchange failed");
    }
    // Trade `piece` on the trade stream once the library's stream has reached this point.
    void trade_after(int piece,const void* send,size_t send_bytes,void* recv,size_t recv_bytes) const {
        CUDA_TRY(cudaEventRecord(ready[piece],nullptr));
        CUDA_TRY(cudaStreamWaitEvent(stream,ready[piece],0));
        trade(send,send_bytes,recv,recv_bytes,stream);
    }
    // The library's stream waits for every trade issued so far.
    void join() const {
        CUDA_TRY(cudaEventRecord(ready[pieces],stream));
        CUDA_TRY(cudaStreamWaitEvent(nullptr,ready[pieces],0));
    }
};
struct Ctx {
    Split split;
    cublasHandle_t blas=nullptr;
    unsigned char *base=nullptr;
    size_t capacity=0, used=0, peak=0;
    Ctx() { BLAS_TRY(cublasCreate(&blas)); }
    explicit Ctx(size_t bytes):Ctx(){reserve(bytes);}
    Ctx(const Ctx&)=delete;
    Ctx& operator=(const Ctx&)=delete;
    ~Ctx(){if(blas)cublasDestroy(blas);if(base)cudaFree(base);}
    void reserve(size_t bytes){
        if(used)throw std::runtime_error("Scratch in use");
        if(bytes<=capacity)return;
        if(base){CUDA_TRY(cudaFree(base));base=nullptr;capacity=0;}
        // Match the 32 MiB cuBLAS workspace because its size affects algorithm choice and BF16 rounding.
        constexpr size_t workspace=32ull<<20;
        CUDA_TRY(cudaMalloc(&base,bytes+workspace));
        BLAS_TRY(cublasSetWorkspace(blas,base+bytes,workspace));
        capacity=bytes;
    }
    size_t mark() const {return used;}
    void rewind(size_t m) {
        if(m>used)throw std::runtime_error("Invalid scratch offset");
        used=m;
    }
    template<class T> T* alloc(size_t count) {
        if(count>(capacity-used)/sizeof(T))throw std::runtime_error("CUDA scratch exhausted at "+std::to_string(used)+" requesting "+std::to_string(count*sizeof(T)));
        T* p=reinterpret_cast<T*>(base+used);
        used=(used+sizeof(T)*count+255)&~size_t(255);
        peak=std::max(peak,used);
        if(used>capacity)throw std::runtime_error("CUDA scratch alignment");
        return p;
    }
    void linear(const B* x,const B* weight,B* out,int m,int n,int k){
        const float alpha=1, beta=0;
        BLAS_TRY(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,
            weight,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&beta,out,CUDA_R_16BF,n,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};
}
