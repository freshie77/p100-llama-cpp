// Compile with the actual conversion kernels in scope.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <stdexcept>
#define CUDA(op) do { auto e=(op); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)
__global__ void check_transposed(const half * ref, const half * nn, int m, int k, unsigned long long * result) {
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(m)*k;i+=size_t(gridDim.x)*blockDim.x) {
        const size_t row=i/k,col=i%k;
        if(__half_as_ushort(ref[i])!=__half_as_ushort(nn[col*m+row])) atomicAdd(result,1ULL);
        if(!isfinite(__half2float(nn[col*m+row]))) atomicAdd(result+1,1ULL);
    }
}
int main(int argc,char ** argv) {
    try {
        if(argc!=6) throw std::runtime_error("model offset m k type required");
        const size_t offset=std::strtoull(argv[2],nullptr,10);
        const int m=std::atoi(argv[3]),k=std::atoi(argv[4]),type=std::atoi(argv[5]);
        if((type!=12 && type!=14)||m<=0||m%16||k<=0||k%256) throw std::runtime_error("invalid shape/type");
        int devices; CUDA(cudaGetDeviceCount(&devices));
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
        if(devices!=1||prop.pciBusID!=4||prop.major!=6||prop.minor!=0) throw std::runtime_error("primary SM60 only");
        const size_t n=size_t(m)*k,nb=n/QK_K,bytes=nb*(type==12?sizeof(block_q4_K):sizeof(block_q6_K));
        FILE * f=std::fopen(argv[1],"rb");
        if(!f||fseeko(f,offset,SEEK_SET)) throw std::runtime_error("model read failed");
        std::vector<unsigned char> host(bytes);
        if(std::fread(host.data(),1,bytes,f)!=bytes) throw std::runtime_error("model tensor short read");
        std::fclose(f);
        void * src; half * ref,*nn; unsigned long long * count;
        CUDA(cudaMalloc(&src,bytes)); CUDA(cudaMalloc(&ref,n*2)); CUDA(cudaMalloc(&nn,n*2)); CUDA(cudaMalloc(&count,16));
        CUDA(cudaMemcpy(src,host.data(),bytes,cudaMemcpyHostToDevice));
        auto run=[&](bool transposed) {
            if(type==12) {
                if(transposed) gp100_dequantize_q4_K_nn<<<dim3(m/16,k/256),512>>>(static_cast<const block_q4_K *>(src),nn,m,k);
                else gp100_dequantize_q4_K_vector<<<(nb+7)/8,256>>>(src,ref,nb);
            } else {
                if(transposed) gp100_dequantize_q6_K_nn<<<dim3(m/16,k/256),1024>>>(static_cast<const block_q6_K *>(src),nn,m,k);
                else dequantize_block_q6_K<half><<<nb,64>>>(src,ref);
            }
        };
        run(false);run(true); CUDA(cudaMemset(count,0,16));
        check_transposed<<<1024,256>>>(ref,nn,m,k,count);
        unsigned long long bad[2]; CUDA(cudaMemcpy(bad,count,16,cudaMemcpyDeviceToHost));
        cudaEvent_t start,stop; CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&stop));
        std::vector<float> timings[2];
        for(int rep=0;rep<20;++rep) {
            for(int step=0;step<2;++step) {
                const int which=(rep+step)&1;
                CUDA(cudaEventRecord(start));
                for(int j=0;j<10;++j) run(which);
                CUDA(cudaEventRecord(stop));CUDA(cudaEventSynchronize(stop));
                float ms;CUDA(cudaEventElapsedTime(&ms,start,stop));timings[which].push_back(ms/10);
            }
        }
        for(auto & t:timings)std::sort(t.begin(),t.end());
        std::printf("{\"type\":%d,\"m\":%d,\"k\":%d,\"values\":%zu,\"mismatch\":%llu,\"nonfinite\":%llu,\"baseline_ms\":%.6f,\"nn_ms\":%.6f}\n",
            type,m,k,n,bad[0],bad[1],(timings[0][9]+timings[0][10])/2,(timings[1][9]+timings[1][10])/2);
        return bad[0]||bad[1]?2:0;
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
