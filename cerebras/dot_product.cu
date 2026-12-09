// Clarify the question first
// How big is N, which data type (fp32, bf16 with fp32 accumulation) should use, where the data starts, whether result is deterministic,

// Serial C++
float dot_product(const float* a, const float* b, float c, size_t n)
{
    for(size_t i = 0; i < n; i++)
    {
        c = fmaf(a[i], b[i], c);
    }

    return c;
}

// Memory bound implementation: each element is 2 flops or 8 bytes load, arithmetic intensity is 0.25 flop.byte
// Numerics: A long serial sum in fp32 builds up rounding error. Fix it up with fp64 accumulator, kahan summation or pairwise/tree summation
// A loop-carried dependency limits ILP: 4-8 independent accumulators so the FMAs can overlap.
// Iteration i+1 cannot execute its famf until iteration i finishes writing the new value of c
// Modern CPUs can start 2 FMAs per cycle even though single FMA takes 4 cycles to finish

float dot_product_loop_carried_dependency_removal(const float* a, const float* b, float c, size_t n)
{
    float c0 = c;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    size_t i = 0;

    for(; i + 3 < n; i += 4)
    {
        c0 = fmaf(a[i], b[i], c0);
        c1 = fmaf(a[i+1], b[i+1], c1);
        c2 = fmaf(a[i+2], b[i+2], c2);
        c3 = fmaf(a[i+3], b[i+3], c3);
    }

    c = (c0 + c1) + (c2 + c3);

    for(; i < n; i++)
    {
        c = fmaf(a[i], b[i], c);
    }

    return c;
}

// cuda implementation (one thread per element)
__global__ void dot_product(const float* __restrict__ a, const float* __restrict__ b, int n, float* c)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if(tid < n)
    {
        float result = a[tid] * b[tid];
        atomicAdd(c, result);
    }

}

// grid stride loop with register accumulator (coarsening)
__global__ void dot_product_coarsening(const float* __restrict__ a, const float* __restrict__ b, int n, float* c)
{
    const float4* a_ptr = reinterpret_cast<const float4*>(a);
    const float4* b_ptr = reinterpret_cast<const float4*>(b);

    int n_vec = n >> 2;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float result = 0.0f;

    for(int i = tid; i < n_vec; i += stride)
    {
        float4 x = a_ptr[i];
        float4 y = b_ptr[i];

        result = fmaf(x.x, y.x, result);
        result = fmaf(x.y, y.y, result);
        result = fmaf(x.z, y.z, result);
        result = fmaf(x.w, y.w, result);
    }

    atomicAdd(c, result);
    
    int tail_start = n_vec << 2;

    for(int i = tail_start + tid; i < n; i += stride)
    {
        result = fmaf(a[i], b[i], result);
    }
    atomicAdd(c, result);
}

constexpr int warpSize = 32;

// warp shuffle reduction to reduce atomic write to one per thread block
__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for(int lane = warpSize >> 1; lane > 0; lane >>= 1 )
    {
        v += __shfl_down_sync(0xffff'ffffu, v, lane);
    }

    return v;
}

__global__ void dot_product_warp_reduce_with_vec(const float* __restrict__ a, const float* __restrict__ b, int n, float* c)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    const __restrict__ float4* a_ptr = reinterpret_cast<const float4*>(a);
    const __restrict__ float4* b_ptr = reinterpret_cast<const float4*>(b);

    int stride = blockDim.x * gridDim.x;
    int n4 = n >> 2;

    float s0 = 0.0f, s1 = 0.0f;


    for(int i = tid; i < n4; i+= stride)
    {
        float4 x = a_ptr[i];
        float4 y = b_ptr[i];
        s0 = fmaf(x.x, y.x, fmaf(x.y, y.y, s0));
        s0 = fmaf(x.z, y.z, fmaf(x.w, y.w, s0));
    }

    for(int i = (n4 << 2) + tid; i < n; i += stride)
        s0 = fmaf(a[i], b[i], s0);
    
    float s = warp_reduce_sum(s0 + s1);

    __shared__ float warp_sums[warpSize];
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    if(lane == 0)
        warp_sums[warp_id] = s0;
    __syncthreads();
    

    if(warp_id == 0)
    {
        s = (lane < blockDim.x / warpSize) ? warp_sums[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if(lane == 0)
            atomicAdd(c, s);
    }
}


