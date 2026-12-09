// Implement a program that computes the maximum sum of any contiguous subarray of length 
// exactly `window_size`. 
// You are given an array `input` of length `N` consisting of 
// 32-bit signed integers, and an integer 

#include <cuda_runtime.h>

// Move the window over the array and calculate max
// Window size can be 1 to 50,000, 
// Map the each window to a block of threads (256) --> 256*256 = 65,536 > 50,000
// First Inclusive Scan and figure out the block sum or window sum -> warpReduce
// Second blockSum and reduce to find the max
// Each block compare with max output atomicMax

constexpr int warpSize = 32;

__device__ __forceinline__ int warpScan(int val)
{
    int laneId = threadIdx.x & (warpSize - 1);

    for(int offset = warpSize / 2; offset > 0; offset >>= 1)
    {
        val += __shfl_up_sync(0xffffffff, val, offset);
    }
    return val;
}

// First just a prefix sum
__global__ void prefix_sum(const int* __restrict__ input, int* __restrict__ blockSum, int N, int window_size)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int nWarps = (N + 31) / 32;

    int val = tid < N ? input[tid] : 0;

    extern __shared__ int warp_totals[];

    val = warpScan(val);

    if(lane_id == 0)
    {
        warp_totals[warp_id] = val;
    }
    __syncthreads();

    if(warp_id == 0)
    {
        int warp_val = lane_id < nWarps ? warp_totals[lane_id] : 0;

        warp_val = warpScan(warp_val);

        if(lane_id == 0)
        {
            blockSum[blockIdx.x] = warp_val;
        }
    }
}

__global__ void max

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int window_size) {

}


    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int window_size) {

}

