// Implement a program that computes the sum of a 3D subarray of 32-bit integers. 
// You are given an input 3D array `input` of length `N x M x K`, and 
// two depth indices `S_DEP` and `E_DEP` and two row indices `S_ROW` and `E_ROW` and 
// two column indices `S_COL` and `E_COL`. `S_DEP`, `E_DEP`, `S_ROW`, `E_ROW`, `S_COL` and `E_COL` are inclusive, 0-based start and end indices — 
// compute the sum of `input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL]`.

#include <cuda_runtime.h>

constexpr int THREADS_PER_BLOCK = 8;
constexpr int WARP_SIZE = 32;

__device__ int warp_reduce_sum(int val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
__global__ void subarray_sum_3d(const int* __restrict__ input, int* output, int N, int M, int K, int S_DEP, int E_DEP,
                                int S_ROW, int E_ROW, int S_COL, int E_COL)
{
    int sum = 0;

    int base_row = S_ROW + (blockIdx.y * blockDim.y + threadIdx.y);
    int base_col = S_COL + (blockIdx.x * blockDim.x + threadIdx.x);
    int base_dep = S_DEP + (blockIdx.z * blockDim.z + threadIdx.z);

    if (base_row <= E_ROW && base_col <= E_COL && base_dep <= E_DEP) {
    
        sum += input[base_dep * M * K + base_row * K + base_col];
    }

    sum = warp_reduce_sum(sum);

    int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;  \
    if (tid % WARP_SIZE == 0 && sum != 0) {
        atomicAdd(output, sum);
    }

}
// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, int* output, int N, int M, int K, int S_DEP, int E_DEP,
                      int S_ROW, int E_ROW, int S_COL, int E_COL) 
{
    int nRows = E_ROW - S_ROW + 1;
    int nCols = E_COL - S_COL + 1;
    int nDeps = E_DEP - S_DEP + 1;

    dim3 blockDim(THREADS_PER_BLOCK, THREADS_PER_BLOCK, THREADS_PER_BLOCK);
    dim3 gridDim((nCols + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
                 (nRows + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK,
                 (nDeps + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    
    cudaMemsetAsync(output, 0, sizeof(int), 0);

    // launch kernel
    subarray_sum_3d<<<gridDim, blockDim>>>(input, output, N, M, K, S_DEP, E_DEP, S_ROW, E_ROW, S_COL, E_COL);

}
