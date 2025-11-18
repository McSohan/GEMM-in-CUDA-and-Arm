// ;-*- mode: c;-*-
// Matrix multiply device code
#include <assert.h>
#include <math.h>
#include "../src/utils.h"
#include "../src/types.h"
#include "mytypes.h"
using namespace std;

#include <stdio.h>

#define TOTAL_BUFFERS 2

#ifdef NAIVE
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {

    int I =  blockIdx.y*blockDim.y + threadIdx.y;
    int J =  blockIdx.x*blockDim.x + threadIdx.x;

    if((I < N) && (J < N)){
        _FTYPE_ _c = 0;
        for (unsigned int k = 0; k < N; k++) {
            _FTYPE_ a = A[I * N + k];
            _FTYPE_ b = B[k * N + J];
            _c += a * b;
        }
        C[I * N + J] = _c;
    }
}

#else
__global__ void matMul(int N, _FTYPE_ *__restrict__ C, _FTYPE_ *__restrict__ A, _FTYPE_ *__restrict__ B) {

    //padded tiled shared mem w/ ILP & SW pipeling
    //two buffers for load-compute overlap
    __shared__ _FTYPE_ sA[TOTAL_BUFFERS][SHMEM_A_M][SHMEM_A_K]; 
    __shared__ _FTYPE_ sB[TOTAL_BUFFERS][SHMEM_B_K][SHMEM_B_N];

    const int tx = threadIdx.x; //0..31
    const int ty = threadIdx.y; //0..7
    const int thread_id = ty * BLOCKDIM_X + tx; //0..255

    const int C_base_m = blockIdx.y * TILEDIM_M;
    const int C_base_n = blockIdx.x * TILEDIM_N;

    _FTYPE_ C_reg[TILESCALE_M][TILESCALE_N] = {{0.0f}};
    
    _FTYPE_ A_reg[TILESCALE_M];
    _FTYPE_ B_reg[TILESCALE_N];


    //start k=0 load offset (TODO handle final tile compute)
    int k_tile = 0;
    int compute_buf = 0;


    //generalized sA loads
    #pragma unroll
    for (int i = 0; i < SA_LOADS_PER_THREAD; ++i) {
        int load_idx = i * TOTAL_THREADS + thread_id;
        int m_load = load_idx >> LOG2_TILEDIM_K; // load_idx / TILEDIM_K
        int k_load = load_idx & MASK_TILEDIM_K;  // load_idx % TILEDIM_K

        int gA_m = C_base_m + m_load;
        int gA_k = k_tile + k_load;
        sA[compute_buf][m_load][k_load] = (gA_m < N && gA_k < N) ? A[gA_m * N + gA_k] : 0.0f;
    }

    //generalized sB loads
    //each thread loops SB_LOADS_PER_THREAD times
    #pragma unroll
    for (int i = 0; i < SB_LOADS_PER_THREAD; ++i) { 
        int load_idx = i * TOTAL_THREADS + thread_id;
        int k_load_b = load_idx >> LOG2_TILEDIM_N; // load_idx / TILEDIM_N
        int n_load_b = load_idx & MASK_TILEDIM_N;  // load_idx % TILEDIM_N

        sB[compute_buf][k_load_b][n_load_b] = (k_tile + k_load_b < N && C_base_n + n_load_b < N) ? B[(k_tile + k_load_b)*N + (C_base_n + n_load_b)] : 0.0f;
    }
    __syncthreads();
    k_tile += TILEDIM_K;


    //K-dim tile looping
    for (; k_tile < N; k_tile += TILEDIM_K) {

        int load_buf = compute_buf;
        compute_buf ^= 1; //toggle buffer index

        //generalized sA loads
        #pragma unroll
        for (int i = 0; i < SA_LOADS_PER_THREAD; ++i) {
            int load_idx = i * TOTAL_THREADS + thread_id;
            int m_load = load_idx >> LOG2_TILEDIM_K;
            int k_load = load_idx & MASK_TILEDIM_K;

            int gA_m = C_base_m + m_load;
            int gA_k = k_tile + k_load;
            sA[compute_buf][m_load][k_load] = (gA_m < N && gA_k < N) ? A[gA_m * N + gA_k] : 0.0f;
        }

        //generalized sB loads
        #pragma unroll
        for (int i = 0; i < SB_LOADS_PER_THREAD; ++i) { 
            int load_idx = i * TOTAL_THREADS + thread_id;
            int k_load_b = load_idx >> LOG2_TILEDIM_N;
            int n_load_b = load_idx & MASK_TILEDIM_N;

            sB[compute_buf][k_load_b][n_load_b] = (k_tile + k_load_b < N && C_base_n + n_load_b < N) ? B[(k_tile + k_load_b)*N + (C_base_n + n_load_b)] : 0.0f;
        }

        #pragma unroll
        for (int k = 0; k < TILEDIM_K; ++k) {
            #pragma unroll
            for (int i=0; i < TILESCALE_M; ++i) A_reg[i] = sA[load_buf][ty * TILESCALE_M + i][k];
            #pragma unroll
            for (int j=0; j < TILESCALE_N; ++j) B_reg[j] = sB[load_buf][k][tx * TILESCALE_N + j];

            #pragma unroll
            for (int i=0; i < TILESCALE_M; ++i) {
                #pragma unroll
                for (int j=0; j < TILESCALE_N; ++j) {
                    C_reg[i][j] += A_reg[i] * B_reg[j];
                }
            }
        }
        __syncthreads();
    }

    //Finish final copmute chunk
    int load_buf = compute_buf; 
    #pragma unroll
    for (int k = 0; k < TILEDIM_K; ++k) {
        #pragma unroll
        for (int i=0; i < TILESCALE_M; ++i) A_reg[i] = sA[load_buf][ty * TILESCALE_M + i][k];
        #pragma unroll
        for (int j=0; j < TILESCALE_N; ++j) B_reg[j] = sB[load_buf][k][tx * TILESCALE_N + j];
        
        #pragma unroll
        for (int i=0; i < TILESCALE_M; ++i) {
            #pragma unroll
            for (int j=0; j < TILESCALE_N; ++j) {
                C_reg[i][j] += A_reg[i] * B_reg[j];
            }
        }
    }



    #pragma unroll
    for (int i=0; i < TILESCALE_M; ++i) {
        int c_m = C_base_m + ty * TILESCALE_M + i;
        #pragma unroll
        for (int j=0; j < TILESCALE_N; ++j) {
            int c_n = C_base_n + tx * TILESCALE_N + j;
            if (c_m < N && c_n < N) {
                C[c_m * N + c_n] = C_reg[i][j];
            }
        }
    }
}
#endif