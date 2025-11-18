#ifndef MYTYPES_H
#define MYTYPES_H

/*
 * HW constraints: T4 GPU
 * Peak BW: 320 GB/s
 * Peak FLOPS: 40SM & 64 cores/SM @ 1.5GHz * 2ops/cycle (MAC) = 7680 GFLOPS
 * ideal q = 7680/320 = 24 ops/byte
 */

// Block Size (Threads per block)
#ifndef BLOCKDIM_X
#define BLOCKDIM_X 32 //power of 2
#endif
#ifndef BLOCKDIM_Y
#define BLOCKDIM_Y 8  //power of 2
#endif

// tilescale (Work per thread)
#ifndef TILESCALE_M
#define TILESCALE_M 8 //C_reg M-dimension
#endif
#ifndef TILESCALE_N
#define TILESCALE_N 4 //C_reg N-dimension
#endif

// K-dimension tile size (Note: This is TILEDIM_K, not TILESCALE_K)
#ifndef TILEDIM_K
#define TILEDIM_K 8  //power of 2
#endif

#define TILEDIM_M (BLOCKDIM_Y * TILESCALE_M) //tile M-dimension (e.g., 8 * 8 = 64)
#define TILEDIM_N (BLOCKDIM_X * TILESCALE_N) //tile N-dimension (e.g., 32 * 4 = 128)

// Helper function macro for log2 (compile-time)? or push to python?
#define LOG2_8 3
#define LOG2_16 4
#define LOG2_32 5
#define LOG2_64 6
#define LOG2_128 7
#define LOG2_256 8

//M Dim, maybe push to pyhton script
#if TILEDIM_M == 64
    #define LOG2_TILEDIM_M 6
    #define MASK_TILEDIM_M 63
#elif TILEDIM_M == 128
    #define LOG2_TILEDIM_M 7
    #define MASK_TILEDIM_M 127
#elif TILEDIM_M == 256
    #define LOG2_TILEDIM_M 8
    #define MASK_TILEDIM_M 255
#else
#endif

//N Dim, maybe push to python script
#if TILEDIM_N == 64
    #define LOG2_TILEDIM_N 6
    #define MASK_TILEDIM_N 63
#elif TILEDIM_N == 128
    #define LOG2_TILEDIM_N 7
    #define MASK_TILEDIM_N 127
#elif TILEDIM_N == 256
    #define LOG2_TILEDIM_N 8
    #define MASK_TILEDIM_N 255
#else
#endif

//K Dim, maybe push to python script
#if TILEDIM_K == 8
    #define LOG2_TILEDIM_K 3
    #define MASK_TILEDIM_K 7
#elif TILEDIM_K == 16
    #define LOG2_TILEDIM_K 4
    #define MASK_TILEDIM_K 15
#elif TILEDIM_K == 32
    #define LOG2_TILEDIM_K 5
    #define MASK_TILEDIM_K 31
#else
#endif

#define TOTAL_THREADS (BLOCKDIM_X * BLOCKDIM_Y)

//total elements to load / total threads
//(TILESCALE_M * TILEDIM_K) / BLOCKDIM_X
#define SA_LOADS_PER_THREAD ((TILEDIM_M * TILEDIM_K) / TOTAL_THREADS)

//(TILEDIM_K * TILESCALE_N) / BLOCKDIM_Y
#define SB_LOADS_PER_THREAD ((TILEDIM_K * TILEDIM_N) / TOTAL_THREADS)


#define PADDING 4
#define SHMEM_A_M TILEDIM_M
#define SHMEM_A_K (TILEDIM_K + PADDING) //Pad K-dim
#define SHMEM_B_K TILEDIM_K
#define SHMEM_B_N (TILEDIM_N + PADDING) //Pad N-dim
 
#endif