
#include "mytypes.h"
#include <stdio.h>


void setGrid(int n, dim3 &blockDim, dim3 &gridDim)
{

   // set your block dimensions and grid dimensions here
   blockDim.x = BLOCKDIM_X;
   blockDim.y = BLOCKDIM_Y;


   //try bitwise verison to avoid division and modulus and assume TILEDIM_{M,N} are powers of 2
   gridDim.x = (n + TILEDIM_N - 1) >> LOG2_TILEDIM_N;
   gridDim.y = (n + TILEDIM_M - 1) >> LOG2_TILEDIM_M;

   // gridDim.x = (n + TILEDIM_N - 1) / TILEDIM_N;
   // gridDim.y = (n + TILEDIM_M - 1) / TILEDIM_M;

   // // you can overwrite blockDim here if you like.
   // if (n % TILEDIM_N != 0)
   //    gridDim.x++;
   // if (n % TILEDIM_M != 0)
   //    gridDim.y++;
}
