#!/bin/bash

# param_search.sh
#
# FINAL version. This script:
# 1. Passes compiler paths to 'make' directly to fix the 'C++' bug.
# 2. Compiles ONCE per config for PERFORMANCE (no ncu=1).
# 3. Parses ptxas info from THIS build (the REAL info).
# 4. Validates resources, then runs correctness and performance.
#
# run with sudo:
#   sudo bash param_search.sh

echo "Starting CUDA Parameter Search..."

# HW  Constraints for T4 (g4 instance)
MAX_THREADS_PER_BLOCK=1024
MAX_THREADS_PER_SM=1024 
MAX_REGISTERS_PER_SM=65536
MAX_STATIC_SMEM_PER_SM=49152 # 48KB
BYTES_PER_FLOAT=4
PADDING=4

# Test Config
CORRECTNESS_N=256
PERFORMANCE_N=2048 # Use a larger N for stable performance results

# Search Space
SEARCH_BX=(32)
SEARCH_BY=(8 16)
SEARCH_TM=(4 8)
SEARCH_TN=(4 8 16)
SEARCH_TK=(8 16 32)

COMPILER_VARS="NVCC=/usr/local/cuda-12.9/bin/nvcc C++=/usr/bin/g++ CPLUS_INCLUDE_PATH=/usr/include/openblas"

echo "Pinning GPU clocks..."
# why sudo was needed
nvidia-smi -pm 1 > /dev/null
nvidia-smi -ac 5001,1590 > /dev/null

# result`s file
RESULTS_FILE="param_search_results.csv"
echo "config,gflops,occupancy,regs,smem,params" > $RESULTS_FILE

# Helper function
is_power_of_two() {
    local n=$1
    (( (n & (n - 1)) == 0 && n > 0 ))
}

total_configs=$(( ${#SEARCH_BX[@]} * ${#SEARCH_BY[@]} * ${#SEARCH_TM[@]} * ${#SEARCH_TN[@]} * ${#SEARCH_TK[@]} ))
current_config=0

# grid search 
for bx in "${SEARCH_BX[@]}"; do
for by in "${SEARCH_BY[@]}"; do
for tm in "${SEARCH_TM[@]}"; do
for tn in "${SEARCH_TN[@]}"; do
for tk in "${SEARCH_TK[@]}"; do

    ((current_config++))
    config_name="bx${bx}_by${by}_tm${tm}_tn${tn}_tk${tk}"
    make_flags="bx=$bx by=$by tm=$tm tn=$tn tk=$tk"
    echo ""
    echo "--- [${current_config}/${total_configs}] Testing Config: $config_name ---"

    # HW Limits
    BLOCK_THREADS=$((bx * by))
    if (( BLOCK_THREADS > MAX_THREADS_PER_BLOCK )); then
        echo "SKIPPING: $BLOCK_THREADS threads > $MAX_THREADS_PER_BLOCK limit."
        continue
    fi

    TILEDIM_M=$((by * tm))
    TILEDIM_N=$((bx * tn))
    TILEDIM_K=$tk

    if ! is_power_of_two $TILEDIM_M || ! is_power_of_two $TILEDIM_N || ! is_power_of_two $TILEDIM_K || ! is_power_of_two $bx || ! is_power_of_two $by; then
        echo "SKIPPING: Tile/Block dims (${TILEDIM_M},${TILEDIM_N},${TILEDIM_K}) not power of 2."
        continue
    fi
        
    if (( (TILEDIM_M * TILEDIM_K) % BLOCK_THREADS != 0 )); then
        echo "SKIPPING: sA load (${TILEDIM_M}*${TILEDIM_K} % ${BLOCK_THREADS}) not integer."
        continue
    fi
    if (( (TILEDIM_K * TILEDIM_N) % BLOCK_THREADS != 0 )); then
        echo "SKIPPING: sB load (${TILEDIM_K}*${TILEDIM_N} % ${BLOCK_THREADS}) not integer."
        continue
    fi

    shmem_a=$(( 2 * (TILEDIM_M * (TILEDIM_K + PADDING)) * BYTES_PER_FLOAT ))
    shmem_b=$(( 2 * (TILEDIM_K * (TILEDIM_N + PADDING)) * BYTES_PER_FLOAT ))
    total_shmem=$(( shmem_a + shmem_b ))
    
    if (( total_shmem > MAX_STATIC_SMEM_PER_SM )); then
        echo "SKIPPING: $total_shmem bytes SMEM > $MAX_STATIC_SMEM_PER_SM limit."
        continue
    fi
        
    # Peroframnce check
    echo "Compiling for performance and resource check..."
    make clean > /dev/null
    
    # Pass COMPILER_VARS to make. Compile ONCE without ncu=1.
    COMPILE_STDERR=$(make static_smem=1 $make_flags $COMPILER_VARS 2>&1)
    
    if [[ $? -ne 0 ]]; then
        echo "SKIPPING: Compile failed."
        # echo "$COMPILE_STDERR" # Uncomment for debugging
        continue
    fi

    # ptax parsing for info on HW usage
    PTXAS_INFO=$(echo "$COMPILE_STDERR" | awk \
        '/Compiling entry function ._Z6matMuliPfS_S_./ { found=1 } \
         found && /Used [0-9]+ registers.*, [0-9]+ bytes smem/ { \
             match($0, /Used ([0-9]+) registers.*, ([0-9]+) bytes smem/, arr); \
             print arr[1], arr[2]; \
             found=0; \
             exit; \
         }')
    
    if [[ -z "$PTXAS_INFO" ]]; then
        echo "SKIPPING: Could not parse REAL ptxas info for matMul."
        # echo "$COMPILE_STDERR" # Uncomment for debugging
        continue
    fi

    regs=$(echo $PTXAS_INFO | cut -d' ' -f1)
    smem=$(echo $PTXAS_INFO | cut -d' ' -f2)

    # occupancy check
    regs_per_block=$((regs * BLOCK_THREADS))
    if (( regs_per_block > MAX_REGISTERS_PER_SM )); then
        echo "SKIPPING: {REAL} $regs_per_block registers/block > $MAX_REGISTERS_PER_SM limit."
        continue
    fi

    reg_occupancy_blocks=$(( MAX_REGISTERS_PER_SM / regs_per_block ))
    shmem_occupancy_blocks=$(( MAX_STATIC_SMEM_PER_SM / smem ))
    threads_occupancy_blocks=$(( MAX_THREADS_PER_SM / BLOCK_THREADS ))
    
    # min of occupancy factors
    occupancy=$reg_occupancy_blocks
    if (( $shmem_occupancy_blocks < $occupancy )); then occupancy=$shmem_occupancy_blocks; fi
    if (( $threads_occupancy_blocks < $occupancy )); then occupancy=$threads_occupancy_blocks; fi
    
    echo "VALID (REAL): Regs=$regs, SMEM=$smem, Occupancy=${occupancy} blocks/SM"

    # correctness check
    echo "Running correctness test (N=$CORRECTNESS_N)..."
    CORRECT_OUTPUT=$(./mmpy -n $CORRECTNESS_N 2>&1) 
    
    if echo "$CORRECT_OUTPUT" | grep -q "Cuda error"; then
        echo "SKIPPING: Correctness test FAILED (CUDA Error)."
        echo "$CORRECT_OUTPUT"
        continue
    fi
    if ! echo "$CORRECT_OUTPUT" | grep -q "answers matched"; then
        echo "SKIPPING: Correctness test FAILED (Mismatch)."
        echo "$CORRECT_OUTPUT"
        continue
    fi
    echo "Correctness PASSED."
        
    # performance check
    echo "Running performance test (N=$PERFORMANCE_N)..."
    PERF_OUTPUT=$(./mmpy -n $PERFORMANCE_N 2>&1) # Capture stderr
    
    if echo "$PERF_OUTPUT" | grep -q "Cuda error"; then
        echo "SKIPPING: Performance test FAILED (CUDA Error)."
        echo "$PERF_OUTPUT"
        continue
    fi
    
    gflops=$(echo "$PERF_OUTPUT" | grep "Device computation time" | sed 's/.*\[//; s/ gflops\]//')
    
    if [[ -z "$gflops" ]]; then
        echo "SKIPPING: Could not parse GFLOPS."
        echo "$PERF_OUTPUT"
        continue
    fi
        
    echo "SUCCESS: $gflops GFLOPS"
    echo "$config_name,$gflops,$occupancy,$regs,$smem,\"$make_flags\"" >> $RESULTS_FILE

done; done; done; done; done

# result output
echo ""
echo ""
echo "--- Parameter Search Complete ---"
echo "Results saved to $RESULTS_FILE"

if ! [ -s $RESULTS_FILE ] || [ $(cat $RESULTS_FILE | wc -l) -le 1 ]; then
    echo "No valid configurations were found."
    exit 0
fi

echo ""
echo "--- Top 5 Configurations (by GFLOPS at N=$PERFORMANCE_N) ---"
# Sort by field 2 (gflops), numeric (n), reverse (r). Skip header (tail -n +2).
(head -n 1 $RESULTS_FILE && tail -n +2 $RESULTS_FILE | sort -t',' -k2,2nr) | column -t -s',' | head -n 6

echo ""
BEST_LINE=$(tail -n +2 $RESULTS_FILE | sort -t',' -k2,2nr | head -n 1)
BEST_CONFIG=$(echo "$BEST_LINE" | cut -d',' -f1)
BEST_GFLOPS=$(echo "$BEST_LINE" | cut -d',' -f2)
BEST_PARAMS=$(echo "$BEST_LINE" | cut -d',' -f6)

echo "Best Configuration: $BEST_CONFIG"
echo "Best GFLOPS: $BEST_GFLOPS (at N=$PERFORMANCE_N)"
echo "  -> Params: $BEST_PARAMS"