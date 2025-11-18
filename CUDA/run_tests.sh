#!/bin/bash

# This script builds the optimized code (no -G flag) and runs it
# for all matrix sizes required by the report template (Section 4.a).

# --- Part 1: Build the OPTIMIZED Kernel ---
echo "--- Building OPTIMIZED version for performance test... ---"
make clean
# Build WITHOUT ncu=1 to enable -O3 optimizations
# We use static_smem=1 because our kernel uses static __shared__ arrays
make static_smem=1 $(cat src_todo_T4/OPTIONS.txt)

if [ $? -ne 0 ]; then
    echo "Build failed. Exiting."
    exit 1
fi

# --- Part 2: Pin Clocks ---
echo ""
echo "--- Pinning GPU clocks... ---"
sudo nvidia-smi -pm 1
sudo nvidia-smi -ac 5001,1590

# --- Part 3: Run Performance Tests ---
echo ""
echo "--- Running performance tests for Section 4.a ---"
echo "N, GFLOPS" > section4_results.csv

# N values from the report table
N_VALUES=(255 256 512 768 1023 1024 1025 2047 2048 2049 4095 4096)
# 8 more values for a total of 20
N_VALUES+=(384 640 1280 1536 1800 2560 3072 3584)

for N in "${N_VALUES[@]}"; do
    # Run ./mmpy, capture output
    output=$(./mmpy -n $N)
    
    # Check for correctness
    if ! echo "$output" | grep -q "answers matched to within"; then
        echo "Test failed for N=$N"
        continue
    fi
    
    # Parse GFLOPS
    gflops=$(echo "$output" | grep "Device computation time" | sed 's/.*\[//; s/ gflops\]//')
    
    if [ -n "$gflops" ]; then
        echo "N: $N, GFLOPS: $gflops"
        echo "$N,$gflops" >> section4_results.csv
    else
        echo "Test failed for N=$N (GFLOPS not found)"
    fi
done

echo "--- All tests complete. Results saved to section4_results.csv ---"
cat section4_results.csv