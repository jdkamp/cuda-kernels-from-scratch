# cuda-kernels-from-scratch

[![build](https://github.com/jdkamp/cuda-kernels-from-scratch/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/jdkamp/cuda-kernels-from-scratch/actions/workflows/build.yml)

While learning GPU programming I implemented the core parallel patterns in CUDA from scratch, testing them and measuring how fast they run. Each file takes one pattern from a basic kernel through optimizations, such as shared memory, thread coarsening and warp-level primitives, and checks and times every stage. 

## Kernels

| File | Pattern | Stages |
|---|---|---|
| [`vec_add.cu`](vec_add.cu) | Vector addition | One thread per element, grid-stride loop, `float4` loads and stores |
| [`matrix_mul.cu`](matrix_mul.cu) | Matrix multiplication | Naive, tiled in shared memory |
| [`reduction.cu`](reduction.cu) | Sum reduction | Simple tree, convergent tree, shared memory, segmented with `atomicAdd`, thread coarsening, warp shuffle |
| [`convolution.cu`](convolution.cu) | 2D convolution | Basic, filter in constant memory, tiled with halo cells |
| [`stencil.cu`](stencil.cu) | 3D 7-point stencil | Basic, shared memory tiles, thread coarsening in z, register tiling |
| [`histogram.cu`](histogram.cu) | Histogram | Global atomics, privatization in shared memory, contiguous and interleaved coarsening, aggregation |
| [`scan.cu`](scan.cu) | Inclusive scan (single block) | Kogge-Stone, double buffering, warp shuffle (scan-scan-add), thread coarsening, register tiling |
| [`filter.cu`](filter.cu) | Filter (stream compaction) | Global atomics, warp-aggregated atomics, block-aggregated atomics with a block scan, thread coarsening, privatization in shared memory |
| [`merge.cu`](merge.cu) | Merge of two sorted arrays | Co-rank with binary search, basic, tiled in shared memory, tiled with coalesced stores |
| [`sort.cu`](sort.cu) | Sorting | Odd-even transposition sort, merge sort, radix sort (single block and multi-block) |

## Results

Measured on a NVIDIA Tesla T4. Each time is the median of 20 runs after one untimed warm-up run, measured with CUDA events around the kernel only, not the copies between host and device.

Bandwidth is the effective bandwidth: the minimum number of bytes the kernel has to read and write, divided by the time. For kernels that do a lot of arithmetic per byte, GFLOP/s is given instead.

### Vector addition

n = 2^24 + 3 floats, 201 MB moved.

| Kernel | Time | Bandwidth |
|---|---|---|
| basic                    | 0.772 ms | 261 GB/s |
| grid-stride (160 blocks) | 0.893 ms | 226 GB/s |
| `float4`                 | 0.807 ms | 250 GB/s |

Vector addition is memory-bound. The basic kernel already reaches 261 GB/s, 82 % of the T4's theoretical peak of 320 GB/s, so 16-byte `float4` accesses have nothing left to gain. The grid-stride loop with only 4 blocks per SM keeps fewer loads in flight and hides memory latency less well.

### Matrix multiplication

1000 × 1000 floats, 2 x 10^9 floating-point operations.

| Kernel | Time | Throughput |
|---|---|---|
| naive           | 4.433 ms | 451 GFLOP/s |
| tiled (16 × 16) | 2.460 ms | 813 GFLOP/s |

Tiling reduces global memory loads by the tile width and makes the kernel 1.8x faster.

### Reduction

n = 2^21 floats (8.4 MB). Stages 1-3 run in a single block and are only checked for correctness, not timed. The first three stages (simple tree, convergent tree, shared memory) run in a single block on 2048 elements and are only checked for correctness, not timed.

| Kernel | Time | Bandwidth |
|---|---|---|
| segmented + `atomicAdd` | 0.144 ms | 58 GB/s |
| thread coarsening       | 0.086 ms | 98 GB/s |
| warp shuffle            | 0.045 ms | 185 GB/s |

Coarsening lets each thread add elements in registers before the tree starts, and warp shuffles replace the last shared-memory steps and their barriers. Together they make the kernel 3.2x faster.

### Convolution

4000 × 3000 float image, 7 × 7 filter (`kFilterRadius = 3`), 96 MB moved, 1.18 x 10^9 floating-point operations.

| Kernel | Time | Throughput |
|---|---|---|
| basic           | 3.266 ms | 360 GFLOP/s |
| constant memory | 2.346 ms | 501 GFLOP/s |
| tiled           | 1.723 ms | 682 GFLOP/s |

Each input pixel is used 49 times, so the kernel does far more work per byte of DRAM traffic than a memory-bound kernel. Moving the filter to constant memory helps, because all threads of a warp read the same filter value, which the constant cache broadcasts in one access. Tiling the image in shared memory makes the kernel 1.9x faster than basic, even though only 26 × 26 of its 32 × 32 threads compute an output.

### 3D stencil

512^3 grid, 7-point stencil, 1.07 GB moved.

| Kernel | Time | Bandwidth |
|---|---|---|
| basic                  | 8.027 ms | 134 GB/s |
| shared memory tiles    | 11.452 ms | 94 GB/s |
| thread coarsening in z | 6.789 ms | 158 GB/s |
| register tiling        | 6.523 ms | 165 GB/s |

The shared-memory version is slower than the basic one. Its 8×8×8 input tile only has 6×6×6 inner points, so 58 % of the threads only load halo cells and never compute, while the basic kernel already gets most of its neighbour reads from the L1 cache. Coarsening in z fixes this with a 2D tile that moves through the grid, and register tiling, which keeps the z neighbours in registers, is the fastest stage at 1.23x the speed of the basic kernel.

### Histogram

n = 2^24 + 3 random lowercase letters and spaces, 7 bins of 4 letters each.

| Kernel | Time | Bandwidth |
|---|---|---|
| global atomics                | 7.987 ms | 2.1 GB/s |
| privatization (shared memory) | 0.679 ms | 24.7 GB/s |
| contiguous coarsening         | 0.606 ms | 27.7 GB/s |
| interleaved coarsening        | 0.373 ms | 44.9 GB/s |
| aggregation                   | 0.414 ms | 40.6 GB/s |

With only 7 bins, all threads compete for the same bins, so the basic kernel is limited by atomic contention. A private histogram per block in shared memory is 11.8x faster. Interleaved coarsening beats contiguous coarsening because neighbouring threads read neighbouring bytes, so loads are coalesced. Aggregation (counting runs of the same bin before one atomic) does not pay off on random text, where runs are short.

### Scan

All stages scan within a single block of 512 threads. Stages 1-3 handle one element per thread (n = 500), stages 4-5 handle eight (n = 4000).

| Kernel | n | Time | Bandwidth |
|---|---|---|---|
| Kogge-Stone                    | 500  | 0.007 ms | 0.54 GB/s |
| Kogge-Stone, double buffering  | 500  | 0.006 ms | 0.65 GB/s |
| warp shuffle (scan-scan-add)   | 500  | 0.005 ms | 0.74 GB/s |
| thread coarsening (three-phase) | 4000 | 0.010 ms | 3.13 GB/s |
| register tiling                | 4000 | 0.007 ms | 4.39 GB/s |

With a single block on one of 40 SMs and at most 16 KB of data, these times are dominated by the kernel launch and do not show the differences between the algorithms.

### Filter

n = 2^24 + 3 random integers in 0-9, keeping the even ones (50 %). All stages are unstable: the order of the output depends on which warp or block gets its atomic first, so the test compares sorted results. Measured in a separate session from the tables above.

| Kernel | Time | Bandwidth |
|---|---|---|
| global atomics                       | 0.866 ms | 116 GB/s |
| warp-aggregated atomics              | 0.993 ms | 101 GB/s |
| block-aggregated atomics (block scan) | 1.360 ms | 74 GB/s |
| + thread coarsening (8 per thread)   | 0.776 ms | 130 GB/s |
| + privatization in shared memory     | 0.442 ms | 228 GB/s |

Warp aggregation by hand brings nothing, because nvcc already aggregates the basic `atomicAdd(count, 1)` per warp. Block aggregation saves more atomics but is slower, because the block scan and barriers cost more than they save. Thread coarsening spreads these costs over 8 elements per thread. The big step is privatization: packing the kept elements in shared memory first makes the global stores coalesced, which alone gives 1.75x and reaches 228 GB/s, close to vector addition.

### Merge

Two sorted arrays of 2^23 + 1 and 2^23 + 5 integers in 0-9, so many equal values test the tie-breaking. 134 MB moved. Every thread finds its part of the two inputs on its own with `co_rank`, a binary search over the output position. Measured in a separate session from the tables above.

| Kernel | Time | Bandwidth |
|---|---|---|
| basic                     | 3.838 ms | 35 GB/s |
| tiled (shared memory)     | 0.795 ms | 169 GB/s |
| tiled + coalesced stores  | 0.738 ms | 182 GB/s |

In the basic kernel every thread runs two binary searches in global memory and reads its parts of the inputs on its own, so neighbouring threads touch addresses far apart. The tiled kernel needs `co_rank` in global memory only twice per block. The whole block then loads tiles of both inputs into shared memory with coalesced loads, and the threads run `co_rank` and the merge on the tiles. That makes it 4.8x faster. Writing the output through shared memory as well makes the stores coalesced and the kernel slightly faster.

### Sort

The two simple stages only work on small inputs, so Mkeys/s (million keys per second) is added for comparison. Merge sort and multi-block radix sort sort the same 2^20 + 3 random keys.

| Kernel | n | Time | Throughput |
|---|---|---|---|
| odd-even, one kernel launch per phase   | 999       | 11.745 ms | 0.09 Mkeys/s |
| radix sort, single block                | 200       | 0.149 ms  | 1.3 Mkeys/s |
| merge sort                              | 2^20 + 3  | 6.035 ms  | 174 Mkeys/s |
| radix sort, multi-block                 | 2^20 + 3  | 2.713 ms  | 386 Mkeys/s |

Odd-even sort needs a host round trip for every pair of phases, so its time is almost only kernel launches and synchronisation. Merge sort sorts tiles of 1024 keys in shared memory with the same odd-even algorithm, one barrier per phase, and then merges neighbouring runs with `co_rank` in a few passes. Radix sort splits the keys by one bit per pass: each block counts its zeros and ones, a scan over all counts gives every block the start of its part of each bucket, and the blocks write their keys there. On the same keys it is 2.2x faster than merge sort.

## Running

Requirements: an NVIDIA GPU and the CUDA toolkit (`nvcc`). Each file is a standalone program:

```
mkdir -p build
nvcc -arch=sm_75 -o build/reduction reduction.cu && ./build/reduction
```

`-arch=sm_75` matches the T4.

