/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Copyright (c) 2023 MIT HAN Lab
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * reference: https://github.com/mit-han-lab/llm-awq/blob/main/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu
 */

#include "common/checkMacros.h"
#include "dequantize.cuh"
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

#define PACK_FACTOR 8
#define WARP_SIZE 32
#define MEM_ACCESS_SIZE 128

namespace trt_edgellm
{
namespace kernel
{

// Reduce sum within the warp using the tree reduction algorithm.
template <int Num, int WarpSize>
__device__ __forceinline__ static void warp_reduce(half* psum, float (*out_smem)[Num * 4])
{
    // kInterleave = 4
    float fpsum[Num];
#pragma unroll
    for (int i = 0; i < Num; ++i)
    {
        fpsum[i] = static_cast<float>(psum[i]);
    }

#pragma unroll
    for (int i = 0; i < Num; ++i)
    {
        // T0 + T1 + T8 + T9 + T16 + T17 + T24 + T25 (kInterleave = 4)
        fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 16);
        fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 8);
        fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 1);
    }
    __syncthreads();
    int warp = threadIdx.x / WarpSize, lane = threadIdx.x % WarpSize;
    if (lane == 0 || lane == 2 || lane == 4 || lane == 6)
    {
#pragma unroll
        for (int i = 0; i < Num; ++i)
        {
            out_smem[warp][i * 4 + lane / 2] = fpsum[i];
        }
    }
    __syncthreads();
};

__device__ __forceinline__ int make_divisible(int c, int divisor)
{
    return (c + divisor - 1) / divisor;
}

template <int NPerBlock, int Batch, int BlockSize, int GroupSize>
__global__ void gemv_kernel(
    half const* inputs, uint32_t const* weight, half const* scales, half* outputs, int const IC, int const OC)
{
    int const kStride = 64;
    int const kElemsPerThread = MEM_ACCESS_SIZE / 4;
    int const kThreadsNumPerTile = kStride / kElemsPerThread;
    // assert(MEM_ACCESS_SIZE == 128);

    static constexpr int kShuffleBasicTile = 2;
    static constexpr int kShuffleContinous = 4;
    static constexpr int kShuffleStrided = 4;

    constexpr int Num = NPerBlock * Batch;
    constexpr int kInterleave = 4;

    half local_inputs[kElemsPerThread];
    uint32_t local_qweights[MEM_ACCESS_SIZE / 32];
    half half_weight_buffer[kElemsPerThread];
    half dequantized_weight[kElemsPerThread * NPerBlock];
    half local_scale[NPerBlock];

    half psum[Num];
    for (int i = 0; i < Num; ++i)
        psum[i] = static_cast<half>(0.f);

    // extern __shared__ uint8_t shmem[];
    // float(*out_smem)[Num * kInterleave] = reinterpret_cast<float(*)[Num * kInterleave]>(shmem);
    __shared__ float out_smem[BlockSize / WARP_SIZE * 2][Num * kInterleave];

    int const blk_row_offset = blockIdx.x * NPerBlock * kInterleave;
    int const thd_row_offset = (threadIdx.x / kThreadsNumPerTile) % kInterleave;
    int const act_k_offset = threadIdx.x / (kThreadsNumPerTile * kInterleave) * kStride
        + (threadIdx.x % kThreadsNumPerTile) * kElemsPerThread;
    int const group_offset = act_k_offset / GroupSize;
    // TODO: use make_divisible
    uint32_t const* blk_weight_ptr = weight + blk_row_offset * IC / PACK_FACTOR;
    half const* scale_ptr = scales + blk_row_offset + thd_row_offset + group_offset * OC;
    half const* inputs_ptr = inputs + act_k_offset;

    int const act_forward_step = BlockSize * kElemsPerThread / kInterleave;
    int const scale_forward_step = act_forward_step / GroupSize * OC;

    // Main loop iteration, each block completes the outputs for several OCs
    
    uint4 next_w[NPerBlock];
    const int first_k = threadIdx.x * kElemsPerThread;
    const int step_k = BlockSize * kElemsPerThread;

    if (first_k < IC * kInterleave)
    {
#pragma unroll
        for (int idx = 0; idx < NPerBlock; ++idx)
            next_w[idx] = *reinterpret_cast<const uint4*>(
                blk_weight_ptr +
                (idx * kInterleave * IC + first_k) / PACK_FACTOR);
    }

    for (int kk = threadIdx.x * kElemsPerThread; kk < IC * kInterleave; kk += BlockSize * kElemsPerThread)
    {

        uint4 current[NPerBlock];
#pragma unroll
        for (int idx = 0; idx < NPerBlock; ++idx)
            current[idx] = next_w[idx];

        if (kk + step_k < IC * kInterleave)
        {
#pragma unroll
            for (int idx = 0; idx < NPerBlock; ++idx)
                next_w[idx] = *reinterpret_cast<const uint4*>(
                    blk_weight_ptr +
                    (idx * kInterleave * IC + kk + step_k)
                    / PACK_FACTOR);
        }

        static_assert(NPerBlock == 2 && Batch == 1,
                      "V4B benchmark supports M=1 only");

        uint4 decoded[2][4];
        half scales_local[2];

#pragma unroll
        for (int idx = 0; idx < 2; ++idx)
        {
            uint32_t words[4] = {
                current[idx].x,
                current[idx].y,
                current[idx].z,
                current[idx].w
            };

            scales_local[idx] =
                *(scale_ptr + idx * kInterleave);

#pragma unroll
            for (int j = 0; j < 4; ++j)
                dequantize_s4_to_fp16x2(
                    *reinterpret_cast<half2*>(words + j),
                    &decoded[idx][j]);
        }

#pragma unroll
        for (int j = 0; j < kElemsPerThread / 8; ++j)
            *reinterpret_cast<float4*>(local_inputs + j * 8) =
                *reinterpret_cast<const float4*>(
                    inputs_ptr + j * 8);

#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int y = (i * 4 + j) * 2;

                half2 w0 = __hmul2(
                    reinterpret_cast<half2*>(&decoded[0][j])[i],
                    __half2half2(scales_local[0]));

                half2 w1 = __hmul2(
                    reinterpret_cast<half2*>(&decoded[1][j])[i],
                    __half2half2(scales_local[1]));

                half2 wlo = __halves2half2(w0.x, w1.x);
                half2 whi = __halves2half2(w0.y, w1.y);

                (*reinterpret_cast<half2*>(psum)) = __hfma2(
                    wlo, __half2half2(local_inputs[y]), (*reinterpret_cast<half2*>(psum)));

                (*reinterpret_cast<half2*>(psum)) = __hfma2(
                    whi, __half2half2(local_inputs[y + 1]), (*reinterpret_cast<half2*>(psum)));
            }
        }

        inputs_ptr += act_forward_step;
        scale_ptr += scale_forward_step;

    }

    warp_reduce<Num, WARP_SIZE>(psum, out_smem);

    // Num * Interleave = batch * NPerBlock * Interleave -> 1 thread_block write back num
    for (int i = threadIdx.x; i < Num * kInterleave; i += BlockSize)
    {
        int batch_idx = i / (NPerBlock * kInterleave);
        int oc_idx = i % (NPerBlock * kInterleave);
        float acc = 0.f;
        for (int j = 0; j < BlockSize / WARP_SIZE; ++j)
        {
            acc += out_smem[j][i];
        }
        outputs[batch_idx * OC + blk_row_offset + oc_idx] = static_cast<half>(acc);
    }
}

void gemv_forward_cuda_new(half const* in_feats, int8_t const* weights_device, half const* scaling_factors,
    half* out_feats, int m, int n, int k, int group_size, cudaStream_t stream)
{
    auto kernel = reinterpret_cast<uint32_t const*>(weights_device);
    static constexpr int N_PER_BLOCK = 2;
    static constexpr int K_INTERLEAVE = 4;
    static constexpr int BLOCK_SIZE = 512;

    dim3 num_blocks(n / N_PER_BLOCK / K_INTERLEAVE);
    dim3 num_threads(BLOCK_SIZE);

    ELLM_CHECK(group_size == 128,
        "Unsupported group size " + std::to_string(group_size) + " for gemv kernel; only 128 is supported.");
    switch (m)
    {
    case 1:
        gemv_kernel<N_PER_BLOCK, 1, BLOCK_SIZE, 128>
            <<<num_blocks, num_threads, 0, stream>>>(in_feats, kernel, scaling_factors, out_feats, k, n);
        break;
    default: throw std::runtime_error("Unsupported batch size for gemv kernel.\n");
    }
}

} // namespace kernel
} // namespace trt_edgellm