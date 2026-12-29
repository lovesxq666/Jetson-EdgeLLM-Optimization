#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "kernels/int4GroupwiseGemmKernels/int4GroupwiseGemm.h"

namespace trt_edgellm {
namespace kernel {
void gemv_forward_cuda_v1(
    half const*, int8_t const*, half const*,
    half*, int, int, int, int, cudaStream_t);
}
}

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", \
            __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int GROUP = 128;
constexpr int WARMUP = 20;
constexpr int ITERS = 200;

// Forward permutation from official V1 repack.
int permute_k(int k)
{
    int block = k & ~31;
    int offset = k & 31;
    int a = offset >> 3;
    int b = (offset >> 1) & 3;
    int c = offset & 1;

    int p = block + ((((b << 2) | a) << 1) | c);

    constexpr int reorder[8] = {
        0, 4, 1, 5, 2, 6, 3, 7
    };

    return (p & ~7) + reorder[p & 7];
}

// Logical signed INT4 [N,K] -> official packed layout.
std::vector<uint16_t> pack_weights(
    const std::vector<int8_t>& q, int N, int K)
{
    std::vector<uint16_t> packed(
        size_t(N / 4) * K, 0);

    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            int p = permute_k(k);

            size_t word =
                size_t(n / 4) * K
                + (p / 64) * 64
                + (n % 4) * 16
                + (p % 64) / 4;

            int shift = (p % 4) * 4;

            uint16_t value =
                uint16_t(int(q[size_t(n)*K+k]) + 8);

            packed[word] |= value << shift;
        }
    }

    return packed;
}

int main(int argc, char** argv)
{
    if (argc != 5) {
        fprintf(stderr, "Usage: benchmark N K seed\n");
        return 1;
    }

    int N = atoi(argv[1]);
    int K = atoi(argv[2]);
    int seed = atoi(argv[3]);
    int order = atoi(argv[4]);
    int variant = 0;

    if (N <= 0 || K <= 0 ||
        N % 8 != 0 || K % GROUP != 0)
        return 1;

    printf("N=%d K=%d M=1 G=%d SEED=%d\n",
        N, K, GROUP, seed);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-8, 7);
    std::uniform_real_distribution<float>
        xdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float>
        sdist(0.01f, 0.05f);

    std::vector<int8_t> q(size_t(N)*K);
    std::vector<half> x(K);
    std::vector<half> scales(size_t(K/GROUP)*N);
    std::vector<half> output(N);
    std::vector<float> reference(N);

    for (auto& v : q)
        v = int8_t(qdist(rng));

    for (auto& v : x)
        v = __float2half(xdist(rng));

    for (auto& v : scales)
        v = __float2half(sdist(rng));

    auto packed = pack_weights(q, N, K);

    // Verify packed values against logical INT4.
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            int p = permute_k(k);

            size_t word =
                size_t(n / 4) * K
                + (p / 64) * 64
                + (n % 4) * 16
                + (p % 64) / 4;

            int value =
                ((packed[word] >> ((p % 4)*4))
                & 15) - 8;

            if (value != q[size_t(n)*K+k]) {
                fprintf(stderr, "PACK CHECK FAILED\n");
                return 2;
            }
        }
    }

    printf("PACK CHECK PASS\n");

    // FP16 dequantized weights, FP32 accumulation.
    for (int n = 0; n < N; ++n) {
        float sum = 0.0f;

        for (int k = 0; k < K; ++k) {
            float s = __half2float(
                scales[size_t(k/GROUP)*N+n]);

            half w = __float2half(
                float(q[size_t(n)*K+k])*s);

            sum = std::fma(
                __half2float(x[k]),
                __half2float(w), sum);
        }

        reference[n] = sum;
    }

    half *dx, *ds, *dy;
    int8_t* dw;

    size_t wb = packed.size()*sizeof(uint16_t);
    size_t xb = x.size()*sizeof(half);
    size_t sb = scales.size()*sizeof(half);
    size_t yb = output.size()*sizeof(half);

    CHECK(cudaMalloc(&dx, xb));
    CHECK(cudaMalloc(&dw, wb));
    CHECK(cudaMalloc(&ds, sb));
    CHECK(cudaMalloc(&dy, yb));

    CHECK(cudaMemcpy(dx, x.data(), xb,
        cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dw, packed.data(), wb,
        cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ds, scales.data(), sb,
        cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));

    auto launch = [&]() {
        if (variant == 0)
            trt_edgellm::kernel::gemv_forward_cuda_new(
                dx, dw, ds, dy, 1, N, K, GROUP, stream);
        else
            trt_edgellm::kernel::gemv_forward_cuda_v1(
                dx, dw, ds, dy, 1, N, K, GROUP, stream);
        CHECK(cudaPeekAtLastError());
    };

    launch();

    CHECK(cudaMemcpyAsync(
        output.data(), dy, yb,
        cudaMemcpyDeviceToHost, stream));

    CHECK(cudaStreamSynchronize(stream));

    std::vector<half> output_v1(N);
    variant = 1;
    launch();

    CHECK(cudaMemcpyAsync(
        output_v1.data(), dy, yb,
        cudaMemcpyDeviceToHost, stream));

    CHECK(cudaStreamSynchronize(stream));

    int mismatches = 0;
    for (int n = 0; n < N; ++n) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, &output[n], sizeof(a));
        std::memcpy(&b, &output_v1[n], sizeof(b));
        if (a != b) ++mismatches;
    }

    printf("BITWISE_MISMATCH=%d/%d\\n", mismatches, N);

    if (mismatches != 0)
        return 5;

    printf("BITWISE CHECK PASS\\n");

    double max_abs = 0;
    double sum_sq = 0;
    double ref_sq = 0;
    int failed = 0;

    for (int n = 0; n < N; ++n) {
        double got = __half2float(output[n]);
        double ref = reference[n];

        if (!std::isfinite(got) ||
            !std::isfinite(ref)) {
            fprintf(stderr, "NON-FINITE OUTPUT\n");
            return 3;
        }

        double err = std::abs(got-ref);

        max_abs = std::max(max_abs, err);
        sum_sq += err*err;
        ref_sq += ref*ref;

        if (err > 0.1 + 0.1*std::abs(ref))
            ++failed;
    }

    double rmse = std::sqrt(sum_sq/N);
    double rel_l2 =
        std::sqrt(sum_sq/std::max(ref_sq, 1e-30));

    printf("MAX_ABS=%.9g\n", max_abs);
    printf("RMSE=%.9g\n", rmse);
    printf("REL_L2=%.9g\n", rel_l2);
    printf("FAILED=%d/%d\n", failed, N);

    if (failed != 0 || rel_l2 > 0.02) {
        printf("NUMERICAL CHECK FAILED\n");
        return 4;
    }

    printf("NUMERICAL CHECK PASS\n");

    for (int pass = 0; pass < 2; ++pass) {
    variant = (pass + order) % 2;
    printf("VARIANT=V%d\\n", variant);

    for (int i = 0; i < WARMUP; ++i)
        launch();

    CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    std::vector<float> times;

    for (int i = 0; i < ITERS; ++i) {
        CHECK(cudaEventRecord(start, stream));

        launch();

        CHECK(cudaEventRecord(stop, stream));
        CHECK(cudaEventSynchronize(stop));

        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms*1000.0f);
    }

    double mean = 0;

    for (float t : times)
        mean += t;

    mean /= times.size();

    double variance = 0;

    for (float t : times)
        variance += (t-mean)*(t-mean);

    double sd = std::sqrt(
        variance/(times.size()-1));

    double bandwidth =
        double(wb+xb+sb+yb)/(mean*1000.0);

    printf("WEIGHT_BYTES=%zu\n", wb);
    printf("SCALE_BYTES=%zu\n", sb);
    printf("MEAN_US=%.6f\n", mean);
    printf("STD_US=%.6f\n", sd);
    printf("MIN_US=%.6f\n",
        *std::min_element(times.begin(),times.end()));
    printf("MAX_US=%.6f\n",
        *std::max_element(times.begin(),times.end()));
    printf("EFFECTIVE_GBPS=%.6f\n", bandwidth);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    }
    CHECK(cudaStreamDestroy(stream));

    CHECK(cudaFree(dx));
    CHECK(cudaFree(dw));
    CHECK(cudaFree(ds));
    CHECK(cudaFree(dy));

    printf("BENCHMARK PASS\n");
    return 0;
}
