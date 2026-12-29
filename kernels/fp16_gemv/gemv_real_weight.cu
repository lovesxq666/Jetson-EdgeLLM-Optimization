#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(x) do { \
    if ((x) != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error\n"); \
        exit(1); \
    } \
} while (0)

constexpr int K = 2048;
constexpr int N = 151936;

__global__ void init_data(half* p, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned int h = (unsigned int)i * 747796405u + 2891336453u;
        h ^= h >> 16;
        float v = ((int)(h % 2001u) - 1000) / 10000.0f;
        p[i] = __float2half(v);
    }
}

__global__ void naive_gemv(
    const half* W,
    const half* x,
    float* y,
    int k,
    int n
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n) {
        float sum = 0.0f;

        for (int j = 0; j < k; ++j) {
            sum += __half2float(W[(size_t)row * k + j])
                 * __half2float(x[j]);
        }

        y[row] = sum;
    }
}


__global__ void half2_gemv(
    const half* W,
    const half* x,
    float* y,
    int k,
    int n
) {
    int lane = threadIdx.x % 32;

    int row =
        blockIdx.x * (blockDim.x / 32)
        + threadIdx.x / 32;

    if (row >= n) return;

    const half2* w2 =
        reinterpret_cast<const half2*>(
            W + (size_t)row * k
        );

    const half2* x2 =
        reinterpret_cast<const half2*>(x);

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int j = lane; j < k / 2; j += 32) {
        float2 w = __half22float2(w2[j]);
        float2 v = __half22float2(x2[j]);

        sum0 = fmaf(w.x, v.x, sum0);
        sum1 = fmaf(w.y, v.y, sum1);
    }

    float sum = sum0 + sum1;

    for (int offset = 16;
         offset > 0;
         offset /= 2) {
        sum += __shfl_down_sync(
            0xffffffff, sum, offset
        );
    }

    if (lane == 0)
        y[row] = sum;
}

template<typename F>
float benchmark(F fn, int warmup = 5, int iterations = 30) {
    for (int i = 0; i < warmup; ++i)
        fn();

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; ++i)
        fn();

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms / iterations;
}

int main() {
    half *W, *x;
    float *y_ref, *y_cuda;

    size_t count = (size_t)N * K;
    size_t bytes = count * sizeof(half);

    CUDA_CHECK(cudaMalloc(&W, bytes));
    CUDA_CHECK(cudaMalloc(&x, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&y_ref, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y_cuda, N * sizeof(float)));

    
    {
        FILE* fp = fopen(
            "results/real_weight/weight_fp16.bin", "rb"
        );

        if (!fp) {
            fprintf(stderr, "Cannot open weight file\n");
            return 3;
        }

        std::vector<half> host_weight(count);

        size_t loaded = fread(
            host_weight.data(),
            sizeof(half),
            count,
            fp
        );

        fclose(fp);

        if (loaded != count) {
            fprintf(stderr, "Incomplete weight file\n");
            return 4;
        }

        CUDA_CHECK(cudaMemcpy(
            W,
            host_weight.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        printf("Real FP16 weights loaded successfully.\n");
    }

    init_data<<<(K + 255) / 256, 256>>>(x, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    float alpha = 1.0f;
    float beta = 0.0f;

    auto cublas_run = [&]() {
        CUBLAS_CHECK(cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N, 1, K,
            &alpha,
            W, CUDA_R_16F, K,
            x, CUDA_R_16F, K,
            &beta,
            y_ref, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ));
    };

    auto naive_run = [&]() {
        half2_gemv<<<(N + 4 - 1) / 4, 128>>>(
            W, x, y_cuda, K, N
        );
        CUDA_CHECK(cudaGetLastError());
    };

    float cublas_ms = benchmark(cublas_run);
    float naive_ms = benchmark(naive_run);

    std::vector<float> ref(N), out(N);

    CUDA_CHECK(cudaMemcpy(
        ref.data(), y_ref,
        N * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        out.data(), y_cuda,
        N * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    
    int ref_top1 = 0;
    int cuda_top1 = 0;

    for (int i = 1; i < N; ++i) {
        if (ref[i] > ref[ref_top1])
            ref_top1 = i;

        if (out[i] > out[cuda_top1])
            cuda_top1 = i;
    }

    printf("\n===== TOP-1 CHECK =====\n");
    printf("cuBLAS Top-1: %d\n", ref_top1);
    printf("Half2 Top-1: %d\n", cuda_top1);
    printf("Top-1 agreement: %s\n",
           ref_top1 == cuda_top1 ? "PASS" : "FAIL");

double max_error = 0;
    double mse = 0;
    int failed = 0;

    for (int i = 0; i < N; ++i) {
        double err = std::abs((double)ref[i] - out[i]);
        max_error = fmax(max_error, err);
        mse += err * err;

        if ((!std::isfinite(out[i]) || !std::isfinite(ref[i])) ||
            err > 1e-4 + 1e-3 * std::abs(ref[i]))
            failed++;
    }

    printf("===== GEMV CONFIG =====\n");
    printf("K: %d\n", K);
    printf("N: %d\n", N);
    printf("Weight MiB: %.2f\n", bytes / 1048576.0);
    printf("Warmup: 5\n");
    printf("Iterations: 30\n");

    printf("\n===== PERFORMANCE =====\n");
    printf("cuBLAS latency: %.6f ms\n", cublas_ms);
    printf("Half2 CUDA latency: %.6f ms\n", naive_ms);
    printf("cuBLAS effective bandwidth: %.3f GB/s\n",
           bytes / (cublas_ms * 1e6));
    printf("Half2 effective bandwidth: %.3f GB/s\n",
           bytes / (naive_ms * 1e6));

    printf("\n===== CORRECTNESS =====\n");
    printf("Max absolute error: %.9f\n", max_error);
    printf("RMSE: %.9f\n", sqrt(mse / N));
    printf("Failed elements: %d / %d\n", failed, N);
    printf("Correctness: %s\n", failed == 0 ? "PASS" : "FAIL");

    CUBLAS_CHECK(cublasDestroy(handle));

    CUDA_CHECK(cudaFree(W));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y_ref));
    CUDA_CHECK(cudaFree(y_cuda));

    return failed == 0 ? 0 : 2;
}
