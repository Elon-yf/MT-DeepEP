// MUSA route-major balanced dispatch, block 1: local-rank scatter.
// One CTA copies one source token's local replica rows and records a
// transport row so combine can reverse local traffic without IPC.

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"

#ifndef DEEPEP_BALANCED_TOPK
#define DEEPEP_BALANCED_TOPK 8
#endif

namespace deep_ep::internode {
namespace {
constexpr int kTopK = DEEPEP_BALANCED_TOPK;
}

__global__ void balance_local_scatter_kernel(
        const int* route_dst,
        const float* route_weight,
        const int4* x,
        const float* x_scales,
        float* exec_route_weight,
        int4* exec_x,
        float* exec_x_scales,
        int* recv_route_rows,
        int* recv_count,
        int* recv_src_meta,
        int num_tokens, int hidden_int4, int num_scales,
        int scale_token_stride, int scale_row_stride, int nvs, int rank) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= num_tokens)
        return;

    int local_rows[8];
    float local_weights[8];
    int nlocal = 0;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int encoded = ld_nc_global(route_dst + token * kTopK + k);
        const int dest = encoded / nvs;
        if (dest != rank)
            continue;
        local_rows[nlocal] = encoded - dest * nvs;
        local_weights[nlocal] = route_weight[token * kTopK + k];
        ++nlocal;
    }
    if (nlocal == 0)
        return;

    __shared__ int shared_recv;
    if (threadIdx.x == 0)
        shared_recv = atomicAdd(recv_count, 1);
    __syncthreads();
    const int recv_idx = shared_recv;

    if (threadIdx.x == 0) {
        if (recv_src_meta != nullptr) {
            recv_src_meta[recv_idx * 2] = rank;
            recv_src_meta[recv_idx * 2 + 1] = token;
        }
        if (recv_route_rows != nullptr) {
            for (int k = 0; k < kTopK; ++k)
                recv_route_rows[recv_idx * kTopK + k] =
                        k < nlocal ? local_rows[k] : -1;
        }
        for (int i = 0; i < nlocal; ++i)
            exec_route_weight[local_rows[i]] = local_weights[i];
    }

    const auto* src = x + token * hidden_int4;
    for (int i = 0; i < nlocal; ++i) {
        auto* dst = exec_x + local_rows[i] * hidden_int4;
        for (int j = static_cast<int>(threadIdx.x); j < hidden_int4;
             j += static_cast<int>(blockDim.x))
            st_na_global(dst + j, ld_nc_global(src + j));
        if (x_scales != nullptr && exec_x_scales != nullptr) {
            const auto* ss = x_scales +
                    static_cast<std::int64_t>(token) * scale_token_stride;
            // Destination exec_x_scales is packed [nvs, num_scales]. Do not
            // reuse x_scales.stride(1) here; that is the source inner stride
            // and is 1 for a contiguous [S, H/128] tensor.
            auto* ds = exec_x_scales +
                    static_cast<std::int64_t>(local_rows[i]) * num_scales;
            for (int j = static_cast<int>(threadIdx.x); j < num_scales;
                 j += static_cast<int>(blockDim.x))
                ds[j] = ss[j];
        }
    }
}

void balance_local_scatter(
        const int* route_dst, const float* route_weight, const void* x,
        const float* x_scales, float* exec_route_weight, void* exec_x,
        void* exec_x_scales, int* recv_route_rows, int* recv_count,
        int* recv_src_meta, int num_tokens, int hidden_int4, int num_scales,
        int scale_token_stride, int scale_row_stride, int nvs, int rank,
        cudaStream_t stream) {
    constexpr int kThreads = 256;
    SETUP_LAUNCH_CONFIG(num_tokens, kThreads, stream);
    LAUNCH_KERNEL(&cfg, balance_local_scatter_kernel, route_dst, route_weight,
                  reinterpret_cast<const int4*>(x), x_scales, exec_route_weight,
                  reinterpret_cast<int4*>(exec_x),
                  reinterpret_cast<float*>(exec_x_scales), recv_route_rows,
                  recv_count, recv_src_meta, num_tokens, hidden_int4,
                  num_scales, scale_token_stride, scale_row_stride, nvs, rank);
}

}  // namespace deep_ep::internode
