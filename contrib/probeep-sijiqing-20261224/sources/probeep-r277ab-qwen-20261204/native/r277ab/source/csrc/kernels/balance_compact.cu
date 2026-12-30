#include "api.cuh"
#include "exception.cuh"
#include "launch.cuh"

namespace deep_ep::internode {
namespace {

constexpr int kThreads = 256;

__global__ void compact_bf16_rows_kernel(
        const int4* src, int4* dst, const int* row_indices,
        int rows, int hidden_int4) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;
    const int source_row = row_indices[row];
    const int4* source = src + static_cast<int64_t>(source_row) * hidden_int4;
    int4* target = dst + static_cast<int64_t>(row) * hidden_int4;
    for (int col = static_cast<int>(threadIdx.x); col < hidden_int4;
         col += static_cast<int>(blockDim.x))
        target[col] = source[col];
}

__global__ void scatter_bf16_rows_kernel(
        int4* dst, const int4* src, const int* row_indices,
        int rows, int hidden_int4) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;
    const int target_row = row_indices[row];
    const int4* source = src + static_cast<int64_t>(row) * hidden_int4;
    int4* target = dst + static_cast<int64_t>(target_row) * hidden_int4;
    for (int col = static_cast<int>(threadIdx.x); col < hidden_int4;
         col += static_cast<int>(blockDim.x))
        target[col] = source[col];
}

}  // namespace

void compact_bf16_rows(const void* src, void* dst, const int* row_indices,
                       int rows, int hidden, cudaStream_t stream) {
    EP_HOST_ASSERT(src != nullptr && dst != nullptr && row_indices != nullptr);
    EP_HOST_ASSERT(rows >= 0 && hidden > 0 && hidden % 8 == 0);
    dim3 grid(static_cast<unsigned>(rows));
    dim3 block(kThreads);
    compact_bf16_rows_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const int4*>(src),
            reinterpret_cast<int4*>(dst), row_indices, rows, hidden / 8);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_bf16_rows(void* dst, const void* src, const int* row_indices,
                       int rows, int hidden, cudaStream_t stream) {
    EP_HOST_ASSERT(src != nullptr && dst != nullptr && row_indices != nullptr);
    EP_HOST_ASSERT(rows >= 0 && hidden > 0 && hidden % 8 == 0);
    dim3 grid(static_cast<unsigned>(rows));
    dim3 block(kThreads);
    scatter_bf16_rows_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<int4*>(dst),
            reinterpret_cast<const int4*>(src), row_indices, rows, hidden / 8);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace deep_ep::internode
