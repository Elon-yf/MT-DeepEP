#include "api.cuh"
#include "exception.cuh"
#include "launch.cuh"

namespace deep_ep::internode {
namespace {

constexpr int kThreads = 256;

__global__ void build_m_idx_from_layout_kernel(
        const int* slot_count, const int* slot_begin, int* m_idx,
        int num_rows, int num_groups) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x +
                    static_cast<int>(threadIdx.x);
    if (row >= num_rows)
        return;

    // slot_begin is monotonic. Find the last group whose reserved interval
    // starts at or before this row, then reject alignment padding.
    int lo = 0;
    int hi = num_groups;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (slot_begin[mid] <= row)
            lo = mid + 1;
        else
            hi = mid;
    }
    const int group = lo - 1;
    m_idx[row] = (group >= 0 &&
                  row < slot_begin[group] + slot_count[group])
            ? group : -1;
}

__global__ void build_m_idx_and_valid_rows_kernel(
        const int* slot_count, const int* slot_begin, int* m_idx,
        int* valid_rows, int* valid_count, int num_rows, int num_groups) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x +
                    static_cast<int>(threadIdx.x);
    if (row >= num_rows)
        return;

    int lo = 0;
    int hi = num_groups;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (slot_begin[mid] <= row)
            lo = mid + 1;
        else
            hi = mid;
    }
    const int group = lo - 1;
    const bool valid = group >= 0 &&
                       row < slot_begin[group] + slot_count[group];
    m_idx[row] = valid ? group : -1;
    if (valid)
        valid_rows[atomicAdd(valid_count, 1)] = row;
}

}  // namespace

void build_m_idx_from_layout(const int* slot_count, const int* slot_begin,
                             int* m_idx, int num_rows, int num_groups,
                             cudaStream_t stream) {
    EP_HOST_ASSERT(slot_count != nullptr && slot_begin != nullptr &&
                   m_idx != nullptr);
    EP_HOST_ASSERT(num_rows >= 0 && num_groups > 0);
    const int blocks = (num_rows + kThreads - 1) / kThreads;
    build_m_idx_from_layout_kernel<<<blocks, kThreads, 0, stream>>>(
            slot_count, slot_begin, m_idx, num_rows, num_groups);
    CUDA_CHECK(cudaGetLastError());
}

void build_m_idx_and_valid_rows(const int* slot_count, const int* slot_begin,
                                int* m_idx, int* valid_rows,
                                int* valid_count, int num_rows,
                                int num_groups, cudaStream_t stream) {
    EP_HOST_ASSERT(slot_count != nullptr && slot_begin != nullptr &&
                   m_idx != nullptr && valid_rows != nullptr &&
                   valid_count != nullptr);
    EP_HOST_ASSERT(num_rows >= 0 && num_groups > 0);
    CUDA_CHECK(cudaMemsetAsync(valid_count, 0, sizeof(int), stream));
    const int blocks = (num_rows + kThreads - 1) / kThreads;
    build_m_idx_and_valid_rows_kernel<<<blocks, kThreads, 0, stream>>>(
            slot_count, slot_begin, m_idx, valid_rows, valid_count,
            num_rows, num_groups);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace deep_ep::internode
