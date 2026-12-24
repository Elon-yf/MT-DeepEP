// MUSA build stubs.
//
// The NVSHMEM/TMA translation units (csrc/kernels/internode.cu and
// internode_ll.cu) are excluded from the MUSA configuration, but the Python
// binding still exposes the entry points they define. Provide those symbols so
// the module links, and fail loudly if a caller actually reaches one.

#include "kernels/api.cuh"
#include "kernels/moonep_transport.cuh"

#include <stdexcept>

namespace deep_ep::internode {

int get_source_meta_bytes() {
    // Matches the CUDA definition; no internode path is built for MUSA.
    return sizeof(int64_t);
}

void launch_balanced_expert_ack(
        const BalancedExpertTransportContext& context,
        int rank,
        int num_channels,
        cudaStream_t stream) {
    (void)context;
    (void)rank;
    (void)num_channels;
    (void)stream;
    throw std::runtime_error(
            "launch_balanced_expert_ack is unavailable in the MUSA build "
            "(the NVSHMEM/TMA transport translation units are excluded)");
}

void launch_balanced_expert_transport(
        const BalancedExpertTransportContext& context,
        int rank,
        int num_channels,
        cudaStream_t stream) {
    (void)context;
    (void)rank;
    (void)num_channels;
    (void)stream;
    throw std::runtime_error(
            "launch_balanced_expert_transport is unavailable in the MUSA build "
            "(the NVSHMEM/TMA transport translation units are excluded)");
}

} // namespace deep_ep::internode
