// MUSA single-server server-local count exchange (scheme B block 2).
//
// Replaces the NVSHMEM internode `balanced_publish_paired_state` for a single
// server: each rank publishes its expert-count row and the two probe
// observations into its own CUDA-IPC control tail, then a local NVLink-domain
// epoch barrier makes every peer row visible before the planner reads it.
// There is no cross-server segment when kNumServers == 1.

#include "configs.cuh"
#include "../moonep_runtime.hpp"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"

namespace deep_ep::internode {
namespace {

template <int kNumRanks>
__device__ __forceinline__ void ipc_epoch_barrier_local_device(
        void* const* peer_base_ptrs, std::int64_t signal_offset,
        int rank, std::uint64_t epoch) {
    const auto thread_id = static_cast<int>(threadIdx.x);
    EP_DEVICE_ASSERT(kNumRanks <= blockDim.x);
    EP_DEVICE_ASSERT(epoch > 0);
    memory_fence();
    __syncthreads();
    if (thread_id < kNumRanks) {
        auto* peer_row = reinterpret_cast<std::uint64_t*>(
                static_cast<std::uint8_t*>(peer_base_ptrs[thread_id]) +
                signal_offset);
#if defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(peer_row + rank) = epoch;
#else
        asm volatile("st.release.sys.global.u64 [%0], %1;"::
                     "l"(peer_row + rank), "l"(epoch) : "memory");
#endif
    }
    __syncthreads();
    if (thread_id < kNumRanks) {
        const auto* own_row = reinterpret_cast<const std::uint64_t*>(
                static_cast<const std::uint8_t*>(peer_base_ptrs[rank]) +
                signal_offset);
        const auto start_time = clock64();
        while (ld_volatile_global(own_row + thread_id) < epoch) {
            if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                printf("balance_local_count IPC barrier timeout rank=%d peer=%d\n",
                       rank, thread_id);
                EP_DEVICE_TRAP();
            }
        }
    }
    __syncthreads();
    memory_fence();
    __syncthreads();
}

__global__ void balance_local_publish_kernel(
        const int* local_counts,                 // [num_experts]
        const moonep::ProbeLocalState* local_probe_state,
        moonep::IpcPlanReserve* symmetric_plan,  // per-rank IPC control tail
        int* gathered_counts,                    // [world_size*num_experts]
        std::uint64_t* gathered_observations,
        std::uint64_t* gathered_dispatch_bytes,
        std::uint64_t* gathered_network_bytes,
        void** buffer_ptrs,
        std::int64_t plan_reserve_offset,
        std::int64_t plan_barrier_offset,
        std::uint64_t publication_epoch,
        int rank) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int nvl_rank = rank % moonep::kRanksPerServer;
    constexpr int kServer = 0;  // kNumServers == 1 for this MUSA path
    auto* own_source = &symmetric_plan->sources[kServer];

    if (thread_id < moonep::kNumExperts / 4)
        reinterpret_cast<int4*>(own_source->counts)[thread_id] =
                reinterpret_cast<const int4*>(local_counts)[thread_id];
    if (thread_id < moonep::kNumProbeKinds) {
        const auto latest = local_probe_state->latest_complete[thread_id];
        if (latest.generation > own_source->observations[thread_id].generation)
            own_source->observations[thread_id] = latest;
    }
    __syncthreads();
    if (thread_id == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint64_t*>(
                &own_source->publication_epoch) = publication_epoch;
    }
    __syncthreads();
    memory_fence();

    auto* reserve = reinterpret_cast<moonep::IpcPlanReserve*>(
            static_cast<std::uint8_t*>(buffer_ptrs[nvl_rank]) +
            plan_reserve_offset);
    for (int index = thread_id;
         index < static_cast<int>(sizeof(moonep::IpcPlanReserve) / sizeof(int4));
         index += static_cast<int>(blockDim.x))
        reinterpret_cast<int4*>(reserve)[index] =
                reinterpret_cast<const int4*>(symmetric_plan)[index];
    __syncthreads();
    memory_fence();
    ipc_epoch_barrier_local_device<moonep::kRanksPerServer>(
            buffer_ptrs, plan_barrier_offset, nvl_rank, publication_epoch * 2);

    for (int index = thread_id;
         index < moonep::kWorldSize * moonep::kNumExperts;
         index += static_cast<int>(blockDim.x)) {
        const int source_rank = index / moonep::kNumExperts;
        const int expert = index % moonep::kNumExperts;
        const int source_lane = source_rank % moonep::kRanksPerServer;
        const auto* source_reserve =
                reinterpret_cast<const moonep::IpcPlanReserve*>(
                        static_cast<const std::uint8_t*>(
                                buffer_ptrs[source_lane]) + plan_reserve_offset);
        gathered_counts[index] = source_reserve->sources[kServer].counts[expert];
    }

    ipc_epoch_barrier_local_device<moonep::kRanksPerServer>(
            buffer_ptrs, plan_barrier_offset, nvl_rank,
            publication_epoch * 2 + 1);
}

}  // namespace

void balanced_publish_paired_state_local(
        const int* local_counts,
        const moonep::ProbeLocalState* local_probe_state,
        moonep::IpcPlanReserve* symmetric_plan,
        int* gathered_counts,
        std::uint64_t* gathered_observations,
        std::uint64_t* gathered_dispatch_bytes,
        std::uint64_t* gathered_network_bytes,
        void** buffer_ptrs,
        std::int64_t plan_reserve_offset,
        std::int64_t plan_barrier_offset,
        std::uint64_t publication_epoch,
        int rank,
        cudaStream_t stream) {
    constexpr int kThreads = 256;
    SETUP_LAUNCH_CONFIG(1, kThreads, stream);
    LAUNCH_KERNEL(&cfg, balance_local_publish_kernel, local_counts,
                  local_probe_state, symmetric_plan, gathered_counts,
                  gathered_observations, gathered_dispatch_bytes,
                  gathered_network_bytes, buffer_ptrs, plan_reserve_offset,
                  plan_barrier_offset, publication_epoch, rank);
}

}  // namespace deep_ep::internode
