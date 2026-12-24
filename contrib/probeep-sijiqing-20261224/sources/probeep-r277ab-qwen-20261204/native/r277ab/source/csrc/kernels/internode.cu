#include <climits>
#include <functional>
#include <optional>

#include "configs.cuh"
#include "buffer.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "moonep_exchange.cuh"
#include "moonep_expert_io.cuh"
#include "moonep_transport.cuh"
#include "utils.cuh"
#include "ibgda_device.cuh"

#include "../moonep_runtime.hpp"

namespace deep_ep {

namespace internode {

extern nvshmem_team_t cpu_rdma_team;

struct SourceMeta {
    int src_rdma_rank, is_token_in_nvl_rank_bits;

    EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS == 8, "Invalid number of maximum NVL peers");

    __forceinline__ SourceMeta() = default;

    // TODO: faster encoding
    __device__ __forceinline__ SourceMeta(int rdma_rank, const bool* is_token_in_nvl_ranks) {
        src_rdma_rank = rdma_rank;
        is_token_in_nvl_rank_bits = is_token_in_nvl_ranks[0];
        #pragma unroll
        for (int i = 1; i < NUM_MAX_NVL_PEERS; ++ i)
            is_token_in_nvl_rank_bits |= is_token_in_nvl_ranks[i] << i;
    }

    __device__ __forceinline__ bool is_token_in_nvl_rank(int nvl_rank) const {
        return (is_token_in_nvl_rank_bits >> nvl_rank) & 1;
    }
};

EP_STATIC_ASSERT(sizeof(SourceMeta) % sizeof(int) == 0, "Invalid size of `SourceMeta`");

int get_source_meta_bytes() {
    return sizeof(SourceMeta);
}

__host__ __device__ __forceinline__
int get_num_bytes_per_token(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights) {
    return static_cast<int>(align(hidden_int4 * sizeof(int4) + sizeof(SourceMeta) + num_scales * sizeof(float) + num_topk_idx * sizeof(int) + num_topk_weights * sizeof(float), sizeof(int4)));
}

__host__ __device__ __forceinline__
std::pair<int, int> get_rdma_clean_meta(int hidden_int4, int num_scales, int num_topk_idx,
                                        int num_topk_weights, int num_rdma_ranks, int num_rdma_recv_buffer_tokens,
                                        int num_channels) {
    // Return `int32_t` offset and count to clean
    return {
        (get_num_bytes_per_token(hidden_int4, num_scales, num_topk_idx, num_topk_weights) * num_rdma_recv_buffer_tokens * num_rdma_ranks * 2 * num_channels) / sizeof(int),
        (NUM_MAX_NVL_PEERS * 2 + 4) * num_rdma_ranks * 2 * num_channels
    };
}

__host__ __device__ __forceinline__
std::pair<int, int> get_nvl_clean_meta(int hidden_int4, int num_scales, int num_topk_idx,
                                       int num_topk_weights, int num_rdma_ranks, int num_nvl_ranks,
                                       int num_nvl_recv_buffer_tokens, int num_channels, bool is_dispatch) {
    // Return `int32_t` offset and to clean
    EP_STATIC_ASSERT(sizeof(SourceMeta) % sizeof(int) == 0, "Invalid size of `SourceMeta`");

    return {
        (num_nvl_recv_buffer_tokens * get_num_bytes_per_token(hidden_int4, num_scales, num_topk_idx, num_topk_weights) * num_nvl_ranks * num_channels) / sizeof(int),
        num_nvl_ranks * (2 * num_rdma_ranks + 2) * num_channels,
    };
}

template <bool kLowLatencyMode>
__forceinline__ __device__ int translate_dst_rdma_rank(const int dst_rdma_rank, const int nvl_rank) {
    return kLowLatencyMode ? (dst_rdma_rank * NUM_MAX_NVL_PEERS + nvl_rank) : dst_rdma_rank;
}

template <bool kLowLatencyMode>
__forceinline__ __device__ void nvshmem_sync_with_same_gpu_idx(const nvshmem_team_t& rdma_team) {
    kLowLatencyMode ? void(nvshmem_sync(rdma_team)) : nvshmem_sync_all();
}

template <int kNumRanks>
__forceinline__ __device__ void ipc_epoch_barrier_local(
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
        while (ld_acquire_sys_global(own_row + thread_id) < epoch) {
            if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                printf("ProbeEP IPC barrier timeout: rank = %d, peer = %d, epoch = %llu\n",
                       rank, thread_id,
                       static_cast<unsigned long long>(epoch));
                trap();
            }
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }
    }
    __syncthreads();
    // Every consumer thread must acquire peer IPC writes before a later
    // kernel reads the published snapshot. An acquire performed by only the
    // epoch-waiting lane is not transferred to the other CTA lanes by
    // __syncthreads alone.
    memory_fence();
    __syncthreads();
}

__device__ __forceinline__ moonep::ProbeObservation latest_probe_observation(
        const moonep::ProbeLocalState* state, int kind) {
    return moonep::latest_complete_probe(state, kind);
}

__device__ __forceinline__ void store_release_system(
        std::uint64_t* pointer, std::uint64_t value) {
#if defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
    __threadfence_system();
    *reinterpret_cast<volatile std::uint64_t*>(pointer) = value;
#else
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :
                 : "l"(pointer), "l"(value)
                 : "memory");
#endif
}

__global__ void balanced_publish_paired_state_kernel(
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
        int rank) {
    const int thread_id = static_cast<int>(threadIdx.x);
    const int warp_id = thread_id / 32;
    const int lane_id = get_lane_id();
    const int server = rank / moonep::kRanksPerServer;
    const int nvl_rank = rank % moonep::kRanksPerServer;
    auto* own_source = &symmetric_plan->sources[server];

    if (thread_id < moonep::kNumExperts / 4)
        reinterpret_cast<int4*>(own_source->counts)[thread_id] =
                reinterpret_cast<const int4*>(local_counts)[thread_id];
    if (thread_id < moonep::kNumProbeKinds) {
        const auto latest = latest_probe_observation(
                local_probe_state, thread_id);
        if (latest.generation > own_source->observations[thread_id].generation)
            own_source->observations[thread_id] = latest;
    }
    __syncthreads();
    if (thread_id == 0)
        store_release_system(&own_source->publication_epoch,
                             publication_epoch);
    __syncthreads();
    memory_fence();

    static_assert(moonep::kNumServers <= 8);
    // One warp owns one independent destination PE/QP. This matters at EP32
    // and EP64, where serial put+quiet through warp 0 inflated planner latency.
    const int remote_server = warp_id;
    if (remote_server < moonep::kNumServers && remote_server != server) {
        // Publish the payload first and its epoch marker last on one RC QP.
        // Observing the exact marker therefore identifies one complete row.
        nvshmemi_ibgda_put_nbi_warp<false>(
                reinterpret_cast<std::uint64_t>(own_source),
                reinterpret_cast<std::uint64_t>(own_source),
                offsetof(moonep::PlanSourceState, publication_epoch),
                remote_server, 0,
                lane_id, 0);
        nvshmemi_ibgda_put_nbi_warp<true>(
                reinterpret_cast<std::uint64_t>(
                        &own_source->publication_epoch),
                reinterpret_cast<std::uint64_t>(
                        &own_source->publication_epoch),
                sizeof(own_source->publication_epoch), remote_server, 0,
                lane_id, 1);
        if (lane_id == 0)
            MOONEP_IBGDA_QUIET(remote_server, 0);
        __syncwarp();
    }
    __syncthreads();
    // Match MoonEP's proven GPU-resident count exchange. The device barrier
    // makes every same-lane payload visible before any PE can recycle a ring
    // slot; an epoch-only poll could accept a newer marker with stale payload.
    if (thread_id == 0)
        nvshmem_sync_all();
    __syncthreads();
    memory_fence();
    __syncthreads();
    if (thread_id < moonep::kNumServers) {
        const auto observed_epoch = ld_acquire_sys_global(
                &symmetric_plan->sources[thread_id].publication_epoch);
        if (observed_epoch != publication_epoch) {
            printf("ProbeEP plan publication epoch mismatch: rank=%d server=%d source_server=%d slot_epoch=%llu expected=%llu\n",
                   rank, server, thread_id,
                   static_cast<unsigned long long>(observed_epoch),
                   static_cast<unsigned long long>(publication_epoch));
            trap();
        }
    }
    __syncthreads();

    auto* reserve = reinterpret_cast<moonep::IpcPlanReserve*>(
            static_cast<std::uint8_t*>(buffer_ptrs[nvl_rank]) +
            plan_reserve_offset);
    for (int index = thread_id;
         index < sizeof(moonep::IpcPlanReserve) / sizeof(int4);
         index += static_cast<int>(blockDim.x))
        reinterpret_cast<int4*>(reserve)[index] =
                reinterpret_cast<const int4*>(symmetric_plan)[index];
    __syncthreads();
    memory_fence();
    ipc_epoch_barrier_local<moonep::kRanksPerServer>(
            buffer_ptrs, plan_barrier_offset, nvl_rank,
            publication_epoch * 2);

    // Snapshot counts before publishing retirement. The planner runs in the
    // next kernel; reading peer IPC reserves there races three-slot reuse by a
    // faster rank. Observations below already follow this snapshot pattern.
    for (int index = thread_id;
         index < moonep::kWorldSize * moonep::kNumExperts;
         index += static_cast<int>(blockDim.x)) {
        const int source_rank = index / moonep::kNumExperts;
        const int expert = index % moonep::kNumExperts;
        const int source_lane = source_rank % moonep::kRanksPerServer;
        const int source_server = source_rank / moonep::kRanksPerServer;
        const auto* source_reserve =
                reinterpret_cast<const moonep::IpcPlanReserve*>(
                        static_cast<const std::uint8_t*>(
                                buffer_ptrs[source_lane]) +
                        plan_reserve_offset);
        gathered_counts[index] =
                source_reserve->sources[source_server].counts[expert];
    }
    if (thread_id < moonep::kWorldSize * moonep::kNumProbeKinds) {
        const int source_rank = thread_id / moonep::kNumProbeKinds;
        const int kind = thread_id % moonep::kNumProbeKinds;
        const int source_lane = source_rank % moonep::kRanksPerServer;
        const int source_server = source_rank / moonep::kRanksPerServer;
        const auto* source_reserve =
                reinterpret_cast<const moonep::IpcPlanReserve*>(
                        static_cast<const std::uint8_t*>(
                                buffer_ptrs[source_lane]) +
                        plan_reserve_offset);
        const auto observation =
                source_reserve->sources[source_server].observations[kind];
        const int observation_index =
                source_rank * moonep::kNumProbeKinds + kind;
        auto* compact = gathered_observations +
                observation_index * moonep::kProbeObservationFields;
        compact[0] = observation.compute_ns;
        compact[1] = observation.network_ns;
        compact[2] = observation.generation;
        compact[3] = observation.valid;
        compact[4] = observation.weight_network_ns;
        compact[5] = observation.weight_bytes;
        compact[6] = observation.current_weight_network_ns;
        compact[7] = observation.current_weight_bytes;
        compact[8] = observation.planned_compute_routes;
        for (int destination_server = 0;
             destination_server < moonep::kNumServers;
             ++destination_server)
            gathered_dispatch_bytes[
                    observation_index * moonep::kNumServers +
                    destination_server] =
                    observation.dispatch_bytes[destination_server];
        gathered_network_bytes[observation_index] =
                observation.network_bytes;
    }
    // The slot may be recycled only after every local rank has consumed all
    // peer rows. A distinct monotonic phase keeps this retirement barrier
    // generation-safe even when faster ranks reach the next planner call.
    ipc_epoch_barrier_local<moonep::kRanksPerServer>(
            buffer_ptrs, plan_barrier_offset, nvl_rank,
            publication_epoch * 2 + 1);
}

template <bool kLowLatencyMode, int kNumRDMARanks, bool kBalancedMode = false>
__global__ void
notify_dispatch(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                const int* num_tokens_per_rdma_rank, int* moe_recv_rdma_counter_mapped,
                const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                const bool* is_token_in_rank, int num_tokens, int num_channels, int expert_alignment,
                const int rdma_clean_offset, const int rdma_num_int_clean,
                const int nvl_clean_offset, const int nvl_num_int_clean,
                int* rdma_channel_prefix_matrix, int* recv_rdma_rank_prefix_sum,
                int* gbl_channel_prefix_matrix, int* recv_gbl_rank_prefix_sum,
                void* rdma_buffer_ptr,
                void** buffer_ptrs, int** barrier_signal_ptrs, int rank,
                const nvshmem_team_t rdma_team,
                moonep::ProbeLocalState* probe_state,
                int probe_kind,
                std::uint64_t probe_generation,
                int dispatch_bytes_per_token) {
    auto sm_id = static_cast<int>(blockIdx.x);
    auto thread_id = static_cast<int>(threadIdx.x), warp_id = thread_id / 32, lane_id = get_lane_id();
    auto num_threads = static_cast<int>(blockDim.x), num_warps = num_threads / 32;

    auto rdma_rank = rank / NUM_MAX_NVL_PEERS, nvl_rank = rank % NUM_MAX_NVL_PEERS;
    auto num_rdma_experts = num_experts / kNumRDMARanks, num_nvl_experts = num_rdma_experts / NUM_MAX_NVL_PEERS;

    if constexpr (kBalancedMode) {
        if (sm_id == 0 && thread_id == 0 && probe_state != nullptr &&
            probe_kind >= 0 && probe_generation > 0) {
            auto* sample = &probe_state->samples[probe_kind]
                    [probe_generation % moonep::kProbeRingSlots];
            if (sample->generation == probe_generation) {
                std::uint64_t remote_bytes = 0;
                for (int server = 0; server < kNumRDMARanks; ++server) {
                    const auto bytes = server == rdma_rank ? 0 :
                            static_cast<std::uint64_t>(
                                    num_tokens_per_rdma_rank[server]) *
                            static_cast<std::uint64_t>(dispatch_bytes_per_token);
                    sample->dispatch_bytes[server] = bytes;
                    remote_bytes += bytes;
                }
                sample->network_bytes = remote_bytes;
            }
        }
    }

    if (sm_id == 0) {
        // Communication with others
        // Global barrier: the first warp does intra-node sync, the second warp does internode sync
        EP_DEVICE_ASSERT(num_warps > 1);
        EP_DEVICE_ASSERT(kNumRDMARanks <= num_threads);

        // waiting for all previous inflight wrs to complete,
        // in case of rewriting cleared rdma_buffer
        auto qps_per_rdma_rank = ibgda_get_state()->num_rc_per_pe * ibgda_get_state()->num_devices_initialized;
        for (int i = thread_id; i < qps_per_rdma_rank * (kNumRDMARanks - 1); i += num_threads) {
            auto dst_rdma_rank = (i / qps_per_rdma_rank + rdma_rank + 1) % kNumRDMARanks;
            auto qp_id = i % qps_per_rdma_rank;
            MOONEP_IBGDA_QUIET(translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), qp_id);
        }
        __syncthreads();

        if (thread_id == 32)
            nvshmem_sync_with_same_gpu_idx<kLowLatencyMode>(rdma_team);
        barrier_block<NUM_MAX_NVL_PEERS, true>(barrier_signal_ptrs, nvl_rank);

        // Balanced transport only exchanges rank counts.  Static DeepEP also
        // exchanges expert counts because it sizes an expert-major receive
        // tensor on the host.
        auto rdma_buffer_ptr_int = static_cast<int*>(rdma_buffer_ptr);
        const int num_rdma_count_fields = NUM_MAX_NVL_PEERS + (kBalancedMode ? 1 : num_rdma_experts + 1);
        auto rdma_recv_num_tokens_mixed = SymBuffer<int>(rdma_buffer_ptr, num_rdma_count_fields, kNumRDMARanks);

        // Clean up for later data dispatch
        EP_DEVICE_ASSERT(rdma_recv_num_tokens_mixed.total_bytes <= rdma_clean_offset * sizeof(int));
        #pragma unroll
        for (int i = thread_id; i < rdma_num_int_clean; i += num_threads)
            rdma_buffer_ptr_int[rdma_clean_offset + i] = 0;

        // Copy to send buffer
        #pragma unroll
        for (int i = thread_id; i < num_ranks; i += num_threads)
            rdma_recv_num_tokens_mixed.send_buffer(i / NUM_MAX_NVL_PEERS)[i % NUM_MAX_NVL_PEERS] = num_tokens_per_rank[i];
        if constexpr (not kBalancedMode) {
            #pragma unroll
            for (int i = thread_id; i < num_experts; i += num_threads)
                rdma_recv_num_tokens_mixed.send_buffer(i / num_rdma_experts)[NUM_MAX_NVL_PEERS + i % num_rdma_experts] = num_tokens_per_expert[i];
        }
        if (thread_id < kNumRDMARanks)
            rdma_recv_num_tokens_mixed.send_buffer(thread_id)[num_rdma_count_fields - 1] = num_tokens_per_rdma_rank[thread_id];
        __syncthreads();

        // Issue send
        // TODO: more light fence or barrier or signaling
        // TODO: overlap EP barrier and NVL cleaning
        for (int i = warp_id; i < kNumRDMARanks; i += num_warps) {
            if (i != rdma_rank) {
                nvshmemi_ibgda_put_nbi_warp<true>(reinterpret_cast<uint64_t>(rdma_recv_num_tokens_mixed.recv_buffer(rdma_rank)),
                                                reinterpret_cast<uint64_t>(rdma_recv_num_tokens_mixed.send_buffer(i)),
                                                num_rdma_count_fields * sizeof(int),
                                                translate_dst_rdma_rank<kLowLatencyMode>(i, nvl_rank), 0, lane_id, 0);
            } else {
                UNROLLED_WARP_COPY(1, lane_id, num_rdma_count_fields,
                                   rdma_recv_num_tokens_mixed.recv_buffer(rdma_rank),
                                   rdma_recv_num_tokens_mixed.send_buffer(i),
                                   ld_volatile_global, st_na_global);
            }
        }
        __syncthreads();

        // Wait previous operations to be finished
        if (thread_id < kNumRDMARanks and thread_id != rdma_rank)
            MOONEP_IBGDA_QUIET(translate_dst_rdma_rank<kLowLatencyMode>(thread_id, nvl_rank), 0);
        __syncthreads();

        // Barrier
        if (thread_id == 0)
            nvshmem_sync_with_same_gpu_idx<kLowLatencyMode>(rdma_team);
        __syncthreads();

        // NVL buffers
        auto nvl_send_buffer = thread_id < NUM_MAX_NVL_PEERS ? buffer_ptrs[thread_id] : nullptr;
        auto nvl_recv_buffer = buffer_ptrs[nvl_rank];
        auto nvl_reduced_num_tokens_per_expert = Buffer<int>(nvl_recv_buffer, kBalancedMode ? 0 : num_rdma_experts).advance_also(nvl_send_buffer);
        auto nvl_send_num_tokens_per_rank = AsymBuffer<int>(nvl_send_buffer, kNumRDMARanks, NUM_MAX_NVL_PEERS);
        auto nvl_send_num_tokens_per_expert = AsymBuffer<int>(nvl_send_buffer, kBalancedMode ? 0 : num_nvl_experts, NUM_MAX_NVL_PEERS);
        auto nvl_recv_num_tokens_per_rank = AsymBuffer<int>(nvl_recv_buffer, kNumRDMARanks, NUM_MAX_NVL_PEERS);
        auto nvl_recv_num_tokens_per_expert = AsymBuffer<int>(nvl_recv_buffer, kBalancedMode ? 0 : num_nvl_experts, NUM_MAX_NVL_PEERS);

        // Clean up for later data dispatch
        auto nvl_buffer_ptr_int = static_cast<int*>(buffer_ptrs[nvl_rank]);
        EP_DEVICE_ASSERT(nvl_reduced_num_tokens_per_expert.total_bytes + nvl_send_num_tokens_per_rank.total_bytes +
                         nvl_send_num_tokens_per_expert.total_bytes <= nvl_clean_offset * sizeof(int));
        #pragma unroll
        for (int i = thread_id; i < nvl_num_int_clean; i += num_threads)
            nvl_buffer_ptr_int[nvl_clean_offset + i] = 0;

        // Reduce number of tokens per expert into the NVL send buffer
        // TODO: may use NVSHMEM reduction
        if constexpr (not kBalancedMode) {
            EP_DEVICE_ASSERT(num_rdma_experts <= num_threads);
            if (thread_id < num_rdma_experts) {
                int sum = 0;
                #pragma unroll
                for (int i = 0; i < kNumRDMARanks; ++ i)
                    sum += rdma_recv_num_tokens_mixed.recv_buffer(i)[NUM_MAX_NVL_PEERS + thread_id];
                nvl_reduced_num_tokens_per_expert[thread_id] = sum;
            }
        }
        __syncthreads();

        // Reduce RDMA received tokens
        if (thread_id == 0) {
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < kNumRDMARanks; ++ i) {
                sum += rdma_recv_num_tokens_mixed.recv_buffer(i)[num_rdma_count_fields - 1];
                recv_rdma_rank_prefix_sum[i] = sum;
            }
            if constexpr (not kBalancedMode)
                while (ld_volatile_global(moe_recv_rdma_counter_mapped) != -1);
            *moe_recv_rdma_counter_mapped = sum;
        }

        // Send numbers of tokens per rank/expert to NVL ranks
        EP_DEVICE_ASSERT(NUM_MAX_NVL_PEERS <= num_threads);
        if (thread_id < NUM_MAX_NVL_PEERS) {
            #pragma unroll
            for (int i = 0; i < kNumRDMARanks; ++ i)
                nvl_send_num_tokens_per_rank.buffer(nvl_rank)[i] = rdma_recv_num_tokens_mixed.recv_buffer(i)[thread_id];
            if constexpr (not kBalancedMode) {
                #pragma unroll
                for (int i = 0; i < num_nvl_experts; ++ i)
                    nvl_send_num_tokens_per_expert.buffer(nvl_rank)[i] = nvl_reduced_num_tokens_per_expert[thread_id * num_nvl_experts + i];
            }
        }
        barrier_block<NUM_MAX_NVL_PEERS>(barrier_signal_ptrs, nvl_rank);

        // Reduce the number of tokens per rank/expert
        EP_DEVICE_ASSERT(num_nvl_experts <= num_threads);
        if (thread_id == 0) {
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < num_ranks; ++ i) {
                int src_rdma_rank = i / NUM_MAX_NVL_PEERS, src_nvl_rank = i % NUM_MAX_NVL_PEERS;
                sum += nvl_recv_num_tokens_per_rank.buffer(src_nvl_rank)[src_rdma_rank];
                recv_gbl_rank_prefix_sum[i] = sum;
            }
            if constexpr (not kBalancedMode)
                while (ld_volatile_global(moe_recv_counter_mapped) != -1);
            *moe_recv_counter_mapped = sum;
        }
        if constexpr (not kBalancedMode) {
            if (thread_id < num_nvl_experts) {
                int sum = 0;
                #pragma unroll
                for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i)
                    sum += nvl_recv_num_tokens_per_expert.buffer(i)[thread_id];
                sum = (sum + expert_alignment - 1) / expert_alignment * expert_alignment;
                while (ld_volatile_global(moe_recv_expert_counter_mapped + thread_id) != -1);
                moe_recv_expert_counter_mapped[thread_id] = sum;
            }
        }

        // Finally barrier
        if (thread_id == 32)
            nvshmem_sync_with_same_gpu_idx<kLowLatencyMode>(rdma_team);
        barrier_block<NUM_MAX_NVL_PEERS>(barrier_signal_ptrs, nvl_rank);
    } else {
        // Calculate meta data
        int dst_rdma_rank = sm_id - 1;
        for (int channel_id = warp_id; channel_id < num_channels; channel_id += num_warps) {
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

            // Iterate over tokens
            int total_count = 0, per_nvl_rank_count[NUM_MAX_NVL_PEERS] = {0};
            for (int64_t i = token_start_idx + lane_id; i < token_end_idx; i += 32) {
                EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS * sizeof(bool) == sizeof(uint64_t), "Invalid number of NVL peers");
                auto is_token_in_rank_uint64 = *reinterpret_cast<const uint64_t*>(is_token_in_rank + i * num_ranks + dst_rdma_rank * NUM_MAX_NVL_PEERS);
                auto is_token_in_rank_values = reinterpret_cast<const bool*>(&is_token_in_rank_uint64);
                #pragma unroll
                for (int j = 0; j < NUM_MAX_NVL_PEERS; ++ j)
                    per_nvl_rank_count[j] += is_token_in_rank_values[j];
                total_count += (is_token_in_rank_uint64 != 0);
            }

            // Warp reduce
            total_count = warp_reduce_sum(total_count);
            #pragma unroll
            for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i)
                per_nvl_rank_count[i] = warp_reduce_sum(per_nvl_rank_count[i]);

            // Write into channel matrix
            if (lane_id == 0) {
                #pragma unroll
                for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i)
                    gbl_channel_prefix_matrix[(dst_rdma_rank * NUM_MAX_NVL_PEERS + i) * num_channels + channel_id] = per_nvl_rank_count[i];
                rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id] = total_count;
            }
        }

        // Calculate prefix sum
        __syncthreads();
        if (thread_id == 0) {
            auto prefix_row = rdma_channel_prefix_matrix + dst_rdma_rank * num_channels;
            #pragma unroll
            for (int i = 1; i < num_channels; ++ i)
                prefix_row[i] += prefix_row[i - 1];
        }

        EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS <= 32, "Invalid number of NVL peers");
        if (thread_id < NUM_MAX_NVL_PEERS) {
            auto prefix_row = gbl_channel_prefix_matrix + (dst_rdma_rank * NUM_MAX_NVL_PEERS + thread_id) * num_channels;
            #pragma unroll
            for (int i = 1; i < num_channels; ++ i)
                prefix_row[i] += prefix_row[i - 1];
        }
    }
}

void balanced_publish_paired_state(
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
    LAUNCH_KERNEL(&cfg, balanced_publish_paired_state_kernel,
                  local_counts, local_probe_state, symmetric_plan,
                  gathered_counts,
                  gathered_observations, gathered_dispatch_bytes,
                  gathered_network_bytes, buffer_ptrs, plan_reserve_offset,
                  plan_barrier_offset, publication_epoch, rank);
}

void notify_dispatch(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                     const int* num_tokens_per_rdma_rank, int* moe_recv_rdma_counter_mapped,
                     const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                     const bool* is_token_in_rank, int num_tokens, int num_channels,
                     int hidden_int4, int num_scales, int num_topk, int expert_alignment,
                     int* rdma_channel_prefix_matrix, int* recv_rdma_rank_prefix_sum,
                     int* gbl_channel_prefix_matrix, int* recv_gbl_rank_prefix_sum,
                     void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                     void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                     int** barrier_signal_ptrs, int rank,
                     cudaStream_t stream, int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                     bool low_latency_mode) {
#define NOTIFY_DISPATCH_LAUNCH_CASE(num_rdma_ranks) { \
    auto notify_dispatch_func = low_latency_mode ? \
        notify_dispatch<true, num_rdma_ranks> : notify_dispatch<false, num_rdma_ranks>; \
    LAUNCH_KERNEL(&cfg, notify_dispatch_func, \
                  num_tokens_per_rank, moe_recv_counter_mapped, num_ranks, \
                  num_tokens_per_rdma_rank, moe_recv_rdma_counter_mapped, \
                  num_tokens_per_expert, moe_recv_expert_counter_mapped, num_experts, \
                  is_token_in_rank, num_tokens, num_channels, expert_alignment, \
                  rdma_clean_meta.first, rdma_clean_meta.second, \
                  nvl_clean_meta.first, nvl_clean_meta.second, \
                  rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, \
                  gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                  rdma_buffer_ptr, \
                  buffer_ptrs, barrier_signal_ptrs, rank, \
                  cpu_rdma_team, nullptr, -1, 0, 0); } break

    constexpr int kNumThreads = 512;
    const auto num_rdma_ranks = num_ranks / NUM_MAX_NVL_PEERS;

    // Get clean meta
    auto rdma_clean_meta = get_rdma_clean_meta(hidden_int4, num_scales, num_topk, num_topk, num_rdma_ranks, num_max_rdma_chunked_recv_tokens, num_channels);
    auto nvl_clean_meta = get_nvl_clean_meta(hidden_int4, num_scales, num_topk, num_topk, num_rdma_ranks, NUM_MAX_NVL_PEERS, num_max_nvl_chunked_recv_tokens, num_channels, true);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);
    EP_HOST_ASSERT(num_rdma_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_nvl_bytes < std::numeric_limits<int>::max());

    // Launch kernel
    SETUP_LAUNCH_CONFIG(1 + num_rdma_ranks, kNumThreads, stream);
    SWITCH_RDMA_RANKS(NOTIFY_DISPATCH_LAUNCH_CASE);
#undef NOTIFY_DISPATCH_LAUNCH_CASE
}

void balanced_notify_dispatch(const int* num_tokens_per_rank,
                              const int* num_tokens_per_rdma_rank,
                              int* recv_count,
                              int* recv_rdma_count,
                              const bool* is_token_in_rank,
                              int num_tokens,
                              int num_channels,
                              int hidden_int4,
                              int num_scales,
                              int* rdma_channel_prefix_matrix,
                              int* recv_rdma_rank_prefix_sum,
                              int* gbl_channel_prefix_matrix,
                              int* recv_gbl_rank_prefix_sum,
                              void* rdma_buffer_ptr,
                              int num_max_rdma_chunked_recv_tokens,
                              void** buffer_ptrs,
                              int num_max_nvl_chunked_recv_tokens,
                              int** barrier_signal_ptrs,
                              int rank,
                              cudaStream_t stream,
                              int64_t num_rdma_bytes,
                              int64_t num_nvl_bytes,
                              moonep::ProbeLocalState* probe_state,
                              int probe_kind,
                              std::uint64_t probe_generation,
                              int dispatch_bytes_per_token) {
    constexpr int kNumRDMARanks = moonep::kNumServers;
    constexpr int kNumThreads = 512;
    constexpr int kNumRanks = kNumRDMARanks * NUM_MAX_NVL_PEERS;
    constexpr int kNumExperts = moonep::kNumExperts;
    constexpr int kNumTopK = 8;

    auto rdma_clean_meta = get_rdma_clean_meta(
        hidden_int4, num_scales, kNumTopK, kNumTopK,
        kNumRDMARanks, num_max_rdma_chunked_recv_tokens, num_channels);
    auto nvl_clean_meta = get_nvl_clean_meta(
        hidden_int4, num_scales, kNumTopK, kNumTopK,
        kNumRDMARanks, NUM_MAX_NVL_PEERS,
        num_max_nvl_chunked_recv_tokens, num_channels, true);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);

    SETUP_LAUNCH_CONFIG(1 + kNumRDMARanks, kNumThreads, stream);
    LAUNCH_KERNEL(&cfg, (notify_dispatch<false, kNumRDMARanks, true>),
                  num_tokens_per_rank, recv_count, kNumRanks,
                  num_tokens_per_rdma_rank, recv_rdma_count,
                  nullptr, nullptr, kNumExperts,
                  is_token_in_rank, num_tokens, num_channels, 1,
                  rdma_clean_meta.first, rdma_clean_meta.second,
                  nvl_clean_meta.first, nvl_clean_meta.second,
                  rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
                  gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                  rdma_buffer_ptr, buffer_ptrs, barrier_signal_ptrs, rank,
                  cpu_rdma_team, probe_state, probe_kind, probe_generation,
                  dispatch_bytes_per_token);
}

// At most 8 RDMA ranks to be sent
constexpr int get_num_topk_rdma_ranks(int num_rdma_ranks) {
    return num_rdma_ranks < 8 ? num_rdma_ranks : 8;
}

namespace {

using moonep::WeightShardDescriptor;

struct alignas(16) ExpertPlanDigest {
    std::uint64_t publication_token;
    std::uint64_t reserved;
};

struct alignas(16) ExpertByteChannelControl {
    ExpertPlanDigest plan_digest[moonep::kWeightRingSlots]
                                [moonep::kNumChannels][moonep::kNumServers];
    // The completion marker is a single RDMA write submitted after all payload
    // WQEs on the same RC QP. Unlike the token ring, Weight is consumed by a
    // later kernel, so its completion must carry an exact generation.
    std::uint64_t tx_epoch[moonep::kWeightRingSlots]
                          [moonep::kNumChannels][moonep::kNumServers];
    std::uint64_t rx_epoch[moonep::kWeightRingSlots]
                          [moonep::kNumChannels][moonep::kNumServers];
    // Credit is returned only after RX materialization. Pending epochs keep
    // local QP ownership until the same transport slot is selected again.
    int ack_epoch[moonep::kWeightRingSlots]
                 [moonep::kNumChannels][moonep::kNumServers];
    std::uint64_t pending_tx_epoch[moonep::kWeightRingSlots]
                                  [moonep::kNumChannels][moonep::kNumServers];
    std::uint64_t pending_ack_epoch[moonep::kWeightRingSlots]
                                   [moonep::kNumChannels][moonep::kNumServers];
    std::uint64_t producer_tail[moonep::kWeightRingSlots]
                               [moonep::kNumChannels];
    std::uint64_t producer_done[moonep::kWeightRingSlots]
                               [moonep::kNumChannels];
    std::uint64_t channel_start_ns[moonep::kWeightRingSlots]
                                  [moonep::kNumChannels];
    std::uint64_t channel_done[moonep::kWeightRingSlots]
                              [moonep::kNumChannels];
    // Weight and Token use the same channel QP. The token sender starts only
    // after all Weight WQEs on this rail have been submitted, preserving strict
    // expert-first ordering without another QP or sender CTA.
    std::uint64_t priority_epoch[moonep::kWeightRingSlots]
                                [moonep::kNumChannels];
    // The normal Dispatch sender CTA contributes all seven producer warps and
    // its coordinator warp to the server-local refill while the paired
    // forwarder CTA drives RDMA Weight. Each worker owns one epoch cell, so the
    // grid can establish Weight-before-Token without a new CTA or reset race.
    std::uint64_t local_copy_epoch[moonep::kWeightRingSlots]
                                  [moonep::kNumChannels][8];
    std::uint64_t local_copy_ready_epoch[moonep::kWeightRingSlots]
                                        [moonep::kNumChannels];
    // Cumulative durations from channel_start_ns. Channel 0 exports all six
    // fields from the one channel with the largest total duration, so report
    // phase differences never mix unrelated channels.
    std::uint64_t channel_phase_ns[moonep::kWeightRingSlots]
                                  [moonep::kNumChannels][6];
};

// Match DeepEP's proven channel count and reuse the seven idle warps in each
// forwarder CTA. QP count is independent of CTA occupancy.
constexpr int kBalancedExpertWorkerWarps = 7;
constexpr int kBalancedExpertProducerWarps =
        kBalancedExpertWorkerWarps - 1;

static_assert(sizeof(ExpertByteChannelControl) <=
              moonep::kSymmetricWeightSignalBytes);

__device__ __forceinline__ std::uint64_t expert_globaltimer_ns() {
    std::uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

template <int kWarpsPerChannel>
__device__ __forceinline__ void run_balanced_local_weight_copy(
        const BalancedExpertTransportContext& context,
        int rank,
        int channel_id,
        int worker_warp,
        int lane_id,
        int num_channels) {
    if (context.expert_slot == nullptr)
        return;
    static_assert(kWarpsPerChannel == 8);
    const int server = rank / moonep::kRanksPerServer;
    const int rank_begin = server * moonep::kRanksPerServer;
    const int global_worker = channel_id * kWarpsPerChannel + worker_warp;
    const int num_workers = num_channels * kWarpsPerChannel;
    const bool telemetry_owner =
            channel_id == 0 && worker_warp == 0 && lane_id == 0;
    const auto local_copy_start_ns = telemetry_owner ?
            expert_globaltimer_ns() : 0;
    std::uint64_t local_copy_bytes = 0;

    // expert_slot is the planner's inverse map [rank, expert]. It avoids the
    // old O(local_experts * local_ranks * replica_slots) search and lets every
    // existing sender warp copy a disjoint vector stripe. A source vector is
    // loaded once and fanned out to all local replicas of that expert.
    for (int local_expert = 0; local_expert < moonep::kLocalExperts;
         ++local_expert) {
        const int expert = rank * moonep::kLocalExperts + local_expert;
        int replica_slots[moonep::kRanksPerServer];
        bool has_replica = false;
        int replica_count = 0;
#pragma unroll
        for (int local = 0; local < moonep::kRanksPerServer; ++local) {
            const int slot = ld_nc_global(
                    context.expert_slot +
                    (rank_begin + local) * moonep::kNumExperts + expert);
            const int replica_slot = slot - moonep::kLocalExperts;
            replica_slots[local] = replica_slot;
            has_replica |= static_cast<unsigned>(replica_slot) <
                    static_cast<unsigned>(moonep::kReplicaSlots);
            replica_count += static_cast<unsigned>(replica_slot) <
                    static_cast<unsigned>(moonep::kReplicaSlots);
        }
        if (!has_replica)
            continue;

        for (int shard_index = 0; shard_index < context.num_shards;
             ++shard_index) {
            const auto shard = context.shard_descriptors[shard_index];
            const auto num_bytes = shard.num_elements * shard.element_bytes;
            if (telemetry_owner)
                local_copy_bytes += num_bytes *
                        static_cast<std::uint64_t>(replica_count);
            EP_DEVICE_ASSERT(num_bytes % sizeof(int4) == 0);
            const auto num_vectors = num_bytes / sizeof(int4);
            const auto* source = reinterpret_cast<const int4*>(
                    shard.master_expert_ptrs[local_expert] +
                    static_cast<std::uint64_t>(context.expert_bank) *
                            shard.home_bank_stride_bytes);
            for (std::uint64_t vector =
                         static_cast<std::uint64_t>(global_worker * 32 + lane_id);
                 vector < num_vectors;
                 vector += static_cast<std::uint64_t>(num_workers * 32)) {
                const auto value = ld_nc_global(source + vector);
#pragma unroll
                for (int local = 0; local < moonep::kRanksPerServer; ++local) {
                    const int replica_slot = replica_slots[local];
                    if (static_cast<unsigned>(replica_slot) >=
                        static_cast<unsigned>(moonep::kReplicaSlots))
                        continue;
                    auto* destination = reinterpret_cast<int4*>(
                            static_cast<std::uint8_t*>(
                                    context.peer_ipc_base_ptrs[local]) +
                            shard.replica_buffer_offset_bytes +
                            static_cast<std::uint64_t>(context.expert_bank) *
                                    shard.replica_bank_stride_bytes +
                            static_cast<std::uint64_t>(replica_slot) *
                                    shard.replica_slot_stride_bytes);
                    st_na_global(destination + vector, value);
                }
            }
        }
    }

    memory_fence();
    auto* control = reinterpret_cast<ExpertByteChannelControl*>(
            context.symmetric_runtime + moonep::kSymmetricWeightSignalOffset);
    if (lane_id == 0)
        store_release_system(
                &control->local_copy_epoch[context.weight_slot][channel_id]
                                                  [worker_warp],
                context.transport_epoch);
    __syncwarp();

    // One already-resident coordinator reduces the 96 worker epochs. All
    // Token workers then wait on one local scalar; no cooperative launch or
    // additional persistent block is required.
    // MUSA: mt_31 cannot annotate a warp-wide predicate used as a loop break
    // condition, so lane 0 scans the epochs serially and the warp converges
    // with __syncwarp; the 96 reads are serialized only on this coordinator
    // warp and stay outside the token hot path.
    if (channel_id == 0 && worker_warp == 0) {
        const auto wait_start = clock64();
        if (lane_id == 0) {
            while (true) {
                bool ready = true;
                for (int index = 0; index < num_workers; ++index) {
                    const int channel = index / kWarpsPerChannel;
                    const int worker = index % kWarpsPerChannel;
                    ready &= ld_acquire_sys_global(
                                     &control->local_copy_epoch[
                                             context.weight_slot][channel][worker]) >=
                            context.transport_epoch;
                }
                if (ready)
                    break;
                if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                    printf("ProbeEP local Weight copy timeout: rank=%d bank=%d slot=%d expected=%llu\n",
                           rank, context.expert_bank, context.weight_slot,
                           static_cast<unsigned long long>(
                                   context.transport_epoch));
                    trap();
                }
            }
        }
        __syncwarp();
        if (lane_id == 0) {
            if (context.telemetry != nullptr) {
                context.telemetry[25] = static_cast<std::int64_t>(
                        expert_globaltimer_ns() - local_copy_start_ns);
                context.telemetry[26] =
                        static_cast<std::int64_t>(local_copy_bytes);
            }
            store_release_system(
                    &control->local_copy_ready_epoch[context.weight_slot][0],
                    context.transport_epoch);
        }
    }
    if (lane_id == 0) {
        const auto wait_start = clock64();
        while (ld_acquire_sys_global(
                       &control->local_copy_ready_epoch[context.weight_slot][0]) <
               context.transport_epoch) {
            if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                printf("ProbeEP local Weight ready timeout: rank=%d channel=%d bank=%d slot=%d expected=%llu\n",
                       rank, channel_id, context.expert_bank,
                       context.weight_slot,
                       static_cast<unsigned long long>(
                               context.transport_epoch));
                trap();
            }
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }
    }
    __syncwarp();
}

__device__ __forceinline__ std::uint64_t expert_range_fingerprint(
        const std::uint8_t* data, std::int64_t bytes,
        int expert, std::int64_t logical_offset) {
    std::uint64_t first = 0;
    std::uint64_t last = 0;
    if (bytes >= static_cast<std::int64_t>(sizeof(std::uint64_t))) {
        first = *reinterpret_cast<const std::uint64_t*>(data);
        last = *reinterpret_cast<const std::uint64_t*>(
                data + bytes - sizeof(std::uint64_t));
    }
    return first ^ (last << 1) ^
            (static_cast<std::uint64_t>(expert) << 48) ^
            static_cast<std::uint64_t>(logical_offset) ^
            static_cast<std::uint64_t>(bytes);
}

__device__ __forceinline__ std::uint64_t expert_plan_fingerprint(
        const BalancedExpertTransportContext& context) {
    std::uint64_t hash = 1469598103934665603ull;
    for (int seed = 0; seed < moonep::kProbeMaxCrossServerSeeds; ++seed) {
        const auto* row =
                context.seed_rows + seed * moonep::kProbeSeedFields;
        for (int field = 0; field < moonep::kProbeSeedFields; ++field) {
            hash ^= static_cast<std::uint64_t>(row[field]);
            hash *= 1099511628211ull;
        }
        for (int rail = 0; rail < moonep::kRanksPerServer; ++rail) {
            hash ^= static_cast<std::uint64_t>(context.seed_rail_bytes[
                    seed * moonep::kRanksPerServer + rail]);
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

__device__ __forceinline__ std::uint64_t expert_plan_publication_token(
        const BalancedExpertTransportContext& context) {
    constexpr std::uint64_t kEpochMix = 0x9e3779b97f4a7c15ull;
    return expert_plan_fingerprint(context) ^
            (context.transport_epoch * kEpochMix);
}

__device__ __forceinline__ void copy_expert_source_to_queue_warp(
        void* source_rank_base,
        const WeightShardDescriptor* shards,
        int num_shards,
        int source_slot,
        int expert_bank,
        std::int64_t logical_offset,
        std::int64_t bytes,
        std::uint8_t* queue,
        int producer_warp,
        int lane_id) {
    constexpr int kWorkerWarps = kBalancedExpertProducerWarps;
    constexpr int kWorkerThreads = kWorkerWarps * 32;
    const int worker_thread = producer_warp * 32 + lane_id;
    std::int64_t shard_begin = 0;
    const std::int64_t logical_end = logical_offset + bytes;
    for (int shard_index = 0; shard_index < num_shards; ++shard_index) {
        const auto shard = shards[shard_index];
        const auto shard_bytes = static_cast<std::int64_t>(
                shard.num_elements * shard.element_bytes);
        const std::int64_t shard_end = shard_begin + shard_bytes;
        const std::int64_t begin = max(logical_offset, shard_begin);
        const std::int64_t end = min(logical_end, shard_end);
        if (begin < end) {
            const std::int64_t within_shard = begin - shard_begin;
            const std::int64_t within_queue = begin - logical_offset;
            const std::int64_t range_bytes = end - begin;
            const auto* source =
                    static_cast<const std::uint8_t*>(source_rank_base) +
                    shard.home_buffer_offset_bytes +
                    static_cast<std::int64_t>(expert_bank) *
                            shard.home_bank_stride_bytes +
                    static_cast<std::int64_t>(source_slot) *
                            shard.home_slot_stride_bytes +
                    within_shard;
            auto* destination = queue + within_queue;
            const auto vector_count = range_bytes / sizeof(int4);
            for (std::int64_t index = worker_thread; index < vector_count;
                 index += kWorkerThreads)
                reinterpret_cast<int4*>(destination)[index] = ld_nc_global(
                        reinterpret_cast<const int4*>(source) + index);
            for (std::int64_t index = vector_count * sizeof(int4) +
                                      worker_thread;
                 index < range_bytes; index += kWorkerThreads)
                destination[index] = ld_nc_global(source + index);
        }
        shard_begin = shard_end;
    }
}

__device__ __forceinline__ void record_weight_probe_stage(
        const BalancedExpertTransportContext& context,
        std::uint64_t tx_bytes,
        std::uint64_t rx_bytes) {
    if (context.probe_state == nullptr || context.probe_kind < 0 ||
        context.probe_generation == 0)
        return;
    auto* sample = &context.probe_state->samples[context.probe_kind]
            [context.probe_generation % moonep::kProbeRingSlots];
    if (sample->generation != context.probe_generation ||
        sample->network_start_ns == 0)
        return;
    const auto weight_bytes = max(tx_bytes, rx_bytes);
    sample->current_weight_network_ns = weight_bytes > 0 ?
            static_cast<std::uint64_t>(context.telemetry[8]) : 0;
    sample->current_weight_bytes = weight_bytes;
    if (weight_bytes > 0) {
        context.probe_state->weight_network_ns[context.probe_kind] =
                static_cast<std::uint64_t>(context.telemetry[8]);
        context.probe_state->weight_bytes[context.probe_kind] = weight_bytes;
    }
    __threadfence_system();
}

__device__ __forceinline__ void run_balanced_expert_warp(
        const BalancedExpertTransportContext& context,
        int rank,
        int channel_id,
        int worker_warp,
        int lane_id,
        int num_channels,
        // CTA-scope named-barrier state of the calling kernel (the MUSA port
        // emulates `bar.sync` with shared memory, so the state must be created
        // by the kernel and handed down; CUDA builds ignore the parameter).
        EpNamedBarrierState& ep_named_barriers) {
#if defined(PROBEEP_MUSA_SKIP_WEIGHT_TRANSPORT)
    // Compile-only candidate: the MUSA 5.2 CFG pass cannot lower the full
    // cross-server weight state machine yet. Keep the token path buildable
    // while the transport is isolated into its own candidate.
    (void)context;
    (void)rank;
    (void)channel_id;
    (void)worker_warp;
    (void)lane_id;
    (void)num_channels;
    (void)ep_named_barriers;
    return;
#else
    constexpr int kWorkerWarps = kBalancedExpertWorkerWarps;
    const int server = rank / moonep::kRanksPerServer;
    const int rail = rank % moonep::kRanksPerServer;
    const int expert_bank = context.expert_bank;
    const int weight_slot = context.weight_slot;
    // The fused planner publishes one globally identical seed count. Exit
    // before allocating channel state or entering a block barrier so the
    // common Attention/no-seed path is only a predicate and one telemetry row.
    if (context.seed_summary[moonep::kProbeSeedSummaryCountOffset] <= 0) {
        if (channel_id == 0 && worker_warp == 0 && lane_id == 0) {
            context.telemetry[0] =
                    static_cast<std::int64_t>(context.plan_generation);
            record_weight_probe_stage(context, 0, 0);
        }
        return;
    }
    const int qp_id = context.qp_base + channel_id;
    EP_DEVICE_ASSERT(expert_bank >= 0 && expert_bank < moonep::kExpertBanks);
    EP_DEVICE_ASSERT(weight_slot >= 0 &&
                     weight_slot < moonep::kWeightRingSlots);
    auto* tx_queue = context.symmetric_runtime +
            moonep::kSymmetricWeightTxOffset +
            weight_slot * moonep::kProbeMaxHeadroomBytes;
    auto* rx_queue = context.symmetric_runtime +
            moonep::kSymmetricWeightRxOffset +
            weight_slot * moonep::kProbeMaxHeadroomBytes;
    auto* control = reinterpret_cast<ExpertByteChannelControl*>(
            context.symmetric_runtime + moonep::kSymmetricWeightSignalOffset);
    const auto epoch = context.transport_epoch;

    // The plan is globally identical, but only the source and destination of
    // each admitted seed participate in its Weight transaction. Keep token
    // dispatch independent on uninvolved servers and avoid paying an
    // all-server handshake for a direct source/destination transfer.
    static_assert(moonep::kNumServers <= 32);
    std::uint32_t direct_peer_mask = 0;
    for (int seed = 0; seed < moonep::kProbeMaxCrossServerSeeds; ++seed) {
        const auto* row =
                context.seed_rows + seed * moonep::kProbeSeedFields;
        const int source_server = static_cast<int>(row[1]);
        const int destination_server = static_cast<int>(row[2]);
        if (row[0] < 0 || row[3] <= 0 || row[4] <= 0)
            continue;
        if (source_server == server && destination_server != server)
            direct_peer_mask |= 1u << destination_server;
        else if (destination_server == server && source_server != server)
            direct_peer_mask |= 1u << source_server;
    }

    // A Weight slot owns its source bytes until the receiver has copied them
    // into the replica bank. Reap both the old data WQEs and any old inline
    // ACK WQEs only when this slot is selected again. Because Weight shares
    // DeepEP's channel QP, the normal Token cleanup often makes this quiet an
    // already-complete CQ read, but correctness does not rely on that timing.
    if (direct_peer_mask != 0 && worker_warp == 0 && lane_id == 0) {
        for (int remote_server = 0;
             remote_server < moonep::kNumServers; ++remote_server) {
            const auto pending_tx =
                    control->pending_tx_epoch[weight_slot][channel_id]
                                             [remote_server];
            const auto pending_ack =
                    control->pending_ack_epoch[weight_slot][channel_id]
                                              [remote_server];
            if (pending_tx > 0) {
                const auto wait_start = clock64();
                while (static_cast<std::uint64_t>(ld_acquire_sys_global(
                               &control->ack_epoch[weight_slot][channel_id]
                                                  [remote_server])) <
                       pending_tx) {
                    if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                        printf("ProbeEP Weight credit timeout: rank=%d server=%d rail=%d channel=%d peer=%d slot=%d expected=%llu observed=%llu\n",
                               rank, server, rail, channel_id, remote_server,
                               weight_slot,
                               static_cast<unsigned long long>(pending_tx),
                               static_cast<unsigned long long>(
                                       static_cast<std::uint64_t>(
                                               ld_acquire_sys_global(
                                               &control->ack_epoch[weight_slot]
                                                       [channel_id]
                                                       [remote_server]))));
                        trap();
                    }
                    __nanosleep(NUM_WAIT_NANOSECONDS);
                }
            }
            if (pending_tx > 0 || pending_ack > 0) {
                MOONEP_IBGDA_QUIET(remote_server, qp_id);
                control->pending_tx_epoch[weight_slot][channel_id]
                                         [remote_server] = 0;
                control->pending_ack_epoch[weight_slot][channel_id]
                                          [remote_server] = 0;
            }
        }
    }
    if (direct_peer_mask != 0)
        EP_BAR_SYNC_ID(2, kWorkerWarps * 32);
    if (direct_peer_mask == 0) {
        if (worker_warp == 0 && lane_id == 0) {
            store_release_system(
                    &control->priority_epoch[weight_slot][channel_id], epoch);
            if (channel_id == 0) {
                context.telemetry[0] =
                        static_cast<std::int64_t>(context.plan_generation);
                record_weight_probe_stage(context, 0, 0);
            }
        }
        return;
    }

    if (worker_warp == 0 && lane_id == 0) {
        control->channel_start_ns[weight_slot][channel_id] =
                expert_globaltimer_ns();
        control->producer_tail[weight_slot][channel_id] = 0;
        control->producer_done[weight_slot][channel_id] = 0;
        for (int phase = 0; phase < 6; ++phase)
            control->channel_phase_ns[weight_slot][channel_id][phase] = 0;
    }
    auto sync_expert_workers = [&]() {
        EP_BAR_SYNC_ID(2, kWorkerWarps * 32);
    };
    sync_expert_workers();

    // Publish one atomic-sized hash+epoch token. A separate ready marker can
    // become visible before the preceding hash, while an exact token turns a
    // stale read into a wait. This WQE precedes Weight on the same channel QP.
    if (worker_warp == 0 && lane_id == 0) {
        auto* digest = &control->plan_digest[weight_slot][channel_id][server];
        store_release_system(&digest->publication_token,
                             expert_plan_publication_token(context));
    }
    sync_expert_workers();

    if (worker_warp == 0) {
        for (int remote_server = 0; remote_server < moonep::kNumServers;
             ++remote_server) {
            if ((direct_peer_mask & (1u << remote_server)) == 0)
                continue;
            auto* digest =
                    &control->plan_digest[weight_slot][channel_id][server];
            nvshmemi_ibgda_put_nbi_warp<true>(
                    reinterpret_cast<std::uint64_t>(
                            &digest->publication_token),
                    reinterpret_cast<std::uint64_t>(
                            &digest->publication_token),
                    sizeof(digest->publication_token), remote_server, qp_id,
                    lane_id, 0);
            __syncwarp();
        }
    }
    sync_expert_workers();

    if (worker_warp == 0 && lane_id == 0) {
        for (int remote_server = 0; remote_server < moonep::kNumServers;
             ++remote_server) {
            if ((direct_peer_mask & (1u << remote_server)) == 0)
                continue;
            const auto wait_start = clock64();
            const auto* remote_digest =
                    &control->plan_digest[weight_slot][channel_id][remote_server];
            const auto* local_digest =
                    &control->plan_digest[weight_slot][channel_id][server];
            const auto local_token = local_digest->publication_token;
            auto remote_token = ld_acquire_sys_global(
                    &remote_digest->publication_token);
            while (remote_token != local_token) {
                if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                    constexpr std::uint64_t kEpochMix =
                            0x9e3779b97f4a7c15ull;
                    const auto epoch_mask = epoch * kEpochMix;
                    printf("ProbeEP Weight plan token timeout: rank=%d server=%d rail=%d channel=%d peer=%d bank=%d epoch=%llu local_hash=%llu remote_hash=%llu seeds=%lld stop=%lld obs_gen=%lld obs_ranks=%lld pre_max=%lld post_max=%lld remote_slots=%lld waterfill=%lld\n",
                           rank, server, rail, channel_id, remote_server,
                           expert_bank, static_cast<unsigned long long>(epoch),
                           static_cast<unsigned long long>(
                                   local_token ^ epoch_mask),
                           static_cast<unsigned long long>(
                                   remote_token ^ epoch_mask),
                           static_cast<long long>(context.seed_summary[
                                   2 * moonep::kNumServers]),
                           static_cast<long long>(context.seed_summary[
                                   2 * moonep::kNumServers + 2]),
                           static_cast<long long>(context.seed_control[1]),
                           static_cast<long long>(context.seed_control[2]),
                           static_cast<long long>(context.seed_control[4]),
                           static_cast<long long>(context.seed_control[5]),
                           static_cast<long long>(context.seed_control[6]),
                           static_cast<long long>(context.seed_control[7]));
                    trap();
                }
                __nanosleep(NUM_WAIT_NANOSECONDS);
                remote_token = ld_acquire_sys_global(
                        &remote_digest->publication_token);
            }
        }
        control->channel_phase_ns[weight_slot][channel_id][0] =
                expert_globaltimer_ns() -
                control->channel_start_ns[weight_slot][channel_id];
    }
    sync_expert_workers();

    std::int64_t source_offsets[moonep::kNumServers] = {};
    std::int64_t destination_offsets[moonep::kNumServers] = {};
    int direction_packets[moonep::kNumServers] = {};
    int source_chunks[moonep::kNumServers] = {};
    int destination_chunks[moonep::kNumServers] = {};
    for (int seed = 0; seed < moonep::kProbeMaxCrossServerSeeds; ++seed) {
        const auto* row =
                context.seed_rows + seed * moonep::kProbeSeedFields;
        const int expert = static_cast<int>(row[0]);
        const int source_server = static_cast<int>(row[1]);
        const int destination_server = static_cast<int>(row[2]);
        const auto seed_bytes = context.seed_rail_bytes[
                seed * moonep::kRanksPerServer + rail];
        if (expert < 0 || row[3] <= 0 || row[4] <= 0 || seed_bytes <= 0)
            continue;

        std::int64_t logical_offset = 0;
        for (int previous_rail = 0; previous_rail < rail; ++previous_rail)
            logical_offset += context.seed_rail_bytes[
                    seed * moonep::kRanksPerServer + previous_rail];
        const auto source_queue_offset = source_offsets[source_server];
        const auto destination_queue_offset =
                destination_offsets[destination_server];
        for (std::int64_t chunk_offset = 0; chunk_offset < seed_bytes;
             chunk_offset += moonep::kProbeTransportChunkBytes) {
            const int packet = direction_packets[source_server]++;
            if (packet % num_channels != channel_id)
                continue;
            const auto bytes = min(moonep::kProbeTransportChunkBytes,
                                   seed_bytes - chunk_offset);
            const auto chunk_logical_offset = logical_offset + chunk_offset;
            const auto source_offset = source_queue_offset + chunk_offset;
            const auto destination_offset =
                    destination_queue_offset + chunk_offset;
            EP_DEVICE_ASSERT(source_offset + bytes <=
                             moonep::kProbeMaxHeadroomBytes);
            EP_DEVICE_ASSERT(destination_offset + bytes <=
                             moonep::kProbeMaxHeadroomBytes);

            if (server == source_server) {
                const int owner_rank = expert / moonep::kLocalExperts;
                EP_DEVICE_ASSERT(owner_rank / moonep::kRanksPerServer ==
                                 source_server);
                if (worker_warp == 0) {
                    std::uint64_t expected_tail = 1;
                    for (int remote = 0;
                         remote < moonep::kNumServers; ++remote)
                        expected_tail += static_cast<std::uint64_t>(
                                source_chunks[remote]);
                    if (lane_id == 0) {
                        const auto wait_start = clock64();
                        while (ld_acquire_sys_global(
                                       &control->producer_tail[weight_slot]
                                                              [channel_id]) <
                               expected_tail) {
                            if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                                printf("ProbeEP Weight producer timeout: rank=%d server=%d rail=%d channel=%d slot=%d expected=%llu observed=%llu\n",
                                       rank, server, rail, channel_id,
                                       weight_slot,
                                       static_cast<unsigned long long>(
                                               expected_tail),
                                       static_cast<unsigned long long>(
                                               ld_acquire_sys_global(
                                                       &control->producer_tail[
                                                               weight_slot]
                                                                 [channel_id])));
                                trap();
                            }
                            __nanosleep(NUM_WAIT_NANOSECONDS);
                        }
                    }
                    __syncwarp();
                    nvshmemi_ibgda_put_nbi_warp<true>(
                            reinterpret_cast<std::uint64_t>(
                                    rx_queue + destination_offset),
                            reinterpret_cast<std::uint64_t>(
                                    tx_queue + source_offset),
                            static_cast<std::size_t>(bytes),
                            destination_server, qp_id, lane_id,
                            source_chunks[destination_server]);
                    if (lane_id == 0 && expected_tail == 1) {
                        control->channel_phase_ns[weight_slot][channel_id][1] =
                                expert_globaltimer_ns() -
                                control->channel_start_ns[weight_slot][channel_id];
                    }
                } else {
                    copy_expert_source_to_queue_warp(
                            context.peer_ipc_base_ptrs[
                                    owner_rank % moonep::kRanksPerServer],
                            context.shard_descriptors, context.num_shards,
                            expert % moonep::kLocalExperts, expert_bank,
                            chunk_logical_offset, bytes,
                            tx_queue + source_offset,
                            worker_warp - 1, lane_id);
                    EP_BAR_SYNC_ID(3, kBalancedExpertProducerWarps * 32);
                    if (worker_warp == 1 && lane_id == 0) {
                        const auto fingerprint = expert_range_fingerprint(
                                tx_queue + source_offset, bytes, expert,
                                chunk_logical_offset);
                        atomicXor(reinterpret_cast<unsigned long long*>(
                                          context.telemetry + 5),
                                  static_cast<unsigned long long>(fingerprint));
                        std::uint64_t produced = 1;
                        for (int remote = 0;
                             remote < moonep::kNumServers; ++remote)
                            produced += static_cast<std::uint64_t>(
                                    source_chunks[remote]);
                        store_release_system(
                                &control->producer_tail[weight_slot]
                                                       [channel_id],
                                produced);
                    }
                }
                ++source_chunks[destination_server];
            } else if (server == destination_server) {
                ++destination_chunks[source_server];
            }
        }
        source_offsets[source_server] += seed_bytes;
        destination_offsets[destination_server] += seed_bytes;
    }

    bool sends_chunks = false;
    for (int remote_server = 0;
         remote_server < moonep::kNumServers; ++remote_server)
        sends_chunks |= source_chunks[remote_server] > 0;
    if (worker_warp == 0 && lane_id == 0 && sends_chunks)
        control->channel_phase_ns[weight_slot][channel_id][2] =
                expert_globaltimer_ns() -
                control->channel_start_ns[weight_slot][channel_id];
    if (worker_warp == 1 && lane_id == 0)
        store_release_system(
                &control->producer_done[weight_slot][channel_id], epoch);
    if (worker_warp != 0)
        return;
    for (int destination_server = 0;
         destination_server < moonep::kNumServers; ++destination_server) {
        if (source_chunks[destination_server] <= 0)
            continue;
        if (lane_id == 0)
            store_release_system(
                    &control->tx_epoch[weight_slot][channel_id]
                                      [destination_server], epoch);
        __syncwarp();
        nvshmemi_ibgda_put_nbi_warp<true>(
                reinterpret_cast<std::uint64_t>(
                        &control->rx_epoch[weight_slot][channel_id][server]),
                reinterpret_cast<std::uint64_t>(
                        &control->tx_epoch[weight_slot][channel_id]
                                          [destination_server]),
                sizeof(std::uint64_t), destination_server, qp_id, lane_id,
                source_chunks[destination_server]);
        if (lane_id == 0) {
            store_release_system(
                    &control->pending_tx_epoch[weight_slot][channel_id]
                                                      [destination_server],
                    epoch);
        }
        __syncwarp();
    }
    // The normal DeepEP sender coordinator uses the same QP. Releasing it only
    // after all Weight payload and completion-marker WQEs were submitted gives
    // Weight strict priority without another sender or QP.
    if (lane_id == 0)
        store_release_system(
                &control->priority_epoch[weight_slot][channel_id], epoch);
    __syncwarp();
    if (lane_id == 0 && sends_chunks)
        control->channel_phase_ns[weight_slot][channel_id][3] =
                expert_globaltimer_ns() -
                control->channel_start_ns[weight_slot][channel_id];
    bool receives_chunks = false;
    for (int source_server = 0;
         source_server < moonep::kNumServers; ++source_server) {
        if (destination_chunks[source_server] <= 0)
            continue;
        receives_chunks = true;
        if (lane_id == 0) {
            const auto wait_start = clock64();
            while (ld_acquire_sys_global(
                           &control->rx_epoch[weight_slot][channel_id]
                                             [source_server]) != epoch) {
                if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                    printf("ProbeEP Weight RX epoch timeout: rank=%d server=%d rail=%d channel=%d source=%d bank=%d expected=%llu observed=%llu chunks=%d\n",
                           rank, server, rail, channel_id, source_server,
                           expert_bank,
                           static_cast<unsigned long long>(epoch),
                           static_cast<unsigned long long>(
                                   ld_acquire_sys_global(
                                           &control->rx_epoch[weight_slot]
                                                   [channel_id][source_server])),
                           destination_chunks[source_server]);
                    trap();
                }
                __nanosleep(NUM_WAIT_NANOSECONDS);
            }
            memory_fence();
        }
        __syncwarp();
    }
    if (lane_id == 0 && receives_chunks)
        control->channel_phase_ns[weight_slot][channel_id][4] =
                expert_globaltimer_ns() -
                control->channel_start_ns[weight_slot][channel_id];
    if (receives_chunks) {
        std::int64_t receive_offsets[moonep::kNumServers] = {};
        int receive_packets[moonep::kNumServers] = {};
        for (int seed = 0; seed < moonep::kProbeMaxCrossServerSeeds; ++seed) {
            const auto* row =
                    context.seed_rows + seed * moonep::kProbeSeedFields;
            const int expert = static_cast<int>(row[0]);
            const int source_server = static_cast<int>(row[1]);
            const int destination_server = static_cast<int>(row[2]);
            const auto seed_bytes = context.seed_rail_bytes[
                    seed * moonep::kRanksPerServer + rail];
            if (expert < 0 || row[3] <= 0 || row[4] <= 0 || seed_bytes <= 0)
                continue;
            std::int64_t logical_offset = 0;
            for (int previous_rail = 0; previous_rail < rail; ++previous_rail)
                logical_offset += context.seed_rail_bytes[
                        seed * moonep::kRanksPerServer + previous_rail];
            for (std::int64_t chunk_offset = 0; chunk_offset < seed_bytes;
                 chunk_offset += moonep::kProbeTransportChunkBytes) {
                const int packet = receive_packets[source_server]++;
                if (packet % num_channels != channel_id ||
                    server != destination_server)
                    continue;
                const auto bytes = min(moonep::kProbeTransportChunkBytes,
                                       seed_bytes - chunk_offset);
                if (lane_id == 0) {
                    const auto fingerprint = expert_range_fingerprint(
                            rx_queue + receive_offsets[destination_server] +
                                    chunk_offset,
                            bytes, expert, logical_offset + chunk_offset);
                    atomicXor(reinterpret_cast<unsigned long long*>(
                                      context.telemetry + 6),
                              static_cast<unsigned long long>(fingerprint));
                }
            }
            receive_offsets[destination_server] += seed_bytes;
        }
    }

    if ((sends_chunks || receives_chunks) && lane_id == 0) {
        const auto elapsed = expert_globaltimer_ns() -
                control->channel_start_ns[weight_slot][channel_id];
        control->channel_phase_ns[weight_slot][channel_id][5] = elapsed;
    }
    if (lane_id == 0)
        store_release_system(
                &control->channel_done[weight_slot][channel_id], epoch);
    __syncwarp();

    if (channel_id == 0 && lane_id == 0) {
        for (int channel = 0; channel < num_channels; ++channel) {
            const auto wait_start = clock64();
            while (ld_acquire_sys_global(
                           &control->channel_done[weight_slot][channel]) <
                   epoch) {
                if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                    printf("ProbeEP Weight channel timeout: rank=%d server=%d rail=%d channel=%d bank=%d expected=%llu observed=%llu\n",
                           rank, server, rail, channel, expert_bank,
                           static_cast<unsigned long long>(epoch),
                           static_cast<unsigned long long>(
                                   ld_acquire_sys_global(
                                           &control->channel_done[weight_slot]
                                                                 [channel])));
                    trap();
                }
                __nanosleep(NUM_WAIT_NANOSECONDS);
            }
        }

        int critical_channel = -1;
        std::uint64_t critical_stage_ns = 0;
        int critical_source_channel = -1;
        std::uint64_t critical_source_ns = 0;
        int critical_destination_channel = -1;
        std::uint64_t critical_destination_ns = 0;
        for (int channel = 0; channel < num_channels; ++channel) {
            const auto* phases =
                    control->channel_phase_ns[weight_slot][channel];
            const auto channel_stage_ns = phases[5];
            if (channel_stage_ns > critical_stage_ns) {
                critical_channel = channel;
                critical_stage_ns = channel_stage_ns;
            }
            if (phases[3] > critical_source_ns) {
                critical_source_channel = channel;
                critical_source_ns = phases[3];
            }
            if (phases[4] > 0 && phases[5] > critical_destination_ns) {
                critical_destination_channel = channel;
                critical_destination_ns = phases[5];
            }
        }
        context.telemetry[8] = static_cast<std::int64_t>(critical_stage_ns);
        context.telemetry[9] = critical_channel;
        for (int phase = 0; phase < 6; ++phase)
            context.telemetry[10 + phase] = critical_channel >= 0 ?
                    static_cast<std::int64_t>(
                            control->channel_phase_ns[weight_slot]
                                                     [critical_channel][phase]) :
                    0;
        context.telemetry[16] = critical_source_channel;
        for (int phase = 0; phase < 4; ++phase)
            context.telemetry[17 + phase] = critical_source_channel >= 0 ?
                    static_cast<std::int64_t>(
                            control->channel_phase_ns[weight_slot]
                                                     [critical_source_channel][phase]) :
                    0;
        context.telemetry[21] = critical_destination_channel;
        context.telemetry[22] = critical_destination_channel >= 0 ?
                static_cast<std::int64_t>(
                        control->channel_phase_ns[weight_slot]
                                                 [critical_destination_channel][0]) :
                0;
        context.telemetry[23] = critical_destination_channel >= 0 ?
                static_cast<std::int64_t>(
                        control->channel_phase_ns[weight_slot]
                                                 [critical_destination_channel][4]) :
                0;
        context.telemetry[24] = critical_destination_channel >= 0 ?
                static_cast<std::int64_t>(
                        control->channel_phase_ns[weight_slot]
                                                 [critical_destination_channel][5]) :
                0;

        std::int64_t tx_bytes = 0;
        std::int64_t rx_bytes = 0;
        std::int64_t tx_ranges = 0;
        std::int64_t rx_ranges = 0;
        for (int seed = 0; seed < moonep::kProbeMaxCrossServerSeeds; ++seed) {
            const auto* row =
                    context.seed_rows + seed * moonep::kProbeSeedFields;
            const auto bytes = context.seed_rail_bytes[
                    seed * moonep::kRanksPerServer + rail];
            if (row[0] < 0 || row[3] <= 0 || row[4] <= 0 || bytes <= 0)
                continue;
            if (server == row[1]) {
                tx_bytes += bytes;
                ++tx_ranges;
            } else if (server == row[2]) {
                rx_bytes += bytes;
                ++rx_ranges;
            }
        }
        context.telemetry[0] =
                static_cast<std::int64_t>(context.plan_generation);
        context.telemetry[1] = tx_bytes;
        context.telemetry[2] = rx_bytes;
        context.telemetry[3] = tx_ranges;
        context.telemetry[4] = rx_ranges;
        __threadfence_system();
        record_weight_probe_stage(context, tx_bytes, rx_bytes);
    }
#endif
}

__global__ void balanced_expert_transport_kernel(
        BalancedExpertTransportContext context,
        int rank,
        int num_channels) {
    EP_BAR_STATE_DECLARE_AND_INIT();
    const int channel_id = static_cast<int>(blockIdx.x);
    const int worker_warp = static_cast<int>(threadIdx.x) / 32;
    const int lane_id = get_lane_id();
    EP_DEVICE_ASSERT(ibgda_get_state()->num_rc_per_pe >= num_channels);
    run_balanced_expert_warp(
            context, rank, channel_id, worker_warp, lane_id, num_channels,
            ep_named_barriers);
}

__global__ void balanced_expert_ack_kernel(
        BalancedExpertTransportContext context,
        int rank,
        int num_channels) {
    const int channel_id = static_cast<int>(blockIdx.x);
    const int lane_id = get_lane_id();
    const int server = rank / moonep::kRanksPerServer;
    const int rail = rank % moonep::kRanksPerServer;
    const int weight_slot = context.weight_slot;
    if (context.seed_summary[moonep::kProbeSeedSummaryCountOffset] <= 0)
        return;
    EP_DEVICE_ASSERT(weight_slot >= 0 &&
                     weight_slot < moonep::kWeightRingSlots);
    EP_DEVICE_ASSERT(context.transport_epoch <=
                     static_cast<std::uint64_t>(INT_MAX));
    auto* control = reinterpret_cast<ExpertByteChannelControl*>(
            context.symmetric_runtime + moonep::kSymmetricWeightSignalOffset);
    const int qp_id = context.qp_base + channel_id;

    int direction_packets[moonep::kNumServers] = {};
    int receive_chunks[moonep::kNumServers] = {};
    for (int seed = 0; seed < moonep::kProbeMaxCrossServerSeeds; ++seed) {
        const auto* row = context.seed_rows +
                seed * moonep::kProbeSeedFields;
        const int source_server = static_cast<int>(row[1]);
        const int destination_server = static_cast<int>(row[2]);
        const auto seed_bytes = context.seed_rail_bytes[
                seed * moonep::kRanksPerServer + rail];
        if (row[0] < 0 || row[3] <= 0 || row[4] <= 0 || seed_bytes <= 0)
            continue;
        for (std::int64_t chunk_offset = 0; chunk_offset < seed_bytes;
             chunk_offset += moonep::kProbeTransportChunkBytes) {
            const int packet = direction_packets[source_server]++;
            if (packet % num_channels == channel_id &&
                destination_server == server)
                ++receive_chunks[source_server];
        }
    }

    // rma_p embeds the 32-bit generation in the WQE. The ACK therefore has
    // no source-buffer lifetime and can itself remain nonblocking until this
    // transport slot is reused.
    if (lane_id == 0) {
        for (int source_server = 0;
             source_server < moonep::kNumServers; ++source_server) {
            if (receive_chunks[source_server] <= 0)
                continue;
            nvshmemi_ibgda_rma_p(
                    &control->ack_epoch[weight_slot][channel_id][server],
                    static_cast<int>(context.transport_epoch), source_server,
                    qp_id);
            store_release_system(
                    &control->pending_ack_epoch[weight_slot][channel_id]
                                                       [source_server],
                    context.transport_epoch);
        }
    }
}

}  // namespace

void launch_balanced_expert_transport(
        const BalancedExpertTransportContext& context,
        int rank,
        int num_channels,
        cudaStream_t stream) {
    constexpr int kWorkerWarps = kBalancedExpertWorkerWarps;
    EP_HOST_ASSERT(num_channels == moonep::kNumChannels);
    balanced_expert_transport_kernel<<<
            num_channels, kWorkerWarps * 32, 0, stream>>>(
            context, rank, num_channels);
}

void launch_balanced_expert_ack(
        const BalancedExpertTransportContext& context,
        int rank,
        int num_channels,
        cudaStream_t stream) {
    EP_HOST_ASSERT(num_channels == moonep::kNumChannels);
    balanced_expert_ack_kernel<<<num_channels, 32, 0, stream>>>(
            context, rank, num_channels);
}

__device__ __forceinline__ void wait_balanced_weight_priority(
        const BalancedExpertTransportContext& context,
        int rank,
        int token_channel,
        int lane_id) {
    if (context.expert_bank < 0 ||
        context.seed_summary[moonep::kProbeSeedSummaryCountOffset] <= 0)
        return;
    if (lane_id == 0) {
        auto* control = reinterpret_cast<ExpertByteChannelControl*>(
                context.symmetric_runtime +
                moonep::kSymmetricWeightSignalOffset);
        // Weight and Token channel c share QP c. WQE ordering is therefore a
        // per-channel contract; waiting for every other channel creates an
        // unnecessary rail-wide barrier and lets one slow channel stall all
        // otherwise independent Token senders.
        const auto wait_start = clock64();
        while (ld_acquire_sys_global(
                       &control->priority_epoch[context.weight_slot]
                                               [token_channel]) <
               context.transport_epoch) {
            if (clock64() - wait_start > NUM_TIMEOUT_CYCLES) {
                printf("ProbeEP Weight priority timeout: rank=%d channel=%d bank=%d slot=%d expected=%llu observed=%llu\n",
                       rank, token_channel, context.expert_bank,
                       context.weight_slot,
                       static_cast<unsigned long long>(
                               context.transport_epoch),
                       static_cast<unsigned long long>(
                               ld_acquire_sys_global(
                                       &control->priority_epoch[
                                               context.weight_slot]
                                                               [token_channel])));
                trap();
            }
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }
    }
    __syncwarp();
}

template <bool kLowLatencyMode, int kNumRDMARanks, bool kCachedMode, int kNumTMABytesPerWarp,
          int kNumDispatchRDMASenderWarps, int kNumTopkRDMARanks = get_num_topk_rdma_ranks(kNumRDMARanks),
          bool kBalancedMode = false>
__global__ void __launch_bounds__(((kNumDispatchRDMASenderWarps + 1 + NUM_MAX_NVL_PEERS) * 32), 1)
dispatch(int4* recv_x, float* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights, SourceMeta* recv_src_meta,
         const int4* x, const float* x_scales, const int64_t* topk_idx, const float* topk_weights,
         int* send_rdma_head, int* send_nvl_head,
         int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
         const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
         const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
         const bool* is_token_in_rank,
         int num_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
         int scale_token_stride, int scale_hidden_stride,
         void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
         void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
         int rank, int num_ranks,
         int* recv_route_rows, float* exec_route_weight,
         const int* route_dst, int nvs,
         BalancedExpertTransportContext expert_context) {
    EP_BAR_STATE_DECLARE_AND_INIT();
    enum class WarpRole {
        kRDMASender,
        kRDMASenderCoordinator,
        kRDMAAndNVLForwarder,
        kForwarderCoordinator,
        kNVLReceivers
    };

    const auto num_sms = static_cast<int>(gridDim.x);
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x), num_warps = num_threads / 32;
    const auto thread_id = static_cast<int>(threadIdx.x), warp_id = thread_id / 32, lane_id = get_lane_id();
    const auto num_channels = num_sms / 2, channel_id = sm_id / 2;
    const bool is_forwarder = sm_id % 2 == 0;
    const auto rdma_rank = rank / NUM_MAX_NVL_PEERS, nvl_rank = rank % NUM_MAX_NVL_PEERS;

    EP_DEVICE_ASSERT(ibgda_get_state()->num_rc_per_pe == num_channels or ibgda_get_state()->num_rc_per_pe >= num_sms);

    const auto role_meta = [=]() -> std::pair<WarpRole, int> {
        if (is_forwarder) {
            if (warp_id < NUM_MAX_NVL_PEERS) {
                return {WarpRole::kRDMAAndNVLForwarder, (warp_id + channel_id) % NUM_MAX_NVL_PEERS};
            } else {
                return {WarpRole::kForwarderCoordinator, warp_id - NUM_MAX_NVL_PEERS};
            }
        } else if (warp_id < kNumDispatchRDMASenderWarps) {
            return {WarpRole::kRDMASender, -1};
        } else if (warp_id == kNumDispatchRDMASenderWarps) {
            return {WarpRole::kRDMASenderCoordinator, -1};
        } else {
            return {WarpRole::kNVLReceivers, (warp_id + channel_id - kNumDispatchRDMASenderWarps) % NUM_MAX_NVL_PEERS};
        }
    }();
    auto warp_role = role_meta.first;
    auto target_rank = role_meta.second; // Not applicable for RDMA senders
    EP_DEVICE_ASSERT(num_warps == kNumDispatchRDMASenderWarps + 1 + NUM_MAX_NVL_PEERS);

    // Data checks
    EP_DEVICE_ASSERT(num_topk <= 32);

    // RDMA symmetric layout
    EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS * sizeof(bool) == sizeof(uint64_t), "Invalid number of NVL peers");
    auto hidden_bytes = hidden_int4 * sizeof(int4);
    auto scale_bytes = num_scales * sizeof(float);
    auto num_bytes_per_token = get_num_bytes_per_token(hidden_int4, num_scales, num_topk, num_topk);
    auto rdma_channel_data = SymBuffer<uint8_t>(rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens * num_bytes_per_token, kNumRDMARanks, channel_id, num_channels);
    auto rdma_channel_meta = SymBuffer<int>(rdma_buffer_ptr, NUM_MAX_NVL_PEERS * 2 + 2, kNumRDMARanks, channel_id, num_channels);
    auto rdma_channel_head = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);
    auto rdma_channel_tail = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);

    // NVL buffer layouts
    // NOTES: `rs_wr_buffer_ptr` means "Read for Senders, Write for Receivers", `ws_rr_buffer_ptr` means "Write for Senders, Read for Receivers"
    void *rs_wr_buffer_ptr = nullptr, *ws_rr_buffer_ptr = nullptr;
    int rs_wr_rank = 0, ws_rr_rank = 0;
    if (warp_role == WarpRole::kRDMAAndNVLForwarder)
        rs_wr_buffer_ptr = buffer_ptrs[nvl_rank], ws_rr_buffer_ptr = buffer_ptrs[target_rank], rs_wr_rank = nvl_rank, ws_rr_rank = target_rank;
    if (warp_role == WarpRole::kNVLReceivers)
        rs_wr_buffer_ptr = buffer_ptrs[target_rank], ws_rr_buffer_ptr = buffer_ptrs[nvl_rank], rs_wr_rank = target_rank, ws_rr_rank = nvl_rank;

    // Allocate buffers
    auto nvl_channel_x = AsymBuffer<uint8_t>(ws_rr_buffer_ptr, num_max_nvl_chunked_recv_tokens * num_bytes_per_token, NUM_MAX_NVL_PEERS, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_prefix_start = AsymBuffer<int>(ws_rr_buffer_ptr, kNumRDMARanks, NUM_MAX_NVL_PEERS, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_prefix_end = AsymBuffer<int>(ws_rr_buffer_ptr, kNumRDMARanks, NUM_MAX_NVL_PEERS, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_head = AsymBuffer<int>(rs_wr_buffer_ptr, 1, NUM_MAX_NVL_PEERS, channel_id, num_channels, ws_rr_rank).advance_also(ws_rr_buffer_ptr);
    auto nvl_channel_tail = AsymBuffer<int>(ws_rr_buffer_ptr, 1, NUM_MAX_NVL_PEERS, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);

    // RDMA sender warp synchronization
    // NOTES: `rdma_send_channel_tail` means the latest released tail
    // NOTES: `rdma_send_channel_window` means the ongoing 32 transactions' status
    __shared__ int rdma_send_channel_lock[kNumRDMARanks];
    __shared__ int rdma_send_channel_tail[kNumRDMARanks];
    __shared__ uint32_t rdma_send_channel_window[kNumRDMARanks];
    auto sync_rdma_sender_smem = [&]() { EP_BAR_SYNC_ID(0, (kNumDispatchRDMASenderWarps + 1) * 32); };

    // TMA stuffs
    extern __shared__ __align__(1024) uint8_t smem_tma_buffer[];
    auto tma_buffer = smem_tma_buffer + target_rank * kNumTMABytesPerWarp;
    auto tma_mbarrier = reinterpret_cast<uint64_t*>(tma_buffer + num_bytes_per_token);
    auto balanced_tma_mbarrier = reinterpret_cast<uint64_t*>(tma_buffer + hidden_bytes * 2);
    uint32_t tma_phase = 0;
    if ((warp_role == WarpRole::kRDMAAndNVLForwarder or warp_role == WarpRole::kNVLReceivers) and lane_id == 0) {
        if constexpr (kBalancedMode and not kCachedMode) {
            if (warp_role == WarpRole::kNVLReceivers) {
                mbarrier_init(balanced_tma_mbarrier, 1);
                mbarrier_init(balanced_tma_mbarrier + 1, 1);
            } else {
                mbarrier_init(tma_mbarrier, 1);
            }
        } else {
            mbarrier_init(tma_mbarrier, 1);
        }
        fence_view_async_shared();
        fence_barrier_init();
        EP_DEVICE_ASSERT(num_bytes_per_token + sizeof(uint64_t) <= kNumTMABytesPerWarp);
    }
    __syncwarp();

    // Forward warp synchronization
    __shared__ volatile int forward_channel_head[NUM_MAX_NVL_PEERS][kNumRDMARanks];
    __shared__ volatile bool forward_channel_retired[NUM_MAX_NVL_PEERS];
    auto sync_forwarder_smem = [&]() { EP_BAR_SYNC_ID(1, (NUM_MAX_NVL_PEERS + 1) * 32); };

    if (warp_role == WarpRole::kRDMASender) {
        if constexpr (kBalancedMode) {
            run_balanced_local_weight_copy<
                    kNumDispatchRDMASenderWarps + 1>(
                    expert_context, rank, channel_id, warp_id, lane_id,
                    num_channels);
            wait_balanced_weight_priority(
                    expert_context, rank, channel_id, lane_id);
        }

        // Get tasks
        int token_start_idx, token_end_idx;
        get_channel_task_range(num_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

        // Send number of tokens in this channel by `-value - 1`
        EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS * 2 + 2 <= 32, "Invalid number of NVL peers");
        for (int dst_rdma_rank = warp_id; dst_rdma_rank < kNumRDMARanks; dst_rdma_rank += kNumDispatchRDMASenderWarps) {
            auto dst_ptr = dst_rdma_rank == rdma_rank ? rdma_channel_meta.recv_buffer(dst_rdma_rank) : rdma_channel_meta.send_buffer(dst_rdma_rank);
            if (lane_id < NUM_MAX_NVL_PEERS) {
                dst_ptr[lane_id] = -(channel_id == 0 ? 0 : gbl_channel_prefix_matrix[(dst_rdma_rank * NUM_MAX_NVL_PEERS + lane_id) * num_channels + channel_id - 1]) - 1;
            } else if (lane_id < NUM_MAX_NVL_PEERS * 2) {
                dst_ptr[lane_id] = -gbl_channel_prefix_matrix[(dst_rdma_rank * NUM_MAX_NVL_PEERS + lane_id - NUM_MAX_NVL_PEERS) * num_channels + channel_id] - 1;
            } else if (lane_id == NUM_MAX_NVL_PEERS * 2) {
                dst_ptr[lane_id] = -(channel_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id - 1]) - 1;
            } else if (lane_id == NUM_MAX_NVL_PEERS * 2 + 1) {
                dst_ptr[lane_id] = -rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id] - 1;
            }
            __syncwarp();

            // Issue RDMA for non-local ranks
            if (dst_rdma_rank != rdma_rank) {
                nvshmemi_ibgda_put_nbi_warp<true>(reinterpret_cast<uint64_t>(rdma_channel_meta.recv_buffer(rdma_rank)),
                                                  reinterpret_cast<uint64_t>(rdma_channel_meta.send_buffer(dst_rdma_rank)),
                                                  sizeof(int) * (NUM_MAX_NVL_PEERS * 2 + 2),
                                                  translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank),
                                                  channel_id, lane_id, 0);
            }
        }
        sync_rdma_sender_smem();

        // Iterate over tokens and copy into buffer
        int64_t token_idx;
        int cached_rdma_channel_head = 0, global_rdma_tail_idx = 0;
        auto send_buffer = lane_id == rdma_rank ? rdma_channel_data.recv_buffer(lane_id) : rdma_channel_data.send_buffer(lane_id);
        for (token_idx = token_start_idx; token_idx < token_end_idx; ++ token_idx) {
            // Read RDMA rank existence
            uint64_t is_token_in_rank_uint64 = 0;
            if (lane_id < kNumRDMARanks) {
                is_token_in_rank_uint64 = __ldg(reinterpret_cast<const uint64_t*>(is_token_in_rank + token_idx * num_ranks + lane_id * NUM_MAX_NVL_PEERS));
                global_rdma_tail_idx += (is_token_in_rank_uint64 != 0);
            }
            __syncwarp();

            // Skip the token which does not belong to this warp
            if ((token_idx - token_start_idx) % kNumDispatchRDMASenderWarps != warp_id)
                continue;
            auto rdma_tail_idx = is_token_in_rank_uint64 == 0 ? -1 : global_rdma_tail_idx - 1;

            // Wait the remote buffer to be released
            auto start_time = clock64();
            while (is_token_in_rank_uint64 != 0 and rdma_tail_idx - cached_rdma_channel_head >= num_max_rdma_chunked_recv_tokens) {
                cached_rdma_channel_head = static_cast<int>(ld_volatile_global(rdma_channel_head.buffer(lane_id)));

                // Timeout check
                if (clock64() - start_time >= NUM_TIMEOUT_CYCLES) {
                    printf("DeepEP dispatch RDMA sender timeout, channel: %d, RDMA: %d, nvl: %d, dst RDMA lane: %d, head: %d, tail: %d\n",
                           channel_id, rdma_rank, nvl_rank, lane_id, cached_rdma_channel_head, rdma_tail_idx);
                    trap();
                }
            }
            __syncwarp();

            // Store RDMA head for combine
            if (lane_id < kNumRDMARanks and not kCachedMode)
                send_rdma_head[token_idx * kNumRDMARanks + lane_id] = rdma_tail_idx;

            // Broadcast tails
            SourceMeta src_meta;
            int num_topk_ranks = 0, topk_ranks[kNumTopkRDMARanks];
            void* dst_send_buffers[kNumTopkRDMARanks];
            #pragma unroll
            for (int i = 0, slot_idx; i < kNumRDMARanks; ++ i) if ((slot_idx = __shfl_sync(0xffffffff, rdma_tail_idx, i)) >= 0) {
                slot_idx = slot_idx % num_max_rdma_chunked_recv_tokens;
                topk_ranks[num_topk_ranks] = i;
                auto recv_is_token_in_rank_uint64 = broadcast(is_token_in_rank_uint64, i);
                auto recv_is_token_in_rank_values = reinterpret_cast<const bool*>(&recv_is_token_in_rank_uint64);
                if (lane_id == num_topk_ranks)
                    src_meta = SourceMeta(rdma_rank, recv_is_token_in_rank_values);
                dst_send_buffers[num_topk_ranks ++] = reinterpret_cast<uint8_t*>(broadcast(send_buffer, i)) + slot_idx * num_bytes_per_token;
            }
            EP_DEVICE_ASSERT(num_topk_ranks <= kNumTopkRDMARanks);

            // Copy `x` into symmetric send buffer
            auto st_broadcast = [=](const int key, const int4& value) {
                #pragma unroll
                for (int j = 0; j < num_topk_ranks; ++ j)
                    st_na_global(reinterpret_cast<int4*>(dst_send_buffers[j]) + key, value);
            };
            UNROLLED_WARP_COPY(5, lane_id, hidden_int4, 0, x + token_idx * hidden_int4, ld_nc_global, st_broadcast);
            #pragma unroll
            for (int i = 0; i < num_topk_ranks; ++ i)
                dst_send_buffers[i] = reinterpret_cast<int4*>(dst_send_buffers[i]) + hidden_int4;

            // Copy `x_scales` into symmetric send buffer
            #pragma unroll
            for (int i = lane_id; i < num_scales; i += 32) {
                auto offset = token_idx * scale_token_stride + i * scale_hidden_stride;
                auto value = ld_nc_global(x_scales + offset);
                #pragma unroll
                for (int j = 0; j < num_topk_ranks; ++ j)
                    st_na_global(reinterpret_cast<float*>(dst_send_buffers[j]) + i, value);
            }
            #pragma unroll
            for (int i = 0; i < num_topk_ranks; ++ i)
                dst_send_buffers[i] = reinterpret_cast<float*>(dst_send_buffers[i]) + num_scales;

            // Copy source metadata into symmetric send buffer
            if (lane_id < num_topk_ranks)
                st_na_global(reinterpret_cast<SourceMeta*>(dst_send_buffers[lane_id]), src_meta);
            #pragma unroll
            for (int i = 0; i < num_topk_ranks; ++ i)
                dst_send_buffers[i] = reinterpret_cast<SourceMeta*>(dst_send_buffers[i]) + 1;

            // Copy `topk_idx` and `topk_weights` into symmetric send buffer
            #pragma unroll
            for (int i = lane_id; i < num_topk * num_topk_ranks; i += 32) {
                auto rank_idx = i / num_topk, copy_idx = i % num_topk;
                auto idx_value = kBalancedMode
                    ? ld_nc_global(route_dst + token_idx * num_topk + copy_idx)
                    : static_cast<int>(ld_nc_global(topk_idx + token_idx * num_topk + copy_idx));
                float weight_value = 0.0f;
                if constexpr (not (kBalancedMode and kCachedMode))
                    weight_value = ld_nc_global(
                        topk_weights + token_idx * num_topk + copy_idx);
                st_na_global(reinterpret_cast<int*>(dst_send_buffers[rank_idx]) + copy_idx, idx_value);
                st_na_global(reinterpret_cast<float*>(dst_send_buffers[rank_idx]) + num_topk + copy_idx, weight_value);
            }
            __syncwarp();

            // Release the transaction in the window
            if (is_token_in_rank_uint64 != 0) {
                // Acquire lock first
                acquire_lock(rdma_send_channel_lock + lane_id);
                auto latest_tail = rdma_send_channel_tail[lane_id];
                auto offset = rdma_tail_idx - latest_tail;
                while (offset >= 32) {
                    release_lock(rdma_send_channel_lock + lane_id);
                    acquire_lock(rdma_send_channel_lock + lane_id);
                    latest_tail = rdma_send_channel_tail[lane_id];
                    offset = rdma_tail_idx - latest_tail;
                }

                // Release the transaction slot
                // Add the bit and move the ones if possible
                auto window = rdma_send_channel_window[lane_id] | (1u << offset);
                if (offset == 0) {
                    auto num_empty_slots = (~window) == 0 ? 32 : __ffs(~window) - 1;
                    st_release_cta(rdma_send_channel_tail + lane_id, latest_tail + num_empty_slots);
                    window >>= num_empty_slots;
                }
                rdma_send_channel_window[lane_id] = window;

                // Release lock
                release_lock(rdma_send_channel_lock + lane_id);
            }
            __syncwarp();
        }
    } else if (warp_role == WarpRole::kRDMASenderCoordinator) {
        if constexpr (kBalancedMode) {
            run_balanced_local_weight_copy<
                    kNumDispatchRDMASenderWarps + 1>(
                    expert_context, rank, channel_id,
                    kNumDispatchRDMASenderWarps, lane_id, num_channels);
            wait_balanced_weight_priority(
                    expert_context, rank, channel_id, lane_id);
        }

        // NOTES: in case of splitting, the issued put at the end of the buffer
        EP_DEVICE_ASSERT(num_max_rdma_chunked_recv_tokens % num_max_rdma_chunked_send_tokens == 0);

        // Clean shared memory
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA ranks");
        (lane_id < kNumRDMARanks) ? (rdma_send_channel_lock[lane_id] = 0) : 0;
        (lane_id < kNumRDMARanks) ? (rdma_send_channel_tail[lane_id] = 0) : 0;
        (lane_id < kNumRDMARanks) ? (rdma_send_channel_window[lane_id] = 0) : 0;

        // Synchronize shared memory
        sync_rdma_sender_smem();

        // Get number of tokens to send for each RDMA rank
        int num_tokens_to_send = 0;
        if (lane_id < kNumRDMARanks) {
            num_tokens_to_send = rdma_channel_prefix_matrix[lane_id * num_channels + channel_id];
            if (channel_id > 0)
                num_tokens_to_send -= rdma_channel_prefix_matrix[lane_id * num_channels + channel_id - 1];
        }

        // Iterate all RDMA ranks
        int last_issued_tail = 0;
        auto start_time = clock64();
        while (__any_sync(0xffffffff, num_tokens_to_send > 0)) {
            // Timeout check
            if (clock64() - start_time > NUM_TIMEOUT_CYCLES and lane_id < kNumRDMARanks) {
                printf("DeepEP RDMA sender coordinator timeout, channel: %d, IB: %d, nvl %d, dst IB: %d, tail: %d, remaining: %d\n",
                       channel_id, rdma_rank, nvl_rank, lane_id, last_issued_tail, num_tokens_to_send);
                trap();
            }

            // TODO: try thread-level `put_nbi`?
            for (int i = 0, synced_num_tokens_to_send; i < kNumRDMARanks; ++ i) {
                // To mitigate incast congestion, shuffle the starting index of target rank for different ranks and channels
                int dst_rdma_rank = (i + channel_id + rdma_rank) % kNumRDMARanks;
                synced_num_tokens_to_send = __shfl_sync(0xffffffff, num_tokens_to_send, dst_rdma_rank);
                if (synced_num_tokens_to_send == 0)
                    continue;

                // Read the latest progress
                // NOTES: `rdma_send_channel_tail` does not need to be protected by lock
                auto processed_tail = __shfl_sync(0xffffffff, ld_acquire_cta(const_cast<const int*>(rdma_send_channel_tail + dst_rdma_rank)), 0);
                auto synced_last_issued_tail = __shfl_sync(0xffffffff, last_issued_tail, dst_rdma_rank);
                auto num_tokens_processed = processed_tail - synced_last_issued_tail;
                if (num_tokens_processed != synced_num_tokens_to_send and num_tokens_processed < num_max_rdma_chunked_send_tokens)
                    continue;

                // Issue RDMA send
                auto num_tokens_to_issue = min(num_tokens_processed, num_max_rdma_chunked_send_tokens);
                EP_DEVICE_ASSERT(num_tokens_to_issue >= 0 and num_tokens_to_issue <= synced_num_tokens_to_send);
                if (dst_rdma_rank != rdma_rank) {
                    auto dst_slot_idx = synced_last_issued_tail % num_max_rdma_chunked_recv_tokens;
                    EP_DEVICE_ASSERT(dst_slot_idx + num_tokens_to_issue <= num_max_rdma_chunked_recv_tokens);
                    const size_t num_bytes_per_msg = num_bytes_per_token * num_tokens_to_issue;
                    const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_channel_data.recv_buffer(rdma_rank) + dst_slot_idx * num_bytes_per_token);
                    const auto src_ptr = reinterpret_cast<uint64_t>(rdma_channel_data.send_buffer(dst_rdma_rank) + dst_slot_idx * num_bytes_per_token);
                    nvshmemi_ibgda_put_nbi_warp<true>(dst_ptr, src_ptr, num_bytes_per_msg,
                                                      translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), channel_id, lane_id, 0);
                } else {
                    // Lighter fence for local RDMA rank
                    memory_fence();
                }
                __syncwarp();

                // Update tails
                if (lane_id == dst_rdma_rank) {
                    last_issued_tail += num_tokens_to_issue;
                    num_tokens_to_send -= num_tokens_to_issue;
                    nvshmemi_ibgda_amo_nonfetch_add(rdma_channel_tail.buffer(rdma_rank), num_tokens_to_issue,
                                                    translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), channel_id, dst_rdma_rank == rdma_rank);
                }
                __syncwarp();
            }
        }
    } else if (warp_role == WarpRole::kRDMAAndNVLForwarder) {
        // RDMA consumers and NVL producers
        const auto dst_nvl_rank = target_rank;

        // Wait counters to arrive
        int num_tokens_to_recv_from_rdma = 0, src_rdma_channel_prefix = 0;
        EP_DEVICE_ASSERT(kNumRDMARanks <= 32);
        auto start_time = clock64();
        if (lane_id < kNumRDMARanks) {
            while (true) {
                auto meta_0 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + dst_nvl_rank);
                auto meta_1 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + NUM_MAX_NVL_PEERS + dst_nvl_rank);
                auto meta_2 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + NUM_MAX_NVL_PEERS * 2);
                auto meta_3 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + NUM_MAX_NVL_PEERS * 2 + 1);
                if (meta_0 < 0 and meta_1 < 0 and meta_2 < 0 and meta_3 < 0) {
                    // Notify NVL ranks
                    int start_sum = -meta_0 - 1, end_sum = -meta_1 - 1;
                    EP_DEVICE_ASSERT(start_sum >= 0 and end_sum >= 0 and end_sum >= start_sum);
                    st_relaxed_sys_global(nvl_channel_prefix_start.buffer() + lane_id, -start_sum - 1);
                    st_relaxed_sys_global(nvl_channel_prefix_end.buffer() + lane_id, -end_sum - 1);

                    // Save RDMA channel received token count
                    src_rdma_channel_prefix = -meta_2 - 1;
                    auto src_rdma_channel_prefix_1 = -meta_3 - 1;
                    num_tokens_to_recv_from_rdma = src_rdma_channel_prefix_1 - src_rdma_channel_prefix;
                    if (not kCachedMode)
                        recv_rdma_channel_prefix_matrix[lane_id * num_channels + channel_id] = src_rdma_channel_prefix_1;
                    src_rdma_channel_prefix += lane_id == 0 ? 0 : recv_rdma_rank_prefix_sum[lane_id - 1];
                    EP_DEVICE_ASSERT(num_tokens_to_recv_from_rdma >= 0);
                    break;
                }

                // Timeout check
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf("DeepEP dispatch forwarder timeout (RDMA meta), channel: %d, RDMA: %d, nvl: %d, src RDMA lane: %d, dst NVL: %d, meta: %d, %d, %d, %d\n",
                           channel_id, rdma_rank, nvl_rank, lane_id, dst_nvl_rank, meta_0, meta_1, meta_2, meta_3);
                    trap();
                }
            }
        }
        __syncwarp();

        // Shift cached head
        send_nvl_head += src_rdma_channel_prefix * NUM_MAX_NVL_PEERS + dst_nvl_rank;

        // Wait shared memory to be cleaned
        sync_forwarder_smem();

        // Forward tokens from RDMA buffer
        // NOTES: always start from the local rank
        int src_rdma_rank = sm_id % kNumRDMARanks;
        int cached_rdma_channel_head = 0, cached_rdma_channel_tail = 0;
        int cached_nvl_channel_head = 0, cached_nvl_channel_tail = 0, rdma_nvl_token_idx = 0;
        while (__any_sync(0xffffffff, num_tokens_to_recv_from_rdma > 0)) {
            // Check destination queue emptiness, or wait a buffer to be released
            start_time = clock64();
            while (true) {
                const int num_used_slots = cached_nvl_channel_tail - cached_nvl_channel_head;
                if (num_max_nvl_chunked_recv_tokens - num_used_slots >= num_max_nvl_chunked_send_tokens)
                    break;
                cached_nvl_channel_head = __shfl_sync(0xffffffffu, ld_volatile_global(nvl_channel_head.buffer()), 0);

                // Timeout check
                if (lane_id == 0 and clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf("DeepEP dispatch forwarder timeout (NVL check), channel: %d, RDMA: %d, nvl: %d, dst NVL: %d, head: %d, tail: %d\n",
                           channel_id, rdma_rank, nvl_rank, dst_nvl_rank, ld_volatile_global(nvl_channel_head.buffer()), cached_nvl_channel_tail);
                    trap();
                }
            }

            // Find next source RDMA rank (round-robin)
            start_time = clock64();
            while (true) {
                src_rdma_rank = (src_rdma_rank + 1) % kNumRDMARanks;
                if (__shfl_sync(0xffffffff, num_tokens_to_recv_from_rdma, src_rdma_rank) > 0) {
                    if (lane_id == src_rdma_rank and cached_rdma_channel_head == cached_rdma_channel_tail)
                        cached_rdma_channel_tail = static_cast<int>(ld_acquire_sys_global(rdma_channel_tail.buffer(src_rdma_rank)));
                    if (__shfl_sync(0xffffffff, cached_rdma_channel_tail > cached_rdma_channel_head, src_rdma_rank))
                        break;
                }

                // Timeout check
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES and lane_id < kNumRDMARanks) {
                    printf("DeepEP dispatch forwarder timeout (RDMA check), channel: %d, RDMA: %d, nvl: %d, dst NVL: %d, src RDMA lane: %d, head: %d, tail: %d, expected: %d\n",
                           channel_id, rdma_rank, nvl_rank, dst_nvl_rank, lane_id, cached_rdma_channel_head, cached_rdma_channel_tail, num_tokens_to_recv_from_rdma);
                    trap();
                }
            }
            auto src_rdma_head = __shfl_sync(0xffffffff, cached_rdma_channel_head, src_rdma_rank);
            auto src_rdma_tail = __shfl_sync(0xffffffff, cached_rdma_channel_tail, src_rdma_rank);

            // Iterate over every token from the RDMA buffer
            for (int i = src_rdma_head, num_tokens_sent = 0; i < src_rdma_tail; ++ i) {
                auto rdma_slot_idx = i % num_max_rdma_chunked_recv_tokens;
                auto shifted = rdma_channel_data.recv_buffer(src_rdma_rank) + rdma_slot_idx * num_bytes_per_token;
                auto src_meta = ld_nc_global(reinterpret_cast<SourceMeta*>(shifted + hidden_bytes + scale_bytes));
                lane_id == src_rdma_rank ? (num_tokens_to_recv_from_rdma -= 1) : 0;
                bool is_in_dst_nvl_rank = src_meta.is_token_in_nvl_rank(dst_nvl_rank);
                if (lane_id == src_rdma_rank) {
                    auto cached_head = is_in_dst_nvl_rank ? rdma_nvl_token_idx : -1;
                    rdma_nvl_token_idx += is_in_dst_nvl_rank;
                    if (not kCachedMode)
                        send_nvl_head[i * NUM_MAX_NVL_PEERS] = cached_head;
                }
                if (not is_in_dst_nvl_rank)
                    continue;

                // Get an empty slot
                int dst_slot_idx = (cached_nvl_channel_tail ++) % num_max_nvl_chunked_recv_tokens;
                auto dst_shifted = nvl_channel_x.buffer() + dst_slot_idx * num_bytes_per_token;

                // Copy data
#if defined(PROBEEP_MUSA_BUILD)
                // MUSA has no SM90 TMA: copy one token via warp vectorized
                // int4 loads/stores. The storage is int4-aligned by
                // get_num_bytes_per_token, and st_na_global/ld_nc_global have
                // int4 overloads.
                {
                    const auto* src_int4 = reinterpret_cast<const int4*>(shifted);
                    auto* dst_int4 = reinterpret_cast<int4*>(dst_shifted);
                    const int num_int4 = num_bytes_per_token / static_cast<int>(sizeof(int4));
                    for (int j = lane_id; j < num_int4; j += 32)
                        st_na_global(dst_int4 + j, ld_nc_global(src_int4 + j));
                    __syncwarp();
                }
#else
                if (lane_id == 0) {
                    tma_load_1d(tma_buffer, shifted, tma_mbarrier, num_bytes_per_token, false);
                    mbarrier_arrive_and_expect_tx(tma_mbarrier, num_bytes_per_token);
                }
                __syncwarp();
                mbarrier_wait(tma_mbarrier, tma_phase);
                if (lane_id == 0)
                    tma_store_1d(tma_buffer, dst_shifted, num_bytes_per_token);
                __syncwarp();
#endif

                // In case of insufficient NVL buffers, early stopping
                if ((++ num_tokens_sent) == num_max_nvl_chunked_send_tokens)
                    src_rdma_tail = i + 1;

                // Wait TMA to be finished
#if !defined(PROBEEP_MUSA_BUILD)
                tma_store_wait();
#endif
                __syncwarp();
            }

            // Sync head index
            if (lane_id == src_rdma_rank)
                forward_channel_head[dst_nvl_rank][src_rdma_rank] = (cached_rdma_channel_head = src_rdma_tail);

            // Move tail index
            __syncwarp();
            if (lane_id == 0)
                st_release_sys_global(nvl_channel_tail.buffer(), cached_nvl_channel_tail);
        }

        // Retired
        __syncwarp();
        if (lane_id == 0)
            forward_channel_retired[dst_nvl_rank] = true;
    } else if (warp_role == WarpRole::kForwarderCoordinator) {
        if (target_rank > 0) {
            if constexpr (kBalancedMode) {
                if (expert_context.expert_bank >= 0)
                    run_balanced_expert_warp(
                            expert_context, rank, channel_id,
                            target_rank - 1, lane_id, num_channels,
                            ep_named_barriers);
            }
            return;
        }

        // Forward warp coordinator
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");

        // Clean shared memory
        EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS <= 32, "Invalid number of NVL peers");
        #pragma unroll
        for (int i = lane_id; i < kNumRDMARanks * NUM_MAX_NVL_PEERS; i += 32)
            forward_channel_head[i % NUM_MAX_NVL_PEERS][i / NUM_MAX_NVL_PEERS] = 0;
        if (lane_id < NUM_MAX_NVL_PEERS)
            forward_channel_retired[lane_id] = false;
        sync_forwarder_smem();

        int last_head = 0, target_rdma = lane_id < kNumRDMARanks ? lane_id : 0;
        while (true) {
            // Find minimum head
            int min_head = std::numeric_limits<int>::max();
            #pragma unroll
            for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i) if (not forward_channel_retired[i])
                min_head = min(min_head, forward_channel_head[i][target_rdma]);
            if (__all_sync(0xffffffff, min_head == std::numeric_limits<int>::max()))
                break;

            // Update remote head
            if (min_head != std::numeric_limits<int>::max() and min_head >= last_head + num_max_rdma_chunked_send_tokens and lane_id < kNumRDMARanks) {
                nvshmemi_ibgda_amo_nonfetch_add(rdma_channel_head.buffer(rdma_rank), min_head - last_head,
                                                translate_dst_rdma_rank<kLowLatencyMode>(lane_id, nvl_rank), channel_id + num_channels, lane_id == rdma_rank);
                last_head = min_head;
            }

            // Nanosleep and let other warps work
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }
    } else {
        // NVL consumers
        // Retrieve rank offset from barrier results (each lane's register stores an RDMA rank)
        int src_nvl_rank = target_rank, total_offset = 0;
        const int local_expert_begin = rank * (num_experts / num_ranks);
        const int local_expert_end = local_expert_begin + (num_experts / num_ranks);

        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");
        if (lane_id < kNumRDMARanks and lane_id * NUM_MAX_NVL_PEERS + src_nvl_rank > 0)
            total_offset = recv_gbl_rank_prefix_sum[lane_id * NUM_MAX_NVL_PEERS + src_nvl_rank - 1];

        // Receive channel offsets
        int start_offset = 0, end_offset = 0, num_tokens_to_recv;
        auto start_time = clock64();
        while (lane_id < kNumRDMARanks) {
            start_offset = ld_volatile_global(nvl_channel_prefix_start.buffer() + lane_id);
            end_offset = ld_volatile_global(nvl_channel_prefix_end.buffer() + lane_id);
            if (start_offset < 0 and end_offset < 0) {
                start_offset = -start_offset - 1, end_offset = -end_offset - 1;
                total_offset += start_offset;
                break;
            }

            // Timeout check
            if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                printf("DeepEP dispatch NVL receiver timeout, channel: %d, RDMA: %d, nvl: %d, src RDMA: %d, src nvl: %d, start: %d, end: %d\n",
                       channel_id, rdma_rank, nvl_rank, lane_id, src_nvl_rank, start_offset, end_offset);
                trap();
            }
        }
        num_tokens_to_recv = warp_reduce_sum(end_offset - start_offset);

        // Save for combine usage
        if (lane_id < kNumRDMARanks and not kCachedMode)
            recv_gbl_channel_prefix_matrix[(lane_id * NUM_MAX_NVL_PEERS + src_nvl_rank) * num_channels + channel_id] = total_offset;
        __syncwarp();

        int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
        while (num_tokens_to_recv > 0) {
            // Check channel status by lane 0
            start_time = clock64();
            while (true) {
                // Ready to copy
                if (cached_channel_head_idx != cached_channel_tail_idx)
                    break;
                cached_channel_tail_idx = __shfl_sync(0xffffffff, ld_acquire_sys_global(nvl_channel_tail.buffer()), 0);

                // Timeout check
                if (lane_id == 0 and clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf("DeepEP dispatch NVL receiver timeout, channel: %d, RDMA: %d, nvl: %d, src NVL: %d, head: %d, tail: %d\n",
                           channel_id, rdma_rank, nvl_rank, src_nvl_rank, cached_channel_head_idx, cached_channel_tail_idx);
                    trap();
                }
            }

            // Copy data
            int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
            int pending_exec_row = 0, pending_stage_idx = 0;
            unsigned pending_route_mask = 0;
            const float* pending_scales = nullptr;

            auto issue_balanced_hidden_stores = [&](int stage_idx,
                                                    unsigned route_mask,
                                                    int lane_exec_row) {
                auto* stage_buffer = tma_buffer + stage_idx * hidden_bytes;
                auto* stage_mbarrier = balanced_tma_mbarrier + stage_idx;
                mbarrier_wait<true>(stage_mbarrier, tma_phase, stage_idx);

                while (route_mask != 0) {
                    const int route = __ffs(route_mask) - 1;
                    const int local_exec_row = __shfl_sync(
                        0xffffffffu, lane_exec_row, route);
                    if (lane_id == 0) {
                        const auto smem_ptr = static_cast<uint32_t>(
                            __cvta_generic_to_shared(stage_buffer));
                        const auto* output = recv_x +
                            local_exec_row * hidden_int4;
                        asm volatile(
                            "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint "
                            "[%0], [%1], %2, %3;\n"
                            :: "l"(output), "r"(smem_ptr),
                               "r"(static_cast<int>(hidden_bytes)),
                               "l"(kEvictNormal)
                            : "memory");
                    }
                    route_mask &= route_mask - 1;
                }
                if (lane_id == 0)
                    asm volatile("cp.async.bulk.commit_group;");
            };

            auto copy_balanced_scales = [&](const float* scales,
                                            unsigned route_mask,
                                            int lane_exec_row) {
                for (int scale = lane_id; scale < num_scales; scale += 32) {
                    const auto value = ld_nc_global(scales + scale);
                    auto routes = route_mask;
                    const auto scale_lane_mask = __activemask();
                    while (routes != 0) {
                        const int route = __ffs(routes) - 1;
                        const int local_exec_row = __shfl_sync(
                            scale_lane_mask, lane_exec_row, route);
                        st_na_global(
                            recv_x_scales +
                                local_exec_row * num_scales + scale,
                            value);
                        routes &= routes - 1;
                    }
                }
            };

            for (int chunk_idx = 0; chunk_idx < num_recv_tokens; ++ chunk_idx, -- num_tokens_to_recv) {
                int token_idx_in_buffer = (cached_channel_head_idx ++) % num_max_nvl_chunked_recv_tokens;
                auto shifted = nvl_channel_x.buffer() + token_idx_in_buffer * num_bytes_per_token;
                auto meta = ld_nc_global(reinterpret_cast<SourceMeta*>(shifted + hidden_bytes + scale_bytes));
                int64_t recv_token_idx = __shfl_sync(0xffffffff, total_offset, meta.src_rdma_rank);
                (lane_id == meta.src_rdma_rank) ? (total_offset += 1) : 0;

                if constexpr (kBalancedMode) {
                    const auto* shifted_scales = reinterpret_cast<const float*>(shifted + hidden_bytes);
                    const auto* shifted_routes = reinterpret_cast<const int*>(
                        shifted + hidden_bytes + scale_bytes + sizeof(SourceMeta));
                    const auto* shifted_weights = reinterpret_cast<const float*>(
                        shifted_routes + num_topk);

                    const int encoded_dst = lane_id < num_topk
                        ? ld_nc_global(shifted_routes + lane_id) : 0;
                    const int exec_row = encoded_dst - rank * nvs;
                    const bool is_local_route = lane_id < num_topk and
                        static_cast<unsigned>(exec_row) <
                            static_cast<unsigned>(nvs);
                    const unsigned local_route_mask = __ballot_sync(
                        0xffffffffu, is_local_route);

                    if constexpr (not kCachedMode) {
                        if (lane_id < num_topk) {
                            recv_route_rows[recv_token_idx * num_topk + lane_id] =
                                is_local_route ? exec_row : -1;
                            if (is_local_route)
                                exec_route_weight[exec_row] =
                                    ld_nc_global(shifted_weights + lane_id);
                        }
                    }
                    if (lane_id == 0 and not kCachedMode)
                        st_na_global(recv_src_meta + recv_token_idx, meta);

                    if constexpr (kCachedMode) {
                        int local_exec_rows[8];
                        #pragma unroll
                        for (int route = 0; route < 8; ++route) {
                            local_exec_rows[route] = __shfl_sync(
                                0xffffffffu, exec_row, route);
                        }

                        if (lane_id == 0) {
                            tma_load_1d(tma_buffer, shifted, tma_mbarrier,
                                        hidden_bytes, false);
                            mbarrier_arrive_and_expect_tx(tma_mbarrier,
                                                         hidden_bytes);
                        }
                        __syncwarp();
                        mbarrier_wait(tma_mbarrier, tma_phase);

                        if (lane_id == 0) {
                            #pragma unroll
                            for (int route = 0; route < 8; ++route) {
                                if (local_route_mask & (1u << route))
                                    tma_store_1d(
                                        tma_buffer,
                                        recv_x + local_exec_rows[route] * hidden_int4,
                                        hidden_bytes, false);
                            }
                        }
                        __syncwarp();
                        tma_store_wait();
                        __syncwarp();

                        // Scales are only 224 bytes on the FP8 path.  A warp
                        // load with vector fanout avoids a second TMA group and
                        // is a no-op for cached BF16 dispatch (num_scales == 0).
                        for (int scale = lane_id; scale < num_scales; scale += 32) {
                            const auto value = ld_nc_global(shifted_scales + scale);
                            #pragma unroll
                            for (int route = 0; route < 8; ++route) {
                                if (local_route_mask & (1u << route))
                                    st_na_global(
                                        recv_x_scales +
                                            local_exec_rows[route] * num_scales +
                                            scale,
                                        value);
                            }
                        }
                    } else {
                        // Resolve the current row while the previous TMA load is
                        // in flight.  Fanout copies for one token form one bulk
                        // group, so wait_group<1> safely releases the older of
                        // the two 7 KiB shared-memory stages before reuse.
                        const int stage_idx = chunk_idx & 1;
                        auto* stage_buffer = tma_buffer + stage_idx * hidden_bytes;
                        auto* stage_mbarrier = balanced_tma_mbarrier + stage_idx;

                        if (chunk_idx != 0)
                            issue_balanced_hidden_stores(
                                pending_stage_idx, pending_route_mask,
                                pending_exec_row);
                        if (chunk_idx > 1 and lane_id == 0)
                            tma_store_wait<1>();

                        if (lane_id == 0) {
                            tma_load_1d(stage_buffer, shifted, stage_mbarrier,
                                        hidden_bytes, false);
                            mbarrier_arrive_and_expect_tx(stage_mbarrier,
                                                         hidden_bytes);
                        }
                        if (chunk_idx != 0)
                            copy_balanced_scales(
                                pending_scales, pending_route_mask,
                                pending_exec_row);

                        pending_exec_row = exec_row;
                        pending_route_mask = local_route_mask;
                        pending_scales = shifted_scales;
                        pending_stage_idx = stage_idx;
                    }
                    __syncwarp();
                } else {
                    bool scale_aligned = (scale_bytes % 16 == 0);
                    auto tma_load_bytes = hidden_bytes + (scale_aligned ? scale_bytes : 0);

                    if (lane_id == 0) {
                        tma_load_1d(tma_buffer, shifted, tma_mbarrier, tma_load_bytes);
                        mbarrier_arrive_and_expect_tx(tma_mbarrier, tma_load_bytes);
                    }
                    __syncwarp();
                    mbarrier_wait(tma_mbarrier, tma_phase);
                    if (lane_id == 0) {
                        tma_store_1d(tma_buffer, recv_x + recv_token_idx * hidden_int4, hidden_bytes, false);
                        if (scale_aligned)
                            tma_store_1d(tma_buffer + hidden_bytes, recv_x_scales + recv_token_idx * num_scales, scale_bytes, false);
                    }
                    __syncwarp();
                    shifted += hidden_bytes;

                    if (not scale_aligned) {
                        UNROLLED_WARP_COPY(1, lane_id, num_scales,
                                           recv_x_scales + recv_token_idx * num_scales,
                                           reinterpret_cast<float*>(shifted),
                                           ld_nc_global, st_na_global);
                    }
                    shifted += scale_bytes;

                    if (lane_id == 0 and not kCachedMode)
                        st_na_global(recv_src_meta + recv_token_idx, meta);
                    shifted += sizeof(SourceMeta);

                    if (lane_id < num_topk) {
                        auto idx_value = static_cast<int64_t>(ld_nc_global(reinterpret_cast<int*>(shifted) + lane_id));
                        auto weight_value = ld_nc_global(reinterpret_cast<float*>(shifted + sizeof(int) * num_topk) + lane_id);
                        auto recv_idx = recv_token_idx * num_topk + lane_id;
                        idx_value = (idx_value >= local_expert_begin and idx_value < local_expert_end) ? idx_value - local_expert_begin : -1;
                        weight_value = idx_value >= 0 ? weight_value : 0.0f;
                        st_na_global(recv_topk_idx + recv_idx, idx_value);
                        st_na_global(recv_topk_weights + recv_idx, weight_value);
                    }

                    tma_store_wait();
                    __syncwarp();
                }
            }

            if constexpr (kBalancedMode and not kCachedMode) {
                issue_balanced_hidden_stores(
                    pending_stage_idx, pending_route_mask, pending_exec_row);
                copy_balanced_scales(
                    pending_scales, pending_route_mask, pending_exec_row);
                if (lane_id == 0)
                    tma_store_wait();
                __syncwarp();
            }

            // Move queue
            if (lane_id == 0)
                st_relaxed_sys_global(nvl_channel_head.buffer(), cached_channel_head_idx);
        }
    }
}

void dispatch(void* recv_x, float* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights, void* recv_src_meta,
              const void* x, const float* x_scales, const int64_t* topk_idx, const float* topk_weights,
              int* send_rdma_head, int* send_nvl_head,
              int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
              const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
              const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
              const bool* is_token_in_rank,
              int num_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
              int scale_token_stride, int scale_hidden_stride,
              void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
              void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
              int rank, int num_ranks, bool is_cached_dispatch,
              cudaStream_t stream, int num_channels, bool low_latency_mode) {
    constexpr int kNumDispatchRDMASenderWarps = 7;
    constexpr int kNumTMABytesPerWarp = 16384;
    constexpr int smem_size = kNumTMABytesPerWarp * NUM_MAX_NVL_PEERS;

    // Make sure never OOB
    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride < std::numeric_limits<int>::max());

#define DISPATCH_LAUNCH_CASE(num_rdma_ranks) { \
    auto dispatch_func = low_latency_mode ? \
        (is_cached_dispatch ? dispatch<true, num_rdma_ranks, true, kNumTMABytesPerWarp, kNumDispatchRDMASenderWarps> : \
                              dispatch<true, num_rdma_ranks, false, kNumTMABytesPerWarp, kNumDispatchRDMASenderWarps>) : \
        (is_cached_dispatch ? dispatch<false, num_rdma_ranks, true, kNumTMABytesPerWarp, kNumDispatchRDMASenderWarps> : \
                              dispatch<false, num_rdma_ranks, false, kNumTMABytesPerWarp, kNumDispatchRDMASenderWarps>); \
    SET_SHARED_MEMORY_FOR_TMA(dispatch_func); \
    LAUNCH_KERNEL(&cfg, dispatch_func, \
                  reinterpret_cast<int4*>(recv_x), recv_x_scales, recv_topk_idx, recv_topk_weights, reinterpret_cast<SourceMeta*>(recv_src_meta), \
                  reinterpret_cast<const int4*>(x), x_scales, topk_idx, topk_weights, \
                  send_rdma_head, send_nvl_head, \
                  recv_rdma_channel_prefix_matrix, recv_gbl_channel_prefix_matrix, \
                  rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, \
                  gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                  is_token_in_rank, \
                  num_tokens, hidden_int4, num_scales, num_topk, num_experts, \
                  scale_token_stride, scale_hidden_stride, \
                  rdma_buffer_ptr, num_max_rdma_chunked_send_tokens, num_max_rdma_chunked_recv_tokens, \
                  buffer_ptrs, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, \
                  rank, num_ranks, \
                  nullptr, nullptr, nullptr, 0, \
                  BalancedExpertTransportContext{}); } break

    EP_HOST_ASSERT((topk_idx == nullptr)  == (topk_weights == nullptr));
    EP_HOST_ASSERT((recv_topk_idx == nullptr) == (recv_topk_weights == nullptr));

    SETUP_LAUNCH_CONFIG(num_channels * 2, (kNumDispatchRDMASenderWarps + 1 + NUM_MAX_NVL_PEERS) * 32, stream);
    SWITCH_RDMA_RANKS(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
}

void balanced_dispatch(void* exec_x,
                       float* exec_x_scales,
                       float* exec_route_weight,
                       int* recv_route_rows,
                       void* recv_src_meta,
                       const void* x,
                       const float* x_scales,
                       const int* route_dst,
                       const float* route_weight,
                       int* send_rdma_head,
                       int* send_nvl_head,
                       int* recv_rdma_channel_prefix_matrix,
                       int* recv_gbl_channel_prefix_matrix,
                       const int* rdma_channel_prefix_matrix,
                       const int* recv_rdma_rank_prefix_sum,
                       const int* gbl_channel_prefix_matrix,
                       const int* recv_gbl_rank_prefix_sum,
                       const bool* is_token_in_rank,
                       int num_tokens,
                       int hidden_int4,
                       int num_scales,
                       int scale_token_stride,
                       int scale_hidden_stride,
                       int nvs,
                       void* rdma_buffer_ptr,
                       int num_max_rdma_chunked_send_tokens,
                       int num_max_rdma_chunked_recv_tokens,
                       void** buffer_ptrs,
                       int num_max_nvl_chunked_send_tokens,
                       int num_max_nvl_chunked_recv_tokens,
                       int rank,
                       cudaStream_t stream,
                       int num_channels,
                       const BalancedExpertTransportContext& expert_context) {
    constexpr int kNumRDMARanks = moonep::kNumServers;
    constexpr int kNumRanks = moonep::kWorldSize;
    constexpr int kNumExperts = moonep::kNumExperts;
    constexpr int kNumTopK = 8;
    constexpr int kNumDispatchRDMASenderWarps = 7;
    constexpr int kNumTMABytesPerWarp = 16384;
    constexpr int smem_size = kNumTMABytesPerWarp * NUM_MAX_NVL_PEERS;
    auto dispatch_func = dispatch<false, kNumRDMARanks, false,
                                  kNumTMABytesPerWarp,
                                  kNumDispatchRDMASenderWarps,
                                  get_num_topk_rdma_ranks(kNumRDMARanks),
                                  true>;

    SETUP_LAUNCH_CONFIG(num_channels * 2,
                        (kNumDispatchRDMASenderWarps + 1 + NUM_MAX_NVL_PEERS) * 32,
                        stream);
    SET_SHARED_MEMORY_FOR_TMA(dispatch_func);
    LAUNCH_KERNEL(&cfg, dispatch_func,
                  reinterpret_cast<int4*>(exec_x), exec_x_scales,
                  nullptr, nullptr, reinterpret_cast<SourceMeta*>(recv_src_meta),
                  reinterpret_cast<const int4*>(x), x_scales,
                  nullptr, route_weight,
                  send_rdma_head, send_nvl_head,
                  recv_rdma_channel_prefix_matrix,
                  recv_gbl_channel_prefix_matrix,
                  rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
                  gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                  is_token_in_rank,
                  num_tokens, hidden_int4, num_scales, kNumTopK, kNumExperts,
                  scale_token_stride, scale_hidden_stride,
                  rdma_buffer_ptr,
                  num_max_rdma_chunked_send_tokens,
                  num_max_rdma_chunked_recv_tokens,
                  buffer_ptrs,
                  num_max_nvl_chunked_send_tokens,
                  num_max_nvl_chunked_recv_tokens,
                  rank, kNumRanks,
                  recv_route_rows, exec_route_weight, route_dst, nvs,
                  expert_context);
}

template <bool kLowLatencyMode, int kNumTMABytesPerWarp>
__global__ void cached_notify(const int rdma_clean_offset, const int rdma_num_int_clean,
                              const int nvl_clean_offset, const int nvl_num_int_clean,
                              int* combined_rdma_head, int num_combined_tokens, int num_channels,
                              const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, int* combined_nvl_head,
                              void* rdma_buffer_ptr,
                              void** buffer_ptrs, int** barrier_signal_ptrs, int rank, int num_ranks,
                              bool is_cached_dispatch, const nvshmem_team_t rdma_team) {
    auto sm_id = static_cast<int>(blockIdx.x);
    auto thread_id = static_cast<int>(threadIdx.x);
    auto num_threads = static_cast<int>(blockDim.x);
    auto num_warps = num_threads / 32;
    auto warp_id = thread_id / 32;
    auto lane_id = get_lane_id();

    auto nvl_rank = rank % NUM_MAX_NVL_PEERS;
    auto num_rdma_ranks = num_ranks / NUM_MAX_NVL_PEERS;
    auto rdma_rank = rank / NUM_MAX_NVL_PEERS;

    // Using two SMs, which clean the RDMA/NVL buffer respectively
    if (sm_id == 0) {
        auto qps_per_rdma_rank = ibgda_get_state()->num_rc_per_pe * ibgda_get_state()->num_devices_initialized;
        for (int i = thread_id; i < qps_per_rdma_rank * (num_rdma_ranks - 1); i += num_threads) {
            auto dst_rdma_rank = (i / qps_per_rdma_rank + rdma_rank + 1) % num_rdma_ranks;
            auto qp_id = i % qps_per_rdma_rank;
            MOONEP_IBGDA_QUIET(translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), qp_id);
        }
        __syncthreads();

        // Barrier for RDMA
        if (thread_id == 32)
            nvshmem_sync_with_same_gpu_idx<kLowLatencyMode>(rdma_team);

        // Barrier for NVL
        barrier_block<NUM_MAX_NVL_PEERS, true>(barrier_signal_ptrs, nvl_rank);

        // Clean RDMA buffer
        auto rdma_buffer_ptr_int = static_cast<int*>(rdma_buffer_ptr);
        #pragma unroll
        for (int i = thread_id; i < rdma_num_int_clean; i += num_threads)
            rdma_buffer_ptr_int[rdma_clean_offset + i] = 0;

        // Clean NVL buffer
        auto nvl_buffer_ptr_int = static_cast<int*>(buffer_ptrs[nvl_rank]);
        #pragma unroll
        for (int i = thread_id; i < nvl_num_int_clean; i += num_threads)
            nvl_buffer_ptr_int[nvl_clean_offset + i] = 0;
        __syncthreads();

        // Barrier again
        if (thread_id == 32)
            nvshmem_sync_with_same_gpu_idx<kLowLatencyMode>(rdma_team);
        barrier_block<NUM_MAX_NVL_PEERS>(barrier_signal_ptrs, nvl_rank);
    } else if (sm_id == 1) {
        if (is_cached_dispatch)
            return;

        EP_DEVICE_ASSERT(num_warps >= num_channels);
        EP_DEVICE_ASSERT(num_rdma_ranks <= 32);

        // Iterate in reverse order
        if (lane_id < num_rdma_ranks and warp_id < num_channels) {
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_combined_tokens, num_channels, warp_id, token_start_idx, token_end_idx);

            // NOTES: `1 << 25` is a heuristic large number
            int last_head = 1 << 25;
            for (int token_idx = token_end_idx - 1; token_idx >= token_start_idx; -- token_idx) {
                auto current_head = __ldg(combined_rdma_head + token_idx * num_rdma_ranks + lane_id);
                if (current_head < 0) {
                    combined_rdma_head[token_idx * num_rdma_ranks + lane_id] = -last_head - 1;
                } else {
                    last_head = current_head;
                }
            }
        }
    } else {
        if (is_cached_dispatch)
            return;

        EP_DEVICE_ASSERT(num_warps >= num_channels);
        EP_DEVICE_ASSERT(rdma_channel_prefix_matrix != nullptr and rdma_rank_prefix_sum != nullptr);
        EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS <= 32, "Too many NVL peers");

        if (warp_id < num_channels) {
            constexpr int tma_batch_size = kNumTMABytesPerWarp - sizeof(uint64_t);
            constexpr int num_bytes_per_token = sizeof(int) * NUM_MAX_NVL_PEERS;
            constexpr int num_tokens_per_batch = tma_batch_size / num_bytes_per_token;
            EP_STATIC_ASSERT(num_bytes_per_token % 16 == 0, "num_bytes_per_token should be divisible by 16");

            // TMA stuffs
            extern __shared__ __align__(1024) uint8_t smem_tma_buffer[];
            auto tma_buffer = smem_tma_buffer + warp_id * kNumTMABytesPerWarp;
            auto tma_mbarrier = reinterpret_cast<uint64_t*>(tma_buffer + tma_batch_size);
            uint32_t tma_phase = 0;
            if (lane_id == 0) {
                mbarrier_init(tma_mbarrier, 1);
                fence_view_async_shared();
                fence_barrier_init();
            }
            __syncwarp();

            for (int dst_rdma_rank = sm_id - 2; dst_rdma_rank < num_rdma_ranks; dst_rdma_rank += num_channels * 2 - 2) {
                // Iterate in reverse order
                int token_start_idx = warp_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + warp_id - 1];
                int token_end_idx = rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + warp_id];
                int shift = dst_rdma_rank == 0 ? 0 : rdma_rank_prefix_sum[dst_rdma_rank - 1];
                token_start_idx += shift, token_end_idx += shift;

                // NOTES: `1 << 25` is a heuristic large number
                int last_head = 1 << 25;
                for (int batch_end_idx = token_end_idx; batch_end_idx > token_start_idx; batch_end_idx -= num_tokens_per_batch)  {
                    auto batch_start_idx = max(token_start_idx, batch_end_idx - num_tokens_per_batch);

                    if (lane_id == 0) {
                        tma_load_1d(tma_buffer, combined_nvl_head + batch_start_idx * NUM_MAX_NVL_PEERS, tma_mbarrier, (batch_end_idx - batch_start_idx) * num_bytes_per_token);
                        mbarrier_arrive_and_expect_tx(tma_mbarrier, (batch_end_idx - batch_start_idx) * num_bytes_per_token);
                    }
                    mbarrier_wait(tma_mbarrier, tma_phase);
                    __syncwarp();

                    for (int token_idx = batch_end_idx - 1; token_idx >= batch_start_idx; -- token_idx) {
                        if (lane_id < NUM_MAX_NVL_PEERS) {
                            auto current_head = reinterpret_cast<int*>(tma_buffer)[(token_idx - batch_start_idx) * NUM_MAX_NVL_PEERS + lane_id];
                            if (current_head < 0) {
                                reinterpret_cast<int*>(tma_buffer)[(token_idx - batch_start_idx) * NUM_MAX_NVL_PEERS + lane_id] = -last_head - 1;
                            } else {
                                last_head = current_head;
                            }
                        }
                    }
                    tma_store_fence();
                    __syncwarp();

                    if (lane_id == 0)
                        tma_store_1d(tma_buffer, combined_nvl_head + batch_start_idx * NUM_MAX_NVL_PEERS, (batch_end_idx - batch_start_idx) * num_bytes_per_token);
                    tma_store_wait();
                    __syncwarp();
                }
            }
        }
    }
}

void cached_notify(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights,
                   int num_ranks, int num_channels, int num_combined_tokens, int* combined_rdma_head,
                   const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, int* combined_nvl_head,
                   void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                   void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                   int** barrier_signal_ptrs, int rank, cudaStream_t stream,
                   int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                   bool is_cached_dispatch, bool low_latency_mode) {
    const int num_threads = std::max(128, 32 * num_channels);
    const int num_warps = num_threads / 32;
    const auto num_rdma_ranks = num_ranks / NUM_MAX_NVL_PEERS;
    const int kNumTMABytesPerWarp = 8192;
    const int smem_size = kNumTMABytesPerWarp * num_warps;

    // Get clean meta
    auto rdma_clean_meta = get_rdma_clean_meta(hidden_int4, num_scales, num_topk_idx, num_topk_weights, num_rdma_ranks, num_max_rdma_chunked_recv_tokens, num_channels);
    auto nvl_clean_meta = get_nvl_clean_meta(hidden_int4, num_scales, num_topk_idx, num_topk_weights, num_rdma_ranks, NUM_MAX_NVL_PEERS, num_max_nvl_chunked_recv_tokens, num_channels, is_cached_dispatch);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);
    EP_HOST_ASSERT(num_rdma_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_nvl_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_channels * 2 > 3);

    // Launch kernel
    auto cached_notify_func = low_latency_mode ? cached_notify<true, kNumTMABytesPerWarp> : cached_notify<false, kNumTMABytesPerWarp>;
    SETUP_LAUNCH_CONFIG(num_channels * 2, num_threads, stream);
    SET_SHARED_MEMORY_FOR_TMA(cached_notify_func);
    LAUNCH_KERNEL(&cfg, cached_notify_func,
                  rdma_clean_meta.first, rdma_clean_meta.second,
                  nvl_clean_meta.first, nvl_clean_meta.second,
                  combined_rdma_head, num_combined_tokens, num_channels,
                  rdma_channel_prefix_matrix, rdma_rank_prefix_sum, combined_nvl_head,
                  rdma_buffer_ptr,
                  buffer_ptrs, barrier_signal_ptrs, rank, num_ranks,
                  is_cached_dispatch, cpu_rdma_team);
}

void balanced_cached_dispatch(
        void* exec_x,
        const void* grad_out,
        const int* route_dst,
        const int* rdma_channel_prefix_matrix,
        const int* recv_rdma_rank_prefix_sum,
        const int* gbl_channel_prefix_matrix,
        const int* recv_gbl_rank_prefix_sum,
        const bool* is_token_in_rank,
        int num_tokens,
        int hidden_int4,
        int nvs,
        void* rdma_buffer_ptr,
        int num_max_rdma_chunked_send_tokens,
        int num_max_rdma_chunked_recv_tokens,
        void** buffer_ptrs,
        int num_max_nvl_chunked_send_tokens,
        int num_max_nvl_chunked_recv_tokens,
        int** barrier_signal_ptrs,
        int rank,
        cudaStream_t stream,
        int num_channels,
        int64_t num_rdma_bytes,
        int64_t num_nvl_bytes) {
    constexpr int kNumRDMARanks = moonep::kNumServers;
    constexpr int kNumRanks = moonep::kWorldSize;
    constexpr int kNumExperts = moonep::kNumExperts;
    constexpr int kNumTopK = 8;
    constexpr int kNumDispatchRDMASenderWarps = 7;
    constexpr int kNumTMABytesPerWarp = 16384;
    constexpr int smem_size = kNumTMABytesPerWarp * NUM_MAX_NVL_PEERS;

    // Cached notify is the collective queue reset for this replay.  Route and
    // weight fields retain the forward message layout even though cached
    // balanced dispatch only consumes the routes.
    cached_notify(hidden_int4, 0, kNumTopK, kNumTopK,
                  kNumRanks, num_channels, 0, nullptr,
                  nullptr, nullptr, nullptr,
                  rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens,
                  buffer_ptrs, num_max_nvl_chunked_recv_tokens,
                  barrier_signal_ptrs, rank, stream,
                  num_rdma_bytes, num_nvl_bytes, true, false);

    auto dispatch_func = dispatch<false, kNumRDMARanks, true,
                                  kNumTMABytesPerWarp,
                                  kNumDispatchRDMASenderWarps,
                                  get_num_topk_rdma_ranks(kNumRDMARanks),
                                  true>;
    SETUP_LAUNCH_CONFIG(num_channels * 2,
                        (kNumDispatchRDMASenderWarps + 1 +
                         NUM_MAX_NVL_PEERS) * 32,
                        stream);
    SET_SHARED_MEMORY_FOR_TMA(dispatch_func);
    LAUNCH_KERNEL(&cfg, dispatch_func,
                  reinterpret_cast<int4*>(exec_x), nullptr,
                  nullptr, nullptr, nullptr,
                  reinterpret_cast<const int4*>(grad_out), nullptr,
                  nullptr, nullptr,
                  nullptr, nullptr, nullptr, nullptr,
                  rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
                  gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                  is_token_in_rank,
                  num_tokens, hidden_int4, 0, kNumTopK, kNumExperts,
                  0, 0,
                  rdma_buffer_ptr,
                  num_max_rdma_chunked_send_tokens,
                  num_max_rdma_chunked_recv_tokens,
                  buffer_ptrs,
                  num_max_nvl_chunked_send_tokens,
                  num_max_nvl_chunked_recv_tokens,
                  rank, kNumRanks,
                  nullptr, nullptr, route_dst, nvs,
                  BalancedExpertTransportContext{});
}

template <int kNumRanks, bool kMaybeWithBias, typename dtype_t, int kMaxNumRanks, bool kUseTMA, int kNumStages, int kNumTMALoadBytes = 0, typename GetAddrFn, typename ReceiveTWFn>
__device__ int combine_token(bool is_token_in_rank, int head_idx,
                             int lane_id, int hidden_int4, int num_topk,
                             int4* combined_row, float* combined_topk_weights,
                             const int4* bias_0_int4, const int4* bias_1_int4,
                             int num_max_recv_tokens, const GetAddrFn& get_addr_fn, const ReceiveTWFn& recv_tw_fn,
                             uint8_t* smem_ptr, uint32_t (&tma_phase)[kNumStages]) {
    constexpr auto kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);

    // Broadcast current heads
    // Lane `i` holds the head of rank `i` and `is_token_in_rank`
    EP_STATIC_ASSERT(kMaxNumRanks <= 32, "Too many ranks");
    int num_topk_ranks = 0, topk_ranks[kMaxNumRanks], slot_indices[kMaxNumRanks];
    #pragma unroll
    for (int i = 0; i < kNumRanks; ++ i) if (__shfl_sync(0xffffffff, is_token_in_rank, i)) {
        slot_indices[num_topk_ranks] = __shfl_sync(0xffffffff, head_idx, i) % num_max_recv_tokens;
        topk_ranks[num_topk_ranks ++] = i;
    }
    EP_DEVICE_ASSERT(num_topk_ranks <= kMaxNumRanks);
    EP_STATIC_ASSERT(not (kUseTMA and kMaybeWithBias), "TMA cannot be used by receiver warps");
    EP_STATIC_ASSERT(kNumStages == 2, "Only support 2 stages now");

    // Reduce data
    if constexpr (kUseTMA) {
        constexpr int kNumTMABufferBytesPerStage = kNumTMALoadBytes * (NUM_MAX_NVL_PEERS + 1) + 16;
        EP_DEVICE_ASSERT(hidden_int4 % 32 == 0);

        auto tma_load_buffer = [=](const int& i, const int& j) -> int4* { return reinterpret_cast<int4*>(smem_ptr + i * kNumTMABufferBytesPerStage + j * kNumTMALoadBytes); };
        auto tma_store_buffer = [=](const int& i) -> int4* { return reinterpret_cast<int4*>(smem_ptr + i * kNumTMABufferBytesPerStage + NUM_MAX_NVL_PEERS * kNumTMALoadBytes); };
        auto tma_mbarrier = [=](const int& i) -> uint64_t* { return reinterpret_cast<uint64_t*>(smem_ptr + i * kNumTMABufferBytesPerStage + (NUM_MAX_NVL_PEERS + 1) * kNumTMALoadBytes); };

        // Prefetch
        if (lane_id < num_topk_ranks)
            tma_load_1d(tma_load_buffer(0, lane_id), get_addr_fn(topk_ranks[lane_id], slot_indices[lane_id], 0), tma_mbarrier(0), kNumTMALoadBytes);
        mbarrier_arrive_and_expect_tx(tma_mbarrier(0), lane_id < num_topk_ranks ? kNumTMALoadBytes : 0);
        __syncwarp();

        for (int shifted = 0, iter = 0; shifted < hidden_int4; shifted += 32, iter += 1) {
            const int stage_idx = iter % kNumStages;
            const int next_stage_idx = (iter + 1) % kNumStages;

            // Prefetch next stage
            if (shifted + 32 < hidden_int4) {
                if (lane_id < num_topk_ranks)
                    tma_load_1d(tma_load_buffer(next_stage_idx, lane_id), get_addr_fn(topk_ranks[lane_id], slot_indices[lane_id], shifted + 32), tma_mbarrier(next_stage_idx), kNumTMALoadBytes);
                mbarrier_arrive_and_expect_tx(tma_mbarrier(next_stage_idx), lane_id < num_topk_ranks ? kNumTMALoadBytes : 0);
                __syncwarp();
            }

            mbarrier_wait(tma_mbarrier(stage_idx), tma_phase[stage_idx]);
            float values[kDtypePerInt4] = {0};
            #pragma unroll
            for (int j = 0; j < num_topk_ranks; ++ j) {
                auto recv_value_dtypes =  reinterpret_cast<const dtype_t*>(tma_load_buffer(stage_idx, j) + lane_id);
                #pragma unroll
                for (int k = 0; k < kDtypePerInt4; ++ k)
                    values[k] += static_cast<float>(recv_value_dtypes[k]);
            }

            tma_store_wait<kNumStages - 1>();
            auto out_dtypes = reinterpret_cast<dtype_t*>(tma_store_buffer(stage_idx) + lane_id);
            #pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++ j)
                out_dtypes[j] = static_cast<dtype_t>(values[j]);
            tma_store_fence();
            __syncwarp();

            if (lane_id == 0)
                tma_store_1d(tma_store_buffer(stage_idx), combined_row + shifted + lane_id, kNumTMALoadBytes);
            __syncwarp();
        }

        // Flush all writes
        tma_store_wait();
    } else {
        #pragma unroll
        for (int i = lane_id; i < hidden_int4; i += 32) {
            // Read bias
            // TODO: make it as a finer-grained template
            int4 bias_0_value_int4, bias_1_value_int4;
            if constexpr (kMaybeWithBias) {
                bias_0_value_int4 = bias_0_int4 != nullptr ? ld_nc_global(bias_0_int4 + i) : make_int4(0, 0, 0, 0);
                bias_1_value_int4 = bias_1_int4 != nullptr ? ld_nc_global(bias_1_int4 + i) : make_int4(0, 0, 0, 0);
            }

            // Read buffers
            // TODO: maybe too many registers here
            int4 recv_value_int4[kMaxNumRanks];
            #pragma unroll
            for (int j = 0; j < num_topk_ranks; ++ j)
                recv_value_int4[j] = ld_nc_global(get_addr_fn(topk_ranks[j], slot_indices[j], i));

            // Clean
            // Reduce bias
            float values[kDtypePerInt4] = {0};
            if constexpr (kMaybeWithBias) {
                auto bias_0_values = reinterpret_cast<const dtype_t*>(&bias_0_value_int4);
                auto bias_1_values = reinterpret_cast<const dtype_t*>(&bias_1_value_int4);
                #pragma unroll
                for (int j = 0; j < kDtypePerInt4; ++ j)
                    values[j] = static_cast<float>(bias_0_values[j]) + static_cast<float>(bias_1_values[j]);
            }

            // Reduce all-to-all results
            #pragma unroll
            for (int j = 0; j < num_topk_ranks; ++ j) {
                auto recv_value_dtypes = reinterpret_cast<const dtype_t*>(&recv_value_int4[j]);
                #pragma unroll
                for (int k = 0; k < kDtypePerInt4; ++ k)
                    values[k] += static_cast<float>(recv_value_dtypes[k]);
            }

            // Cast back to `dtype_t` and write
            int4 out_int4;
            auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
            #pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++ j)
                out_dtypes[j] = static_cast<dtype_t>(values[j]);
            st_na_global(combined_row + i, out_int4);
        }
    }

    // Reduce `topk_weights`
    if (lane_id < num_topk) {
        float value = 0;
        #pragma unroll
        for (int i = 0; i < num_topk_ranks; ++ i)
            value += recv_tw_fn(topk_ranks[i], slot_indices[i], lane_id);
        st_na_global(combined_topk_weights + lane_id, value);
    }

    // Return the minimum top-k rank
    return topk_ranks[0];
}

template<bool kLowLatencyMode,
         int kNumRDMARanks, typename dtype_t,
         int kNumCombineForwarderWarps,
         int kNumTMABytesPerSenderWarp,
         int kNumTMABytesPerForwarderWarp,
         int kNumTopkRDMARanks = get_num_topk_rdma_ranks(kNumRDMARanks),
         int kNumWarpsPerForwarder = (kNumCombineForwarderWarps / kNumRDMARanks > 0) ? kNumCombineForwarderWarps / kNumRDMARanks : 1,
         int kNumForwarders = kNumRDMARanks * kNumWarpsPerForwarder,
         int kNumRDMAReceivers = kNumForwarders - NUM_MAX_NVL_PEERS,
         bool kBalancedMode = false,
         bool kPrecombinedBalanced = false>
__global__ void __launch_bounds__((kNumForwarders + 1) * 32, 1)
combine(int4* combined_x, float* combined_topk_weights,
        const bool* is_combined_token_in_rank,
        const int4* x, const float* topk_weights,
        const int4* bias_0, const int4* bias_1,
        const int* combined_rdma_head, const int* combined_nvl_head,
        const SourceMeta* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
        int num_tokens, int num_combined_tokens, int hidden, int num_topk,
        void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
        void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
        int rank, int num_ranks,
        const int* recv_route_rows, const float* exec_route_weight,
        const int* recv_count, int nvs) {
    EP_BAR_STATE_DECLARE_AND_INIT();
    enum class WarpRole {
        kNVLSender,
        kNVLAndRDMAForwarder,
        kRDMAReceiver,
        kCoordinator
    };

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x), num_warps = num_threads / 32;
    const auto thread_id = static_cast<int>(threadIdx.x), lane_id = get_lane_id();
    const auto num_channels = static_cast<int>(gridDim.x) / 2, channel_id = sm_id / 2;
    const bool is_forwarder_sm = sm_id % 2 == 1;

    EP_DEVICE_ASSERT(num_topk <= 32);
    EP_DEVICE_ASSERT(hidden % (sizeof(int4) / sizeof(dtype_t)) == 0);
    const auto hidden_int4 = hidden / (sizeof(int4) / sizeof(dtype_t));
    const auto hidden_bytes = hidden_int4 * sizeof(int4);
    const auto num_bytes_per_token = get_num_bytes_per_token(hidden_int4, 0, 0, num_topk);
    const int num_transport_rows = kBalancedMode ? ld_nc_global(recv_count) : num_tokens;

    // NOTES: we decouple a channel into 2 SMs
    const auto rdma_rank = rank / NUM_MAX_NVL_PEERS, nvl_rank = rank % NUM_MAX_NVL_PEERS;
    auto role_meta = [=]() -> std::pair<WarpRole, int> {
        auto warp_id = thread_id / 32;
        if (not is_forwarder_sm) {
            if (warp_id < NUM_MAX_NVL_PEERS) {
                auto shuffled_warp_id = warp_id;
                shuffled_warp_id = (shuffled_warp_id + channel_id) % NUM_MAX_NVL_PEERS;
                return {WarpRole::kNVLSender, shuffled_warp_id};
            } else if (warp_id < kNumForwarders) {
                return {WarpRole::kRDMAReceiver, warp_id - NUM_MAX_NVL_PEERS};
            } else {
                return {WarpRole::kCoordinator, 0};
            }
        } else {
            if (warp_id < kNumForwarders) {
                auto shuffled_warp_id = (warp_id + channel_id) % kNumForwarders;
                return {WarpRole::kNVLAndRDMAForwarder, shuffled_warp_id};
            } else {
                return {WarpRole::kCoordinator, 0};
            }
        }
    }();
    auto warp_role = role_meta.first;
    auto warp_id = role_meta.second;

    EP_DEVICE_ASSERT(num_warps == kNumForwarders + 1);
    auto num_max_nvl_chunked_recv_tokens_per_rdma = num_max_nvl_chunked_recv_tokens / kNumRDMARanks;

    if (warp_role == WarpRole::kNVLSender) {
        // NVL producers
        const auto dst_nvl_rank = warp_id;

        // NVL layouts
        // NOTES: to avoid deadlocks, we use separate NVL buffers for different RDMA sources
        auto dst_buffer_ptr = buffer_ptrs[dst_nvl_rank], local_buffer_ptr = buffer_ptrs[nvl_rank];
        auto nvl_channel_x = AsymBuffer<uint8_t>(dst_buffer_ptr, num_max_nvl_chunked_recv_tokens * num_bytes_per_token, NUM_MAX_NVL_PEERS, channel_id, num_channels, nvl_rank).advance_also(local_buffer_ptr);
        auto nvl_channel_head = AsymBuffer<int>(local_buffer_ptr, kNumRDMARanks, NUM_MAX_NVL_PEERS, channel_id, num_channels, dst_nvl_rank).advance_also(dst_buffer_ptr);
        auto nvl_channel_tail = AsymBuffer<int>(dst_buffer_ptr, kNumRDMARanks, NUM_MAX_NVL_PEERS, channel_id, num_channels, nvl_rank).advance_also(local_buffer_ptr);

        // TMA stuffs
        extern __shared__ __align__(1024) uint8_t smem_tma_buffer[];
        auto tma_buffer = smem_tma_buffer + dst_nvl_rank * kNumTMABytesPerSenderWarp;
        auto tma_mbarrier = reinterpret_cast<uint64_t*>(tma_buffer + num_bytes_per_token);
        uint32_t tma_phase = 0;
        if (lane_id == 0) {
            mbarrier_init(tma_mbarrier, 1);
            fence_view_async_shared();
            fence_barrier_init();
            EP_DEVICE_ASSERT(num_bytes_per_token + sizeof(uint64_t) <= kNumTMABytesPerSenderWarp);
        }
        __syncwarp();

        // Get tasks for each RDMA lane
        int token_start_idx = 0, token_end_idx = 0;
        if (lane_id < kNumRDMARanks) {
            int prefix_idx = (lane_id * NUM_MAX_NVL_PEERS + dst_nvl_rank) * num_channels + channel_id;
            token_start_idx = gbl_channel_prefix_matrix[prefix_idx];
            token_end_idx = (prefix_idx == num_channels * num_ranks - 1) ? num_transport_rows : gbl_channel_prefix_matrix[prefix_idx + 1];
        }
        __syncwarp();

        // NOTES: here the cached value of each lane is only responsible for a single RDMA buffer
        int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");

        // Iterate over all tokens and send by chunks
        int current_rdma_idx = channel_id % kNumRDMARanks;
        while (true) {
            // Exit if possible
            if (__all_sync(0xffffffff, token_start_idx >= token_end_idx))
                break;

            // Decide the next RDMA buffer to send
            bool is_lane_ready = false;
            auto start_time = clock64();
            while (true) {
                int num_used_slots = cached_channel_tail_idx - cached_channel_head_idx;
                is_lane_ready = lane_id < kNumRDMARanks and token_start_idx < token_end_idx and num_max_nvl_chunked_recv_tokens_per_rdma - num_used_slots >= num_max_nvl_chunked_send_tokens;
                if (__any_sync(0xffffffff, is_lane_ready))
                    break;

                // Retry
                if (lane_id < kNumRDMARanks and token_start_idx < token_end_idx)
                    cached_channel_head_idx = ld_volatile_global(nvl_channel_head.buffer() + lane_id);

                // Timeout check
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES and lane_id < kNumRDMARanks) {
                    printf("DeepEP combine NVL sender timeout, channel: %d, RDMA: %d, nvl: %d, dst NVL: %d, RDMA lane: %d, head: %d, tail: %d, start: %d, end: %d\n",
                           channel_id, rdma_rank, nvl_rank, dst_nvl_rank, lane_id, ld_volatile_global(nvl_channel_head.buffer() + lane_id), cached_channel_tail_idx,
                           token_start_idx, token_end_idx);
                    trap();
                }
            }

            // Sync token start index and count
            for (int i = 0; i < kNumRDMARanks; ++ i) {
                current_rdma_idx = (current_rdma_idx + 1) % kNumRDMARanks;
                if (__shfl_sync(0xffffffff, (token_start_idx >= token_end_idx) or (not is_lane_ready), current_rdma_idx))
                    continue;

                // Sync token start index
                auto token_idx = static_cast<int64_t>(__shfl_sync(0xffffffff, token_start_idx, current_rdma_idx));
                int num_tokens_in_chunk = __shfl_sync(0xffffffff, min(num_max_nvl_chunked_send_tokens, token_end_idx - token_start_idx), current_rdma_idx);

                // Send by chunk
                for (int chunk_idx = 0; chunk_idx < num_tokens_in_chunk; ++ chunk_idx, ++ token_idx) {
                    // Get an empty slot
                    int dst_slot_idx = 0;
                    if (lane_id == current_rdma_idx) {
                        dst_slot_idx = (cached_channel_tail_idx ++) % num_max_nvl_chunked_recv_tokens_per_rdma;
                        dst_slot_idx = current_rdma_idx * num_max_nvl_chunked_recv_tokens_per_rdma + dst_slot_idx;
                    }
                    dst_slot_idx = __shfl_sync(0xffffffff, dst_slot_idx, current_rdma_idx);

                    // Load data.  Balanced execution is already expert-grouped;
                    // gather this transport row's local assignment rows and
                    // reduce directly into the NVL message staging buffer.
                    // A null weight pointer selects dispatch-backward's plain
                    // sum; forward combine supplies the saved route weights.
                    auto shifted_x_buffers = nvl_channel_x.buffer() + dst_slot_idx * num_bytes_per_token;
                    if constexpr (kBalancedMode and not kPrecombinedBalanced) {
                        if (lane_id == 0)
                            tma_store_wait();
                        __syncwarp();

                        // Fetch route metadata once with lanes 0..7 and keep a
                        // warp-uniform active mask.  The common single-route path
                        // broadcasts once; the multi-route path broadcasts routes
                        // as it consumes them instead of keeping two eight-element
                        // arrays live across the entire hidden-row loop.
                        int lane_exec_row = -1;
                        float lane_route_weight = 1.0f;
                        if (lane_id < 8) {
                            lane_exec_row = ld_nc_global(
                                recv_route_rows + token_idx * num_topk + lane_id);
                            if (lane_exec_row >= 0 and exec_route_weight != nullptr)
                                lane_route_weight = ld_nc_global(
                                    exec_route_weight + lane_exec_row);
                        }

                        const unsigned active_route_mask = __ballot_sync(
                            0xffffffff, lane_id < 8 and lane_exec_row >= 0);
                        const int num_active_routes = __popc(active_route_mask);
                        const int first_route_lane = num_active_routes == 0
                            ? 0 : __ffs(active_route_mask) - 1;
                        const int first_exec_row = __shfl_sync(
                            0xffffffff, lane_exec_row, first_route_lane);
                        const float first_route_weight = __shfl_sync(
                            0xffffffff, lane_route_weight, first_route_lane);

                        constexpr int kBF16x2PerInt4 = sizeof(int4) / sizeof(__nv_bfloat162);
                        for (int i = lane_id; i < hidden_int4; i += 32) {
                            int4 packed_sum{};
                            if (num_active_routes == 1 and exec_route_weight == nullptr) {
                                // Combine-backward has no gate weight.  A token
                                // with one local route needs no arithmetic.
                                packed_sum = ld_nc_global(
                                    x + first_exec_row * hidden_int4 + i);
                            } else if (num_active_routes == 1) {
                                // The common forward case on a rank is one
                                // local route: one vector load, four BF16x2
                                // converts/multiplies, and one vector store.
                                const int4 packed = ld_nc_global(
                                    x + first_exec_row * hidden_int4 + i);
                                const auto* packed_values =
                                    reinterpret_cast<const __nv_bfloat162*>(&packed);
                                auto* packed_sum_values =
                                    reinterpret_cast<__nv_bfloat162*>(&packed_sum);
                                const float weight = first_route_weight;
                                #pragma unroll
                                for (int pair = 0; pair < kBF16x2PerInt4; ++pair) {
                                    const float2 values = __bfloat1622float2(
                                        packed_values[pair]);
                                    packed_sum_values[pair] = __floats2bfloat162_rn(
                                        values.x * weight, values.y * weight);
                                }
                            } else {
                                float2 sums[kBF16x2PerInt4];
                                #pragma unroll
                                for (int pair = 0; pair < kBF16x2PerInt4; ++pair)
                                    sums[pair] = make_float2(0.0f, 0.0f);

                                unsigned remaining_routes = active_route_mask;
                                while (remaining_routes != 0) {
                                    const int route_lane = __ffs(remaining_routes) - 1;
                                    remaining_routes &= remaining_routes - 1;
                                    const int exec_row = __shfl_sync(
                                        0xffffffff, lane_exec_row, route_lane);
                                    const int4 packed = ld_nc_global(
                                        x + exec_row * hidden_int4 + i);
                                    const auto* packed_values =
                                        reinterpret_cast<const __nv_bfloat162*>(&packed);
                                    const float weight = exec_route_weight == nullptr
                                        ? 1.0f : __shfl_sync(
                                            0xffffffff, lane_route_weight, route_lane);
                                    #pragma unroll
                                    for (int pair = 0; pair < kBF16x2PerInt4; ++pair) {
                                        const float2 values = __bfloat1622float2(
                                            packed_values[pair]);
                                        sums[pair].x += values.x * weight;
                                        sums[pair].y += values.y * weight;
                                    }
                                }

                                auto* packed_sum_values =
                                    reinterpret_cast<__nv_bfloat162*>(&packed_sum);
                                #pragma unroll
                                for (int pair = 0; pair < kBF16x2PerInt4; ++pair)
                                    packed_sum_values[pair] = __floats2bfloat162_rn(
                                        sums[pair].x, sums[pair].y);
                            }
                            reinterpret_cast<int4*>(tma_buffer)[i] = packed_sum;
                        }
                        __syncwarp();
                    } else {
                        auto shifted_x = x + token_idx * hidden_int4;
                        if (lane_id == 0) {
                            tma_store_wait();
                            tma_load_1d(tma_buffer, shifted_x, tma_mbarrier, hidden_bytes);
                            mbarrier_arrive_and_expect_tx(tma_mbarrier, hidden_bytes);
                        }
                        __syncwarp();
                        mbarrier_wait(tma_mbarrier, tma_phase);
                    }

                    // Load source meta
                    if (lane_id == num_topk)
                        *reinterpret_cast<SourceMeta*>(tma_buffer + hidden_bytes) = ld_nc_global(src_meta + token_idx);

                    // Load `topk_weights`
                    if (lane_id < num_topk) {
                        *reinterpret_cast<float*>(tma_buffer + hidden_bytes + sizeof(SourceMeta) + lane_id * sizeof(float)) =
                            kBalancedMode ? 0.0f : ld_nc_global(topk_weights + token_idx * num_topk + lane_id);
                    }

                    // Issue TMA store
                    tma_store_fence();
                    __syncwarp();
                    if (lane_id == 0)
                        tma_store_1d(tma_buffer, shifted_x_buffers, num_bytes_per_token, false);
                }
                lane_id == current_rdma_idx ? (token_start_idx = static_cast<int>(token_idx)) : 0;
            }

            // Move queue tail
            tma_store_wait();
            __syncwarp();
            if (lane_id < kNumRDMARanks and is_lane_ready)
                st_release_sys_global(nvl_channel_tail.buffer() + lane_id, cached_channel_tail_idx);
        }
    } else {
        // Combiners and coordinators
        // RDMA symmetric layout
        auto rdma_channel_data = SymBuffer<int8_t>(rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens * num_bytes_per_token, kNumRDMARanks, channel_id, num_channels);
        auto rdma_channel_head = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);
        auto rdma_channel_tail = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);

        // NVL layouts
        void* local_nvl_buffer = buffer_ptrs[nvl_rank];
        void* nvl_buffers[NUM_MAX_NVL_PEERS];
        #pragma unroll
        for (int i = 0; i < NUM_MAX_NVL_PEERS; ++ i)
            nvl_buffers[i] = buffer_ptrs[i];
        auto nvl_channel_x = AsymBuffer<uint8_t>(local_nvl_buffer, num_max_nvl_chunked_recv_tokens * num_bytes_per_token, NUM_MAX_NVL_PEERS, channel_id, num_channels).advance_also<NUM_MAX_NVL_PEERS>(nvl_buffers);
        auto nvl_channel_head = AsymBuffer<int, NUM_MAX_NVL_PEERS>(nvl_buffers, kNumRDMARanks, NUM_MAX_NVL_PEERS, channel_id, num_channels, nvl_rank).advance_also(local_nvl_buffer);
        auto nvl_channel_tail = AsymBuffer<int>(local_nvl_buffer, kNumRDMARanks, NUM_MAX_NVL_PEERS, channel_id, num_channels).advance_also<NUM_MAX_NVL_PEERS>(nvl_buffers);

        // Combiner warp synchronization
        __shared__ volatile int forwarder_nvl_head[kNumForwarders][NUM_MAX_NVL_PEERS];
        __shared__ volatile bool forwarder_retired[kNumForwarders];
        __shared__ volatile int rdma_receiver_rdma_head[kNumRDMAReceivers][kNumRDMARanks];
        __shared__ volatile bool rdma_receiver_retired[kNumRDMAReceivers];
        auto sync_forwarder_smem = [=]() { EP_BAR_SYNC_ID(0, (kNumForwarders + 1) * 32); };
        auto sync_rdma_receiver_smem = [=]() { EP_BAR_SYNC_ID(1, (kNumRDMAReceivers + 1) * 32); };

        if (warp_role == WarpRole::kNVLAndRDMAForwarder) {
            // Receive from NVL ranks and forward to RDMA ranks
            // NOTES: this part is using "large warps" for each RDMA ranks
            const auto dst_rdma_rank = warp_id / kNumWarpsPerForwarder;
            const auto sub_warp_id = warp_id % kNumWarpsPerForwarder;
            auto send_buffer = dst_rdma_rank == rdma_rank ? rdma_channel_data.recv_buffer(dst_rdma_rank) : rdma_channel_data.send_buffer(dst_rdma_rank);
            auto sync_large_warp = [=]() {
                if (kNumWarpsPerForwarder == 1) {
                    __syncwarp();
                } else {
                    EP_BAR_SYNC_EXPR(dst_rdma_rank + 2, kNumWarpsPerForwarder * 32);
                }
            };
            EP_STATIC_ASSERT(kNumWarpsPerForwarder == 1 or kNumRDMARanks + 2 <= 16, "Barriers are not enough");

            // TMA stuffs
            constexpr int kNumStages = 2;
            constexpr int kNumTMALoadBytes = sizeof(int4) * 32;
            constexpr int kNumTMABufferBytesPerStage = kNumTMALoadBytes * (NUM_MAX_NVL_PEERS + 1) + 16;
            EP_STATIC_ASSERT(kNumTMABufferBytesPerStage * kNumStages <= kNumTMABytesPerForwarderWarp, "TMA buffer is not larger enough");

            extern __shared__ __align__(1024) uint8_t smem_buffer[];
            auto smem_ptr = smem_buffer + warp_id * kNumStages * kNumTMABufferBytesPerStage;
            auto tma_mbarrier = [=](const int& i) { return reinterpret_cast<uint64_t*>(smem_ptr + i * kNumTMABufferBytesPerStage + kNumTMALoadBytes * (NUM_MAX_NVL_PEERS + 1)); };
            uint32_t tma_phase[kNumStages] = {0};
            if (lane_id < kNumStages) {
                mbarrier_init(tma_mbarrier(lane_id), 32);
                fence_view_async_shared();
                fence_barrier_init();
            }
            __syncwarp();

            // Advance to the corresponding NVL buffer
            nvl_channel_x.advance(dst_rdma_rank * num_max_nvl_chunked_recv_tokens_per_rdma * num_bytes_per_token);
            nvl_channel_head.advance(dst_rdma_rank);
            nvl_channel_tail.advance(dst_rdma_rank);

            // Clean shared memory and sync
            EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS <= 32, "Invalid number of NVL peers");
            lane_id < NUM_MAX_NVL_PEERS ? (forwarder_nvl_head[warp_id][lane_id] = 0) : 0;
            lane_id == 0 ? (forwarder_retired[warp_id] = false) : false;
            sync_forwarder_smem();

            // Get count and cached head
            int cached_nvl_channel_tail_idx = 0;
            int num_tokens_to_combine = rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id];
            int num_tokens_prefix = channel_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id - 1];
            num_tokens_to_combine -= num_tokens_prefix;
            num_tokens_prefix += dst_rdma_rank == 0 ? 0 : rdma_rank_prefix_sum[dst_rdma_rank - 1];
            combined_nvl_head += num_tokens_prefix * NUM_MAX_NVL_PEERS;

            // Iterate over all tokens and combine by chunks
            for (int token_start_idx = 0; token_start_idx < num_tokens_to_combine; token_start_idx += num_max_rdma_chunked_send_tokens) {
                // Check destination queue emptiness, or wait a buffer to be released
                auto token_end_idx = min(token_start_idx + num_max_rdma_chunked_send_tokens, num_tokens_to_combine);
                auto num_chunked_tokens = token_end_idx - token_start_idx;
                auto start_time = clock64();
                while (sub_warp_id == 0 and lane_id == 0) {
                    // Inequality: `num_max_rdma_chunked_recv_tokens - (tail - head) >= num_chunked_tokens`
                    // Here, `token_start_idx` is the actual tail
                    int num_used_slots = token_start_idx - ld_volatile_global(rdma_channel_head.buffer(dst_rdma_rank));
                    if (num_max_rdma_chunked_recv_tokens - num_used_slots >= num_chunked_tokens)
                        break;

                    // Timeout check
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("DeepEP combine forwarder (RDMA check) timeout, channel: %d, RDMA: %d, nvl: %d, dst RDMA: %d, head: %ld, tail: %d, chunked: %d\n",
                               channel_id, rdma_rank, nvl_rank, dst_rdma_rank, ld_volatile_global(rdma_channel_head.buffer(dst_rdma_rank)), token_start_idx, num_chunked_tokens);
                        trap();
                    }
                }
                sync_large_warp();

                // Combine and write to the RDMA buffer
                for (int token_idx = token_start_idx + sub_warp_id; token_idx < token_end_idx; token_idx += kNumWarpsPerForwarder) {
                    // Read expected head
                    EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");
                    int expected_head = -1;
                    if (lane_id < NUM_MAX_NVL_PEERS) {
                        expected_head = ld_nc_global(combined_nvl_head + token_idx * NUM_MAX_NVL_PEERS + lane_id);
                        expected_head < 0 ? (forwarder_nvl_head[warp_id][lane_id] = -expected_head - 1) : (forwarder_nvl_head[warp_id][lane_id] = expected_head);
                    }

                    // Wait lanes to be ready
                    start_time = clock64();
                    while (cached_nvl_channel_tail_idx <= expected_head) {
                        cached_nvl_channel_tail_idx = ld_acquire_sys_global(nvl_channel_tail.buffer(lane_id));

                        // Timeout check
                        if (clock64() - start_time > NUM_TIMEOUT_CYCLES and lane_id < NUM_MAX_NVL_PEERS) {
                            printf("DeepEP combine forwarder (NVL check) timeout, channel: %d, RDMA: %d, nvl: %d, src NVL: %d, dst RDMA: %d, tail: %d, waiting: %d, total: %d, sub: %d, large: %d, expected: %d\n",
                                   channel_id, rdma_rank, nvl_rank, lane_id, dst_rdma_rank, cached_nvl_channel_tail_idx, token_idx, num_tokens_to_combine, sub_warp_id, kNumWarpsPerForwarder, expected_head);
                            trap();
                        }
                    }

                    // Combine current token
                    auto rdma_slot_idx = token_idx % num_max_rdma_chunked_recv_tokens;
                    void* shifted = send_buffer + rdma_slot_idx * num_bytes_per_token;
                    auto get_addr_fn = [&](int src_nvl_rank, int slot_idx, int hidden_int4_idx) -> int4* { return reinterpret_cast<int4*>(nvl_channel_x.buffer(src_nvl_rank) + slot_idx * num_bytes_per_token) + hidden_int4_idx; };
                    auto recv_tw_fn = [&](int src_nvl_rank, int slot_idx, int topk_idx) -> float { return ld_nc_global(reinterpret_cast<float*>(nvl_channel_x.buffer(src_nvl_rank) + slot_idx * num_bytes_per_token + hidden_bytes + sizeof(SourceMeta)) + topk_idx); };
                    combine_token<NUM_MAX_NVL_PEERS, false, dtype_t, NUM_MAX_NVL_PEERS, true, kNumStages, kNumTMALoadBytes>(expected_head >= 0,
                                                                                                                            expected_head, lane_id,
                                                                                                                            hidden_int4, kBalancedMode ? 0 : num_topk,
                                                                                                                            static_cast<int4*>(shifted),
                                                                                                                            reinterpret_cast<float*>(static_cast<int8_t*>(shifted) + hidden_bytes + sizeof(SourceMeta)),
                                                                                                                            nullptr, nullptr, num_max_nvl_chunked_recv_tokens_per_rdma, get_addr_fn, recv_tw_fn,
                                                                                                                            smem_ptr, tma_phase);

                    // Update head
                    if (lane_id < NUM_MAX_NVL_PEERS)
                        expected_head < 0 ? (forwarder_nvl_head[warp_id][lane_id] = -expected_head - 1) : (forwarder_nvl_head[warp_id][lane_id] = expected_head + 1);
                }
                sync_large_warp();

                // Issue RDMA send
                if (sub_warp_id == kNumWarpsPerForwarder - 1) {
                    if (dst_rdma_rank != rdma_rank) {
                        auto rdma_slot_idx = token_start_idx % num_max_rdma_chunked_recv_tokens;
                        const size_t num_bytes_per_msg = num_chunked_tokens * num_bytes_per_token;
                        const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_channel_data.recv_buffer(rdma_rank) + rdma_slot_idx * num_bytes_per_token);
                        const auto src_ptr = reinterpret_cast<uint64_t>(rdma_channel_data.send_buffer(dst_rdma_rank) + rdma_slot_idx * num_bytes_per_token);
                        nvshmemi_ibgda_put_nbi_warp<true>(dst_ptr, src_ptr, num_bytes_per_msg,
                                                          translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), channel_id, lane_id, 0);
                    } else {
                        memory_fence();
                    }

                    // Write new RDMA tail
                    __syncwarp();
                    if (lane_id == 0) {
                        nvshmemi_ibgda_amo_nonfetch_add(rdma_channel_tail.buffer(rdma_rank), num_chunked_tokens,
                                                        translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), channel_id, dst_rdma_rank == rdma_rank);
                    }
                }
            }

            // Retired
            __syncwarp();
            if (lane_id == 0)
                forwarder_retired[warp_id] = true;
        } else if (warp_role == WarpRole::kRDMAReceiver) {
            // Receive from RDMA ranks and write to the output tensor
            // Clean shared memory and sync
            EP_DEVICE_ASSERT(kNumRDMARanks <= 32);
            lane_id < kNumRDMARanks ? (rdma_receiver_rdma_head[warp_id][lane_id] = 0) : 0;
            lane_id == 0 ? (rdma_receiver_retired[warp_id] = false) : 0;
            sync_rdma_receiver_smem();

            // The same tokens as the dispatch process
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_combined_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

            // Iterate over all tokens and combine
            int cached_channel_tail_idx = 0;
            for (int64_t token_idx = token_start_idx + warp_id; token_idx < token_end_idx; token_idx += kNumRDMAReceivers) {
                // Read expected head
                EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");
                int expected_head = -1;
                if (lane_id < kNumRDMARanks) {
                    expected_head = ld_nc_global(combined_rdma_head + token_idx * kNumRDMARanks + lane_id);
                    (expected_head < 0) ? (rdma_receiver_rdma_head[warp_id][lane_id] = -expected_head - 1) : (rdma_receiver_rdma_head[warp_id][lane_id] = expected_head);
                }

                // Wait lanes to be ready
                auto start_time = clock64();
                while (cached_channel_tail_idx <= expected_head) {
                    cached_channel_tail_idx = static_cast<int>(ld_acquire_sys_global(rdma_channel_tail.buffer(lane_id)));

                    // Timeout check
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("DeepEP combine RDMA receiver timeout, channel: %d, RDMA: %d, nvl: %d, src RDMA: %d, tail: %d, waiting: %ld, expect: %d\n",
                               channel_id, rdma_rank, nvl_rank, lane_id, cached_channel_tail_idx, token_idx, expected_head);
                        trap();
                    }
                }
                __syncwarp();

                // Combine current token
                auto get_addr_fn = [&](int src_rdma_rank, int slot_idx, int hidden_int4_idx) -> int4* { return reinterpret_cast<int4*>(rdma_channel_data.recv_buffer(src_rdma_rank) + slot_idx * num_bytes_per_token) + hidden_int4_idx;};
                auto recv_tw_fn = [&](int src_rdma_rank, int slot_idx, int topk_idx) -> float { return ld_nc_global(reinterpret_cast<const float*>(rdma_channel_data.recv_buffer(src_rdma_rank) + slot_idx * num_bytes_per_token + hidden_bytes + sizeof(SourceMeta)) + topk_idx);};
                uint32_t dummy_tma_phases[2];
                combine_token<kNumRDMARanks, true, dtype_t, kNumTopkRDMARanks, false, 2>(expected_head >= 0,
                                                                                      expected_head, lane_id,
                                                                                      hidden_int4, kBalancedMode ? 0 : num_topk,
                                                                                      combined_x + token_idx * hidden_int4,
                                                                                      kBalancedMode ? nullptr : combined_topk_weights + token_idx * num_topk,
                                                                                      bias_0 == nullptr ? nullptr : bias_0 + token_idx * hidden_int4,
                                                                                      bias_1 == nullptr ? nullptr : bias_1 + token_idx * hidden_int4,
                                                                                      num_max_rdma_chunked_recv_tokens, get_addr_fn, recv_tw_fn,
                                                                                      nullptr, dummy_tma_phases);
            }

            // Retired
            __syncwarp();
            if (lane_id == 0)
                rdma_receiver_retired[warp_id] = true;
        } else {
            // Coordinator
            // Sync shared memory status
            is_forwarder_sm ? sync_forwarder_smem() : sync_rdma_receiver_smem();
            const auto num_warps_per_rdma_rank = kNumForwarders / kNumRDMARanks;

            int last_rdma_head = 0;
            int last_nvl_head[kNumRDMARanks] = {0};
            int dst_rdma_rank = lane_id < kNumRDMARanks ? lane_id : 0;
            int dst_nvl_rank = lane_id < NUM_MAX_NVL_PEERS ? lane_id : 0;
            EP_STATIC_ASSERT(kNumCombineForwarderWarps <= 32, "Invalid number of forwarder warps");
            while (true) {
                // Retired
                if (not is_forwarder_sm and __all_sync(0xffffffff, lane_id >= kNumRDMAReceivers or rdma_receiver_retired[lane_id]))
                    break;
                if (is_forwarder_sm and __all_sync(0xffffffff, lane_id >= kNumForwarders or forwarder_retired[lane_id]))
                    break;

                // Find minimum head for RDMA ranks
                if (not is_forwarder_sm) {
                    int min_head = std::numeric_limits<int>::max();
                    #pragma unroll
                    for (int i = 0; i < kNumRDMAReceivers; ++ i) if (not rdma_receiver_retired[i])
                        min_head = min(min_head, rdma_receiver_rdma_head[i][dst_rdma_rank]);
                    if (min_head != std::numeric_limits<int>::max() and min_head >= last_rdma_head + num_max_rdma_chunked_send_tokens and lane_id < kNumRDMARanks) {
                        nvshmemi_ibgda_amo_nonfetch_add(rdma_channel_head.buffer(rdma_rank), min_head - last_rdma_head,
                                                        translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank), channel_id + num_channels, dst_rdma_rank == rdma_rank);
                        last_rdma_head = min_head;
                    }
                } else {
                    // Find minimum head for NVL ranks
                    #pragma unroll
                    for (int i = 0; i < kNumRDMARanks; ++ i) {
                        int min_head = std::numeric_limits<int>::max();
                        #pragma unroll
                        for (int j = 0; j < num_warps_per_rdma_rank; ++ j) if (not forwarder_retired[i * num_warps_per_rdma_rank + j])
                            min_head = min(min_head, forwarder_nvl_head[i * num_warps_per_rdma_rank + j][dst_nvl_rank]);
                        if (min_head != std::numeric_limits<int>::max() and min_head > last_nvl_head[i] and lane_id < NUM_MAX_NVL_PEERS)
                            st_relaxed_sys_global(nvl_channel_head.buffer_by(dst_nvl_rank) + i, last_nvl_head[i] = min_head);
                    }
                }

                // Nanosleep and let other warps work
                __nanosleep(NUM_WAIT_NANOSECONDS);
            }
        }
    }
}

void combine(cudaDataType_t type,
             void* combined_x, float* combined_topk_weights,
             const bool* is_combined_token_in_rank,
             const void* x, const float* topk_weights,
             const void* bias_0, const void* bias_1,
             const int* combined_rdma_head, const int* combined_nvl_head,
             const void* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
             int num_tokens, int num_combined_tokens, int hidden, int num_topk,
             void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
             void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
             int rank, int num_ranks, cudaStream_t stream, int num_channels, bool low_latency_mode) {
    constexpr int kNumCombineForwarderWarps = 24;
    constexpr int kNumTMABytesPerSenderWarp = 16384;
    constexpr int kNumTMABytesPerForwarderWarp = 9248;
    constexpr int smem_size = std::max(kNumTMABytesPerSenderWarp * NUM_MAX_NVL_PEERS, kNumTMABytesPerForwarderWarp * kNumCombineForwarderWarps);

#define COMBINE_LAUNCH_CASE(num_rdma_ranks) { \
    auto combine_func = low_latency_mode ? \
        combine<true, num_rdma_ranks, nv_bfloat16, kNumCombineForwarderWarps, kNumTMABytesPerSenderWarp, kNumTMABytesPerForwarderWarp> : combine<false, num_rdma_ranks, nv_bfloat16, kNumCombineForwarderWarps, kNumTMABytesPerSenderWarp, kNumTMABytesPerForwarderWarp>; \
    SET_SHARED_MEMORY_FOR_TMA(combine_func); \
    LAUNCH_KERNEL(&cfg, combine_func, \
                  reinterpret_cast<int4*>(combined_x), combined_topk_weights, is_combined_token_in_rank, \
                  reinterpret_cast<const int4*>(x), topk_weights, \
                  reinterpret_cast<const int4*>(bias_0), reinterpret_cast<const int4*>(bias_1), \
                  combined_rdma_head, combined_nvl_head, \
                  reinterpret_cast<const SourceMeta*>(src_meta), rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix, \
                  num_tokens, num_combined_tokens, hidden, num_topk, \
                  rdma_buffer_ptr, num_max_rdma_chunked_send_tokens, num_max_rdma_chunked_recv_tokens, \
                  buffer_ptrs, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, \
                  rank, num_ranks, \
                  nullptr, nullptr, nullptr, 0); } break

    int num_rdma_ranks = num_ranks / NUM_MAX_NVL_PEERS;
    auto num_warps_per_forwarder = std::max(kNumCombineForwarderWarps / num_rdma_ranks, 1);
    int num_forwarder_warps = num_rdma_ranks * num_warps_per_forwarder;
    EP_HOST_ASSERT(num_rdma_ranks <= kNumCombineForwarderWarps);
    EP_HOST_ASSERT(num_forwarder_warps > NUM_MAX_NVL_PEERS and num_forwarder_warps % num_rdma_ranks == 0);
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens % num_rdma_ranks == 0);
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens / num_rdma_ranks > std::max(num_max_rdma_chunked_send_tokens, num_max_nvl_chunked_send_tokens));
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens / num_rdma_ranks - num_warps_per_forwarder >= num_max_nvl_chunked_send_tokens);
    EP_HOST_ASSERT(num_max_rdma_chunked_send_tokens >= num_warps_per_forwarder);
    EP_HOST_ASSERT(type == CUDA_R_16BF);

    SETUP_LAUNCH_CONFIG(num_channels * 2, (num_forwarder_warps + 1) * 32, stream);
    SWITCH_RDMA_RANKS(COMBINE_LAUNCH_CASE);
#undef COMBINE_LAUNCH_CASE
}

void balanced_combine(void* combined_x,
                      const bool* is_combined_token_in_rank,
                      const void* exec_y,
                      const float* exec_route_weight,
                      const int* recv_route_rows,
                      const int* recv_count,
                      const int* combined_rdma_head,
                      const int* combined_nvl_head,
                      const void* src_meta,
                      const int* rdma_channel_prefix_matrix,
                      const int* rdma_rank_prefix_sum,
                      const int* gbl_channel_prefix_matrix,
                      int num_combined_tokens,
                      int hidden,
                      int nvs,
                      void* rdma_buffer_ptr,
                      int num_max_rdma_chunked_send_tokens,
                      int num_max_rdma_chunked_recv_tokens,
                      void** buffer_ptrs,
                      int num_max_nvl_chunked_send_tokens,
                      int num_max_nvl_chunked_recv_tokens,
                      int rank,
                      cudaStream_t stream,
                      int num_channels) {
    constexpr int kNumRDMARanks = moonep::kNumServers;
    constexpr int kNumRanks = moonep::kWorldSize;
    constexpr int kNumTopK = 8;
    constexpr int kNumCombineForwarderWarps = 24;
    constexpr int kNumTMABytesPerSenderWarp = 16384;
    constexpr int kNumTMABytesPerForwarderWarp = 9248;
    constexpr int kNumTopkRDMARanks = get_num_topk_rdma_ranks(kNumRDMARanks);
    constexpr int kNumWarpsPerForwarder = kNumCombineForwarderWarps / kNumRDMARanks;
    constexpr int kNumForwarders = kNumRDMARanks * kNumWarpsPerForwarder;
    constexpr int kNumRDMAReceivers = kNumForwarders - NUM_MAX_NVL_PEERS;
    constexpr int smem_size = std::max(
        kNumTMABytesPerSenderWarp * NUM_MAX_NVL_PEERS,
        kNumTMABytesPerForwarderWarp * kNumCombineForwarderWarps);

    auto combine_func = combine<false, kNumRDMARanks, nv_bfloat16,
                                kNumCombineForwarderWarps,
                                kNumTMABytesPerSenderWarp,
                                kNumTMABytesPerForwarderWarp,
                                kNumTopkRDMARanks,
                                kNumWarpsPerForwarder,
                                kNumForwarders,
                                kNumRDMAReceivers,
                                true,
                                true>;
    SETUP_LAUNCH_CONFIG(num_channels * 2,
                        (kNumForwarders + 1) * 32,
                        stream);
    SET_SHARED_MEMORY_FOR_TMA(combine_func);
    LAUNCH_KERNEL(&cfg, combine_func,
                  reinterpret_cast<int4*>(combined_x), nullptr,
                  is_combined_token_in_rank,
                  reinterpret_cast<const int4*>(exec_y), nullptr,
                  nullptr, nullptr,
                  combined_rdma_head, combined_nvl_head,
                  reinterpret_cast<const SourceMeta*>(src_meta),
                  rdma_channel_prefix_matrix,
                  rdma_rank_prefix_sum,
                  gbl_channel_prefix_matrix,
                  nvs, num_combined_tokens, hidden, kNumTopK,
                  rdma_buffer_ptr,
                  num_max_rdma_chunked_send_tokens,
                  num_max_rdma_chunked_recv_tokens,
                  buffer_ptrs,
                  num_max_nvl_chunked_send_tokens,
                  num_max_nvl_chunked_recv_tokens,
                  rank, kNumRanks,
                  recv_route_rows, exec_route_weight, recv_count, nvs);
}

} // namespace internode

} // namespace deep_ep
