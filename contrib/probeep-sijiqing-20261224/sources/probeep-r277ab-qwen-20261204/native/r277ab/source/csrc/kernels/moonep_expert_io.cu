// Copyright (c) 2026 PKU-DASYS and Dots-Infra
//
// Direct NVL weight synchronization and deterministic FP32 gradient reduction
// adapted from UltraEP commit 94cab099b44fffa99a82fea99e7c12d89cf65e4f.
// The UltraEP runtime, NVSHMEM, relay path, and VMM are intentionally absent.
// See NOTICE for the vendored-source license.
// SPDX-License-Identifier: MIT

#include "configs.cuh"
#include "exception.cuh"
#include "moonep_exchange.cuh"
#include "moonep_expert_io.cuh"
#include "utils.cuh"

#include "../moonep_runtime.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace deep_ep::moonep {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kCtasPerExpertShard = 4;
constexpr int kCrossServerMaterializeCtas = 32;

__global__ __launch_bounds__(kThreadsPerBlock)
void fp8_dequantize_rows_out_kernel(
        const __nv_fp8_storage_t* __restrict__ input,
        const float* __restrict__ scales,
        const std::int32_t* __restrict__ row_end,
        __nv_bfloat16* __restrict__ output,
        int max_rows,
        int hidden,
        int scales_per_row) {
    const int row = static_cast<int>(blockIdx.x);
    const int valid_rows = __ldg(row_end);
    EP_DEVICE_ASSERT(valid_rows >= 0 && valid_rows <= max_rows);
    if (row >= valid_rows)
        return;

    constexpr int kValuesPerLane = 4;
    constexpr int kValuesPerScale = 128;
    constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const auto* input_row = input + static_cast<std::size_t>(row) * hidden;
    auto* output_row = output + static_cast<std::size_t>(row) * hidden;

    for (int scale_index = warp; scale_index < scales_per_row;
         scale_index += kWarpsPerBlock) {
        float scale = lane == 0
                ? __ldg(scales + static_cast<std::size_t>(row) *
                                   scales_per_row + scale_index)
                : 0.0f;
        scale = __shfl_sync(0xffffffffu, scale, 0);
        const int column = scale_index * kValuesPerScale +
                           lane * kValuesPerLane;
        const auto packed = __ldg(reinterpret_cast<const std::uint32_t*>(
                input_row + column));
        float values[kValuesPerLane];
#pragma unroll
        for (int index = 0; index < kValuesPerLane; ++index) {
#if defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
            // Software E4M3 decode: the vendor fp8 headers emit host-pass asm
            // that the MUSA compiler rejects.
            const auto bits = static_cast<std::uint8_t>(
                    (packed >> (index * 8)) & 0xffu);
            values[index] = probeep_fp8_e4m3_to_float(bits) * scale;
#else
            __nv_fp8_e4m3 value;
            value.__x = static_cast<__nv_fp8_storage_t>(
                    (packed >> (index * 8)) & 0xffu);
            const auto rounded = static_cast<__nv_bfloat16>(value);
            values[index] = __bfloat162float(rounded) * scale;
#endif
        }
        auto* output_pairs = reinterpret_cast<__nv_bfloat162*>(
                output_row + column);
        output_pairs[0] = __floats2bfloat162_rn(values[0], values[1]);
        output_pairs[1] = __floats2bfloat162_rn(values[2], values[3]);
    }
}

__device__ __forceinline__ std::uint64_t globaltimer_ns() {
#if defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
    // MUSA has no %globaltimer; clock64() counts core cycles at the device
    // clock rate supplied by PROBEEP_MUSA_CLOCK_HZ.
    return static_cast<std::uint64_t>(static_cast<double>(clock64()) * 1e9 /
                                      static_cast<double>(PROBEEP_MUSA_CLOCK_HZ));
#else
    std::uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
#endif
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
        // MUSA's asm parser rejects 64-bit "l" operands here; a system fence
        // followed by the store gives the same release ordering.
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
                printf("ProbeEP replica barrier timeout: rank = %d, peer = %d, epoch = %llu\n",
                       rank, thread_id,
                       static_cast<unsigned long long>(epoch));
                trap();
            }
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }
    }
    __syncthreads();
    // Make every consumer lane acquire peer writes; the per-peer epoch loads
    // are distributed across lanes and a CTA barrier alone is not a
    // system-scope acquire for the remaining lanes.
    memory_fence();
    __syncthreads();
}

__global__ void replica_bank_barrier_kernel(
        void* const* peer_ipc_base_ptrs,
        std::int64_t transport_nvl_bytes,
        int local_rank,
        int expert_bank,
        int barrier_phase,
        std::uint64_t barrier_epoch,
        ProbeLocalState* probe_state,
        int probe_kind,
        std::uint64_t probe_generation) {
    EP_DEVICE_ASSERT(expert_bank >= 0 && expert_bank < kExpertBanks);
    EP_DEVICE_ASSERT(barrier_phase >= 0 &&
                     barrier_phase < kReplicaBankBarrierPhases);
    const auto barrier_offset = transport_nvl_bytes +
            kReplicaBankBarrierOffset +
            (expert_bank * kReplicaBankBarrierPhases + barrier_phase) *
                    kReplicaBankBarrierStride;
    ipc_epoch_barrier_local<kNvlDomainRanks>(
            peer_ipc_base_ptrs, barrier_offset, local_rank, barrier_epoch);
    if (barrier_phase == 1 && threadIdx.x == 0 && probe_state != nullptr &&
        probe_kind >= 0 && probe_generation > 0) {
        auto* sample = &probe_state->samples[probe_kind]
                [probe_generation % kProbeRingSlots];
        if (sample->generation == probe_generation &&
            sample->network_start_ns > 0) {
            std::uint64_t dispatch_bytes = 0;
            for (int server = 0; server < kNumServers; ++server)
                dispatch_bytes += sample->dispatch_bytes[server];
            sample->network_ns = globaltimer_ns() - sample->network_start_ns;
            sample->network_bytes =
                    dispatch_bytes + sample->current_weight_bytes;
            __threadfence_system();
            atomicOr(&sample->valid_mask, kProbeNetworkValid);
            publish_probe_if_complete(probe_state, probe_kind,
                                      probe_generation);
        }
    }
}

__device__ __forceinline__ void copy_registered_weight_range(
        void* rank_base,
        const WeightShardDescriptor* shards,
        int num_shards,
        int local_slot,
        std::int64_t logical_offset,
        std::int64_t bytes,
        std::uint8_t* staging,
        bool from_home,
        int expert_bank,
        int worker_group = 0,
        int num_worker_groups = 1) {
    std::int64_t shard_begin = 0;
    const std::int64_t logical_end = logical_offset + bytes;
    for (int shard_index = 0; shard_index < num_shards; ++shard_index) {
        const auto shard = shards[shard_index];
        const auto shard_bytes = static_cast<std::int64_t>(
                shard.num_elements * shard.element_bytes);
        const std::int64_t shard_end = shard_begin + shard_bytes;
        // Ternary instead of max()/min(): MUSA lowers integer min/max to a
        // vendor intrinsic whose inline asm the mp_31 backend rejects.
        const std::int64_t begin =
                logical_offset > shard_begin ? logical_offset : shard_begin;
        const std::int64_t end =
                logical_end < shard_end ? logical_end : shard_end;
        if (begin < end) {
            const std::int64_t within_shard = begin - shard_begin;
            const std::int64_t within_staging = begin - logical_offset;
            const std::int64_t range_bytes = end - begin;
            const auto buffer_offset = from_home ?
                    shard.home_buffer_offset_bytes :
                    shard.replica_buffer_offset_bytes;
            const auto slot_stride = from_home ?
                    shard.home_slot_stride_bytes :
                    shard.replica_slot_stride_bytes;
            auto* registered = static_cast<std::uint8_t*>(rank_base) +
                    buffer_offset +
                    (from_home ? 0 :
                        static_cast<std::int64_t>(expert_bank) *
                            shard.replica_bank_stride_bytes) +
                    static_cast<std::int64_t>(local_slot) * slot_stride +
                    within_shard;
            auto* stage = staging + within_staging;
            const auto vector_bytes =
                    range_bytes / sizeof(uint4) * sizeof(uint4);
            const auto worker =
                    static_cast<std::int64_t>(worker_group) * blockDim.x +
                    threadIdx.x;
            const auto workers =
                    static_cast<std::int64_t>(num_worker_groups) * blockDim.x;
            for (std::int64_t index = worker * sizeof(uint4);
                 index < vector_bytes;
                 index += workers * sizeof(uint4)) {
                if (from_home)
                    *reinterpret_cast<uint4*>(stage + index) =
                            *reinterpret_cast<const uint4*>(registered + index);
                else
                    *reinterpret_cast<uint4*>(registered + index) =
                            *reinterpret_cast<const uint4*>(stage + index);
            }
            for (std::int64_t index = vector_bytes + worker;
                 index < range_bytes; index += workers) {
                if (from_home)
                    stage[index] = registered[index];
                else
                    registered[index] = stage[index];
            }
        }
        shard_begin = shard_end;
    }
}

__global__ __launch_bounds__(kThreadsPerBlock)
void cross_server_replica_weight_materialize_kernel(
        const std::int64_t* seed_rows,
        const std::int64_t* seed_rail_bytes,
        const std::int32_t* replica_expert,
        void* const* peer_ipc_base_ptrs,
        const WeightShardDescriptor* shard_descriptors,
        int num_shards,
        std::uint8_t* symmetric_runtime,
        int global_rank,
        int num_replica_slots,
        int expert_bank,
        int weight_slot,
        std::int64_t* telemetry) {
    // Invalid row 0 means the fused planner admitted no cross-server seed.
    // Avoid making every CTA scan all reserved rows on the common fallback.
    if (seed_rows[0] < 0) {
        if (threadIdx.x == 0 && blockIdx.x == 0)
            telemetry[7] = 1;
        return;
    }
    const int server = global_rank / kRanksPerServer;
    const int lane = global_rank % kRanksPerServer;
    auto* rx_staging = symmetric_runtime + kSymmetricWeightRxOffset +
            weight_slot * kProbeMaxHeadroomBytes;

    std::int64_t receive_offset = 0;

    for (int seed = 0; seed < kProbeMaxCrossServerSeeds; ++seed) {
        const auto* row = seed_rows + seed * kProbeSeedFields;
        const int expert = static_cast<int>(row[0]);
        const int destination_server = static_cast<int>(row[2]);
        const auto moved_routes = row[3];
        const auto weight_bytes = row[4];
        const auto bytes =
                seed_rail_bytes[seed * kRanksPerServer + lane];
        if (expert < 0 || moved_routes <= 0 || weight_bytes <= 0 || bytes <= 0)
            continue;
        const auto staging_offset = receive_offset;
        if (staging_offset + bytes > kProbeMaxHeadroomBytes)
            continue;

        std::int64_t logical_offset = 0;
        for (int previous_lane = 0; previous_lane < lane; ++previous_lane)
            logical_offset += seed_rail_bytes[
                    seed * kRanksPerServer + previous_lane];

        if (server == destination_server) {
            for (int local = 0; local < kRanksPerServer; ++local) {
                const int target_rank =
                        destination_server * kRanksPerServer + local;
                for (int replica_slot = 0;
                     replica_slot < num_replica_slots; ++replica_slot) {
                    if (replica_expert[
                                target_rank * num_replica_slots +
                                replica_slot] != expert)
                        continue;
                    copy_registered_weight_range(
                            peer_ipc_base_ptrs[local], shard_descriptors,
                            num_shards, replica_slot, logical_offset, bytes,
                            rx_staging + staging_offset, false, expert_bank,
                            static_cast<int>(blockIdx.x),
                            static_cast<int>(gridDim.x));
                }
            }
        }
        if (server == destination_server)
            receive_offset += bytes;
    }

    if (threadIdx.x == 0 && blockIdx.x == 0)
        telemetry[7] = 1;
}

__device__ __forceinline__ void store_streaming(
    void* destination,
    std::uint32_t x,
    std::uint32_t y,
    std::uint32_t z,
    std::uint32_t w) {
#if defined(__MUSACC__) || defined(PROBEEP_MUSA_BUILD)
    // MUSA's asm parser cannot allocate the 64-bit pointer operand here; the
    // vector store carries the same value with default cache policy.
    auto* slot = reinterpret_cast<volatile uint4*>(destination);
    slot->x = x;
    slot->y = y;
    slot->z = z;
    slot->w = w;
#else
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(destination), "r"(x), "r"(y), "r"(z), "r"(w)
                 : "memory");
#endif
}

__global__ __launch_bounds__(kThreadsPerBlock) void direct_replica_weight_copy_kernel(
    const std::int32_t* __restrict__ domain_replica_expert,
    void* const* __restrict__ peer_ipc_base_ptrs,
    const WeightShardDescriptor* __restrict__ shard_descriptors,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank) {
    extern __shared__ std::uint64_t replica_shard_addresses[];
    __shared__ int num_replicas;

    const int local_expert = static_cast<int>(blockIdx.z);
    const int global_expert = global_rank * num_local_experts + local_expert;
    const WeightShardDescriptor shard = shard_descriptors[blockIdx.y];

    if (threadIdx.x == 0) {
        int replica_count = 0;
        for (int peer_rank = 0; peer_rank < kNvlDomainRanks; ++peer_rank) {
            auto* peer_base = static_cast<std::uint8_t*>(peer_ipc_base_ptrs[peer_rank]);
            for (int replica_slot = 0; replica_slot < num_replica_slots; ++replica_slot) {
                const int map_offset = peer_rank * num_replica_slots + replica_slot;
                if (domain_replica_expert[map_offset] == global_expert) {
                    replica_shard_addresses[replica_count++] = reinterpret_cast<std::uint64_t>(
                        peer_base + shard.replica_buffer_offset_bytes +
                        static_cast<std::uint64_t>(expert_bank) *
                            shard.replica_bank_stride_bytes +
                        static_cast<std::uint64_t>(replica_slot) * shard.replica_slot_stride_bytes);
                }
            }
        }
        num_replicas = replica_count;
    }
    __syncthreads();

    if (num_replicas == 0) {
        return;
    }

    const auto* source = reinterpret_cast<const std::uint8_t*>(
        shard.master_expert_ptrs[local_expert] +
        static_cast<std::uint64_t>(expert_bank) *
                shard.home_bank_stride_bytes);
    const std::uint64_t num_bytes = shard.num_elements * shard.element_bytes;
    const std::uint64_t num_vectors = num_bytes / sizeof(uint4);
    const auto* source_vectors = reinterpret_cast<const uint4*>(source);

    for (std::uint64_t vector_idx =
             static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vector_idx < num_vectors;
         vector_idx += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        const uint4 value = source_vectors[vector_idx];
        for (int replica_idx = 0; replica_idx < num_replicas; ++replica_idx) {
            auto* destination = reinterpret_cast<uint4*>(replica_shard_addresses[replica_idx]);
            store_streaming(destination + vector_idx, value.x, value.y, value.z, value.w);
        }
    }

    if (blockIdx.x == 0) {
        const std::uint64_t tail_begin = num_vectors * sizeof(uint4);
        for (std::uint64_t byte_idx = tail_begin + threadIdx.x;
             byte_idx < num_bytes;
             byte_idx += blockDim.x) {
            const std::uint8_t value = source[byte_idx];
            for (int replica_idx = 0; replica_idx < num_replicas; ++replica_idx) {
                auto* destination = reinterpret_cast<std::uint8_t*>(
                    replica_shard_addresses[replica_idx]);
                destination[byte_idx] = value;
            }
        }
    }
}

__global__ __launch_bounds__(kThreadsPerBlock) void deterministic_fp32_replica_grad_reduce_kernel(
    const std::int32_t* __restrict__ domain_replica_expert,
    void* const* __restrict__ peer_ipc_base_ptrs,
    const Fp32GradShardDescriptor* __restrict__ shard_descriptors,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank) {
    extern __shared__ std::uint64_t replica_shard_addresses[];
    __shared__ int num_replicas;

    const int local_expert = static_cast<int>(blockIdx.z);
    const int global_expert = global_rank * num_local_experts + local_expert;
    const Fp32GradShardDescriptor shard = shard_descriptors[blockIdx.y];

    if (threadIdx.x == 0) {
        int replica_count = 0;
        for (int peer_rank = 0; peer_rank < kNvlDomainRanks; ++peer_rank) {
            auto* peer_base = static_cast<std::uint8_t*>(peer_ipc_base_ptrs[peer_rank]);
            for (int replica_slot = 0; replica_slot < num_replica_slots; ++replica_slot) {
                const int map_offset = peer_rank * num_replica_slots + replica_slot;
                if (domain_replica_expert[map_offset] == global_expert) {
                    replica_shard_addresses[replica_count++] = reinterpret_cast<std::uint64_t>(
                        peer_base + shard.replica_buffer_offset_bytes +
                        static_cast<std::uint64_t>(expert_bank) *
                            shard.replica_bank_stride_bytes +
                        static_cast<std::uint64_t>(replica_slot) * shard.replica_slot_stride_bytes);
                }
            }
        }
        num_replicas = replica_count;
    }
    __syncthreads();

    if (num_replicas == 0) {
        return;
    }

    auto* master = reinterpret_cast<float*>(
            shard.master_expert_ptrs[local_expert] +
            static_cast<std::uint64_t>(expert_bank) *
                    shard.master_bank_stride_bytes);
    auto* master_vectors = reinterpret_cast<float4*>(master);
    const std::uint64_t num_vectors = shard.num_elements / 4;

    for (std::uint64_t vector_idx =
             static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vector_idx < num_vectors;
         vector_idx += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        float4 accumulator = master_vectors[vector_idx];
        for (int replica_idx = 0; replica_idx < num_replicas; ++replica_idx) {
            auto* replica = reinterpret_cast<float4*>(replica_shard_addresses[replica_idx]);
            const float4 value = replica[vector_idx];
            accumulator.x = __fadd_rn(accumulator.x, value.x);
            accumulator.y = __fadd_rn(accumulator.y, value.y);
            accumulator.z = __fadd_rn(accumulator.z, value.z);
            accumulator.w = __fadd_rn(accumulator.w, value.w);
            store_streaming(replica + vector_idx, 0, 0, 0, 0);
        }
        master_vectors[vector_idx] = accumulator;
    }

    if (blockIdx.x == 0) {
        const std::uint64_t tail_begin = num_vectors * 4;
        for (std::uint64_t element_idx = tail_begin + threadIdx.x;
             element_idx < shard.num_elements;
             element_idx += blockDim.x) {
            float accumulator = master[element_idx];
            for (int replica_idx = 0; replica_idx < num_replicas; ++replica_idx) {
                auto* replica = reinterpret_cast<float*>(replica_shard_addresses[replica_idx]);
                accumulator = __fadd_rn(accumulator, replica[element_idx]);
                replica[element_idx] = 0.0f;
            }
            master[element_idx] = accumulator;
        }
    }
}

}  // namespace

void launch_fp8_dequantize_rows_out(
        const void* input,
        const float* scales,
        const std::int32_t* row_end,
        void* output,
        int max_rows,
        int hidden,
        int scales_per_row,
        cudaStream_t stream) {
    fp8_dequantize_rows_out_kernel<<<
            max_rows, kThreadsPerBlock, 0, stream>>>(
            static_cast<const __nv_fp8_storage_t*>(input), scales, row_end,
            static_cast<__nv_bfloat16*>(output), max_rows, hidden,
            scales_per_row);
}

void launch_replica_bank_barrier(
        void* const* peer_ipc_base_ptrs,
        std::int64_t transport_nvl_bytes,
        int global_rank,
        int expert_bank,
        int barrier_phase,
        std::uint64_t barrier_epoch,
        ProbeLocalState* probe_state,
        int probe_kind,
        std::uint64_t probe_generation,
        cudaStream_t stream) {
    replica_bank_barrier_kernel<<<1, 32, 0, stream>>>(
            peer_ipc_base_ptrs, transport_nvl_bytes,
            global_rank % kNvlDomainRanks, expert_bank, barrier_phase,
            barrier_epoch, probe_state, probe_kind, probe_generation);
}

void launch_direct_replica_weight_copy(
    const std::int32_t* domain_replica_expert,
    void* const* peer_ipc_base_ptrs,
    const WeightShardDescriptor* shard_descriptors,
    int num_shards,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank,
    cudaStream_t stream) {
    const dim3 grid(kCtasPerExpertShard, num_shards, num_local_experts);
    const std::size_t shared_bytes =
        static_cast<std::size_t>(kNvlDomainRanks) * num_replica_slots * sizeof(std::uint64_t);
    direct_replica_weight_copy_kernel<<<grid, kThreadsPerBlock, shared_bytes, stream>>>(
        domain_replica_expert,
        peer_ipc_base_ptrs,
        shard_descriptors,
        global_rank,
        num_local_experts,
        num_replica_slots,
        expert_bank);
}

void launch_cross_server_replica_weight_materialize(
    const std::int64_t* seed_rows,
    const std::int64_t* seed_rail_bytes,
    const std::int32_t* replica_expert,
    void* const* peer_ipc_base_ptrs,
    const WeightShardDescriptor* shard_descriptors,
    int num_shards,
    void* symmetric_runtime_base,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank,
    int weight_slot,
    std::int64_t* telemetry,
    cudaStream_t stream) {
    (void)num_local_experts;
    cross_server_replica_weight_materialize_kernel<<<
            kCrossServerMaterializeCtas, kThreadsPerBlock, 0, stream>>>(
            seed_rows, seed_rail_bytes, replica_expert,
            peer_ipc_base_ptrs, shard_descriptors, num_shards,
            static_cast<std::uint8_t*>(symmetric_runtime_base), global_rank,
            num_replica_slots, expert_bank, weight_slot, telemetry);
}

void launch_deterministic_fp32_replica_grad_reduce(
    const std::int32_t* domain_replica_expert,
    void* const* peer_ipc_base_ptrs,
    const Fp32GradShardDescriptor* shard_descriptors,
    int num_shards,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank,
    cudaStream_t stream) {
    const dim3 grid(kCtasPerExpertShard, num_shards, num_local_experts);
    const std::size_t shared_bytes =
        static_cast<std::size_t>(kNvlDomainRanks) * num_replica_slots * sizeof(std::uint64_t);
    deterministic_fp32_replica_grad_reduce_kernel<<<grid, kThreadsPerBlock, shared_bytes, stream>>>(
        domain_replica_expert,
        peer_ipc_base_ptrs,
        shard_descriptors,
        global_rank,
        num_local_experts,
        num_replica_slots,
        expert_bank);
}

}  // namespace deep_ep::moonep
