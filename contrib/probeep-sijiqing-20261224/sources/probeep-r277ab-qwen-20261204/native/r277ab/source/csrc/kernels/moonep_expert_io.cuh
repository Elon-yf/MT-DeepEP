// Copyright (c) 2026 PKU-DASYS and Dots-Infra
//
// This file contains an adaptation of the direct weight synchronization and
// deterministic FP32 gradient reduction contracts from UltraEP.  See NOTICE.
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deep_ep::moonep {

#ifndef DEEPEP_BALANCED_RANKS_PER_SERVER
#define DEEPEP_BALANCED_RANKS_PER_SERVER 8
#endif
inline constexpr int kNvlDomainRanks = DEEPEP_BALANCED_RANKS_PER_SERVER;
struct ProbeLocalState;

// Device-resident description of one weight shard (for example gate, up,
// down, or a quantization-scale shard).  master_expert_ptrs contains one
// device address per home expert on this rank.  The replica fields describe
// this shard's location inside every rank's symmetric DeepEP CUDA-IPC buffer.
struct WeightShardDescriptor {
    const std::uint64_t* master_expert_ptrs;
    std::uint64_t home_bank_stride_bytes;
    std::uint64_t home_buffer_offset_bytes;
    std::uint64_t home_slot_stride_bytes;
    std::uint64_t replica_buffer_offset_bytes;
    std::uint64_t replica_bank_stride_bytes;
    std::uint64_t replica_slot_stride_bytes;
    std::uint64_t num_elements;
    std::uint32_t element_bytes;
};

// Device-resident description of one FP32 gradient shard.  Master gradients
// may be ordinary framework allocations; replica gradients live in the
// symmetric DeepEP CUDA-IPC buffer described by offset and slot stride.
struct Fp32GradShardDescriptor {
    const std::uint64_t* master_expert_ptrs;
    std::uint64_t master_bank_stride_bytes;
    std::uint64_t replica_buffer_offset_bytes;
    std::uint64_t replica_bank_stride_bytes;
    std::uint64_t replica_slot_stride_bytes;
    std::uint64_t num_elements;
};

// Dequantize the contiguous grouped-execution prefix selected by the device
// planner. row_end points at the final grouped-MM offset on device, avoiding a
// GPU-to-CPU scalar read while leaving fixed-capacity rows untouched.
void launch_fp8_dequantize_rows_out(
    const void* input,
    const float* scales,
    const std::int32_t* row_end,
    void* output,
    int max_rows,
    int hidden,
    int scales_per_row,
    cudaStream_t stream);

// Synchronize replica-bank readers/writers without sharing DeepEP's token
// transport barrier signals. peer_ipc_base_ptrs contains one base per NVL rank;
// the barrier row lives at kReplicaBankBarrierOffset in each IPC control tail.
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
    cudaStream_t stream);

// Push every local home expert's weight shards directly to its server-local
// replicas.  All pointer arguments and descriptors are device-resident:
//
//   domain_replica_expert  [8, num_replica_slots], row-major global expert ids
//   peer_ipc_base_ptrs     [8], DeepEP cudaIpcOpenMemHandle pointer table
//   shard_descriptors      [num_shards]
//
// Global expert ownership is the standard contiguous DeepEP layout:
// global_expert = global_rank * num_local_experts + local_expert.
// Master pointers, IPC offsets, and slot strides are 16-byte aligned; arbitrary
// byte tails are supported through num_elements * element_bytes.
//
// Completion of this rank's launch covers its outgoing writes only. Every rank
// in the NVL8 domain must enqueue launch_replica_bank_barrier after the copy
// before any rank consumes an incoming replica weight.
void launch_direct_replica_weight_copy(
    const std::int32_t* domain_replica_expert,
    void* const* peer_ipc_base_ptrs,
    const WeightShardDescriptor* shard_descriptors,
    int num_shards,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank,
    cudaStream_t stream);

// Materialize already-arrived typed bytes from the DeepEP RX queue into the
// selected server-local replica slots.  This is a local NVLink/HBM sink, not a
// second network transport.  The caller brackets it with NVL-domain barriers
// so a previous microbatch cannot observe a partially replaced expert.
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
    cudaStream_t stream);

// Pull every replica gradient belonging to this rank's home experts, add it to
// the local FP32 master gradient in deterministic peer-rank/slot order, and
// clear the consumed remote replica storage in place.
//
// Before launch, all eight ranks must finish replica Wgrad production and pass
// an intranode barrier on this stream.  A second intranode barrier is required
// after launch before any rank reuses replica-gradient slots.  The local master
// gradients are ready for same-rank consumers when this launch completes.
void launch_deterministic_fp32_replica_grad_reduce(
    const std::int32_t* domain_replica_expert,
    void* const* peer_ipc_base_ptrs,
    const Fp32GradShardDescriptor* shard_descriptors,
    int num_shards,
    int global_rank,
    int num_local_experts,
    int num_replica_slots,
    int expert_bank,
    cudaStream_t stream);

}  // namespace deep_ep::moonep
