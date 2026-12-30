#include <ATen/cuda/CUDADataType.h>
#if !defined(PROBEEP_MUSA_BUILD)
#include <ATen/native/cuda/GroupMM.h>
#endif
#include <cuda_runtime.h>

#include "deep_ep.hpp"
#include "moonep_binding.hpp"
#include "moonep_expert_pool.hpp"

#include <cstring>

#include <pybind11/stl.h>
#include <torch/extension.h>

#include "kernels/api.cuh"
#include "kernels/exception.cuh"
#include "kernels/moonep_exchange.cuh"
#include "kernels/moonep_expert_io.cuh"
#include "kernels/moonep_transport.cuh"

namespace deep_ep::moonep {
namespace {

torch::Tensor copy_bytes_to_device(const void* source, std::size_t bytes,
                                   int device_id) {
    auto host = torch::empty(
            {static_cast<int64_t>(bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::memcpy(host.data_ptr(), source, bytes);
    return host.to(torch::Device(PROBEEP_DEVICE_TYPE, device_id));
}

void bf16_grouped_mm_out(torch::Tensor mat_a, torch::Tensor mat_b,
                         torch::Tensor offsets, torch::Tensor output) {
#if defined(PROBEEP_MUSA_BUILD)
    // MUSA: no CUTLASS GroupMM in ATen; use the vendor DeepGEMM grouped GEMM.
    py::module_ deep_gemm = py::module_::import("deep_gemm");
    deep_gemm.attr("m_grouped_bf16_gemm_nt_contiguous")(mat_a, mat_b, output,
                                                       offsets);
#else
    at::cuda::detail::bf16bf16_grouped_mm(
            std::move(mat_a), std::move(mat_b), std::move(offsets),
            std::nullopt, output);
#endif
}

void fp8_dequantize_rows_out(torch::Tensor input, torch::Tensor scales,
                             torch::Tensor row_end, torch::Tensor output) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(input) && PROBEEP_DEVICE_IS_ACCELERATOR(scales) && PROBEEP_DEVICE_IS_ACCELERATOR(row_end) &&
                PROBEEP_DEVICE_IS_ACCELERATOR(output), "FP8 dequant tensors must be CUDA tensors");
    TORCH_CHECK(input.is_contiguous() && scales.is_contiguous() &&
                row_end.is_contiguous() && output.is_contiguous(),
                "FP8 dequant tensors must be contiguous");
    TORCH_CHECK(input.scalar_type() == torch::kFloat8_e4m3fn &&
                scales.scalar_type() == torch::kFloat32 &&
                row_end.scalar_type() == torch::kInt32 &&
                output.scalar_type() == torch::kBFloat16,
                "FP8 dequant dtype mismatch");
    TORCH_CHECK(input.dim() == 2 && scales.dim() == 2 && output.dim() == 2 &&
                row_end.numel() == 1, "FP8 dequant shape mismatch");
    TORCH_CHECK(input.device() == scales.device() &&
                input.device() == row_end.device() &&
                input.device() == output.device(),
                "FP8 dequant tensors must be on one device");
    TORCH_CHECK(input.sizes() == output.sizes() &&
                scales.size(0) == input.size(0) &&
                input.size(1) > 0 && input.size(1) % 128 == 0 &&
                scales.size(1) == input.size(1) / 128,
                "FP8 dequant dimensions are inconsistent");
    launch_fp8_dequantize_rows_out(
            input.data_ptr(), scales.data_ptr<float>(),
            row_end.data_ptr<std::int32_t>(), output.data_ptr(),
            static_cast<int>(input.size(0)), static_cast<int>(input.size(1)),
            static_cast<int>(scales.size(1)),
            at::cuda::getCurrentCUDAStream());
}

torch::Tensor compact_bf16_rows(torch::Tensor input, torch::Tensor row_indices) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(input) &&
                PROBEEP_DEVICE_IS_ACCELERATOR(row_indices),
                "compact rows must be accelerator tensors");
    TORCH_CHECK(input.is_contiguous() && row_indices.is_contiguous(),
                "compact rows require contiguous tensors");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                row_indices.scalar_type() == torch::kInt32,
                "compact rows dtype mismatch");
    TORCH_CHECK(input.dim() == 2 && row_indices.dim() == 1 &&
                input.size(1) % 8 == 0,
                "compact rows shape mismatch");
    TORCH_CHECK(input.device() == row_indices.device(),
                "compact rows must use one device");
    auto output = torch::empty(
            {row_indices.size(0), input.size(1)}, input.options());
    internode::compact_bf16_rows(
            input.data_ptr(), output.data_ptr(), row_indices.data_ptr<int>(),
            static_cast<int>(row_indices.size(0)),
            static_cast<int>(input.size(1)), at::cuda::getCurrentCUDAStream());
    return output;
}

void scatter_bf16_rows(torch::Tensor output, torch::Tensor input,
                       torch::Tensor row_indices) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(output) &&
                PROBEEP_DEVICE_IS_ACCELERATOR(input) &&
                PROBEEP_DEVICE_IS_ACCELERATOR(row_indices),
                "scatter rows must be accelerator tensors");
    TORCH_CHECK(output.is_contiguous() && input.is_contiguous() &&
                row_indices.is_contiguous(),
                "scatter rows require contiguous tensors");
    TORCH_CHECK(output.scalar_type() == torch::kBFloat16 &&
                input.scalar_type() == torch::kBFloat16 &&
                row_indices.scalar_type() == torch::kInt32,
                "scatter rows dtype mismatch");
    TORCH_CHECK(output.dim() == 2 && input.dim() == 2 &&
                row_indices.dim() == 1 && output.size(1) == input.size(1) &&
                output.size(1) % 8 == 0 &&
                input.size(0) == row_indices.size(0),
                "scatter rows shape mismatch");
    TORCH_CHECK(output.device() == input.device() &&
                output.device() == row_indices.device(),
                "scatter rows must use one device");
    internode::scatter_bf16_rows(
            output.data_ptr(), input.data_ptr(), row_indices.data_ptr<int>(),
            static_cast<int>(row_indices.size(0)),
            static_cast<int>(output.size(1)), at::cuda::getCurrentCUDAStream());
}

torch::Tensor build_m_idx_from_layout(torch::Tensor slot_count,
                                      torch::Tensor slot_begin,
                                      int64_t num_rows) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(slot_count) &&
                PROBEEP_DEVICE_IS_ACCELERATOR(slot_begin),
                "layout tensors must be accelerator tensors");
    TORCH_CHECK(slot_count.is_contiguous() && slot_begin.is_contiguous(),
                "layout tensors require contiguous tensors");
    TORCH_CHECK(slot_count.scalar_type() == torch::kInt32 &&
                slot_begin.scalar_type() == torch::kInt32,
                "layout tensors must be int32");
    TORCH_CHECK(slot_count.dim() == 1 && slot_begin.dim() == 1 &&
                slot_count.numel() == slot_begin.numel() &&
                num_rows >= 0,
                "layout shape mismatch");
    TORCH_CHECK(slot_count.device() == slot_begin.device(),
                "layout tensors must use one device");
    auto output = torch::empty(
            {num_rows}, slot_count.options());
    internode::build_m_idx_from_layout(
            slot_count.data_ptr<int>(), slot_begin.data_ptr<int>(),
            output.data_ptr<int>(), static_cast<int>(num_rows),
            static_cast<int>(slot_count.numel()),
            at::cuda::getCurrentCUDAStream());
    return output;
}

py::tuple build_m_idx_and_valid_rows(torch::Tensor slot_count,
                                     torch::Tensor slot_begin,
                                     int64_t num_rows) {
    TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(slot_count) &&
                PROBEEP_DEVICE_IS_ACCELERATOR(slot_begin),
                "layout tensors must be accelerator tensors");
    TORCH_CHECK(slot_count.is_contiguous() && slot_begin.is_contiguous(),
                "layout tensors require contiguous tensors");
    TORCH_CHECK(slot_count.scalar_type() == torch::kInt32 &&
                slot_begin.scalar_type() == torch::kInt32,
                "layout tensors must be int32");
    TORCH_CHECK(slot_count.dim() == 1 && slot_begin.dim() == 1 &&
                slot_count.numel() == slot_begin.numel() &&
                num_rows >= 0,
                "layout shape mismatch");
    TORCH_CHECK(slot_count.device() == slot_begin.device(),
                "layout tensors must use one device");
    auto m_idx = torch::empty({num_rows}, slot_count.options());
    auto valid_rows = torch::empty({num_rows}, slot_count.options());
    auto valid_count = torch::empty({1}, slot_count.options());
    internode::build_m_idx_and_valid_rows(
            slot_count.data_ptr<int>(), slot_begin.data_ptr<int>(),
            m_idx.data_ptr<int>(), valid_rows.data_ptr<int>(),
            valid_count.data_ptr<int>(), static_cast<int>(num_rows),
            static_cast<int>(slot_count.numel()),
            at::cuda::getCurrentCUDAStream());
    return py::make_tuple(m_idx, valid_rows, valid_count);
}

std::shared_ptr<BalancedSlotStorage> allocate_slot(int device_id,
                                                   int source_meta_bytes) {
    auto slot = std::make_shared<BalancedSlotStorage>();
    const auto device = torch::Device(PROBEEP_DEVICE_TYPE, device_id);
    const auto ints = torch::TensorOptions().dtype(torch::kInt32).device(device);
    const auto bools = torch::TensorOptions().dtype(torch::kBool).device(device);
    const auto bytes = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    const auto floats = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const auto longs = torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    const auto fp8 = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device);

    slot->local_histogram = torch::empty({kNumExperts}, ints);
    slot->local_ordinal = torch::empty({kMaxAssignmentsPerRank}, ints);
    slot->gathered_counts = torch::empty({kWorldSize, kNumExperts}, ints);
    slot->tokens_per_expert_prefix = torch::empty({kWorldSize, kNumExperts}, ints);
    slot->alloc_prefix = torch::empty({kNumExperts, kWorldSize}, ints);
    slot->initial_alloc = torch::empty({kNumExperts, kWorldSize}, ints);
    slot->expert_slot = torch::empty({kWorldSize, kNumExperts}, ints);
    slot->route_dst = torch::empty({kMaxTokensPerRank, kTopK}, ints);
    slot->exec_rank = torch::empty({kMaxTokensPerRank, kTopK}, ints);
    slot->exec_slot = torch::empty({kMaxTokensPerRank, kTopK}, ints);
    slot->is_token_in_rank = torch::empty({kMaxTokensPerRank, kWorldSize}, bools);
    slot->slot_count = torch::empty({kWorldSize, kExecutionSlots}, ints);
    slot->slot_begin = torch::empty({kWorldSize, kExecutionSlots}, ints);
    slot->grouped_mm_offsets = torch::empty({kWorldSize, kExecutionSlots}, ints);
    slot->replica_expert = torch::empty({kWorldSize, kReplicaSlots}, ints);
    slot->slot_expert = torch::empty({kWorldSize, kExecutionSlots}, ints);
    slot->num_tokens_per_rank = torch::empty({kWorldSize}, ints);
    slot->num_tokens_per_rdma_rank = torch::empty({kNumServers}, ints);
    slot->num_tokens_per_exec_slot =
            torch::empty({kWorldSize * kExecutionSlots}, ints);
    slot->probe_observations = torch::empty(
            {kWorldSize, kNumProbeKinds, kProbeObservationFields}, longs);
    slot->probe_dispatch_bytes = torch::empty(
            {kWorldSize, kNumProbeKinds, kNumServers}, longs);
    slot->probe_network_bytes = torch::empty(
            {kWorldSize, kNumProbeKinds}, longs);
    slot->probe_tx_headroom = torch::empty({kWorldSize}, longs);
    slot->probe_rx_headroom = torch::empty({kWorldSize}, longs);
    slot->probe_seed_rows = torch::empty(
            {kProbeMaxCrossServerSeeds, kProbeSeedFields}, longs);
    slot->probe_seed_rail_bytes = torch::empty(
            {kProbeMaxCrossServerSeeds, kRanksPerServer}, longs);
    slot->probe_seed_assigned_tx = torch::empty({kWorldSize}, longs);
    slot->probe_seed_assigned_rx = torch::empty({kWorldSize}, longs);
    slot->probe_seed_summary = torch::empty(
            {kProbeSeedSummaryFields}, longs);
    slot->probe_seed_control = torch::empty(
            {kProbeSeedControlFields}, longs);
    slot->probe_weight_telemetry = torch::empty(
            {kProbeWeightTelemetryFields}, longs);

    slot->exec_x = torch::empty({kMaxExecutionRows, kHidden}, fp8);
    slot->exec_x_scales = torch::empty({kMaxExecutionRows, kFp8Scales}, floats);
    slot->exec_weights = torch::empty({kMaxExecutionRows}, floats);
    slot->exec_y = torch::empty({kMaxExecutionRows, kHidden}, bf16);
    slot->combined_x = torch::empty({kMaxTokensPerRank, kHidden}, bf16);
    slot->combined_topk_weights =
            torch::empty({kMaxTokensPerRank, kTopK}, floats);

    slot->recv_route_rows = torch::empty({kMaxTransportRows, kTopK}, ints);
    slot->recv_src_meta =
            torch::empty({kMaxTransportRows, source_meta_bytes}, bytes);
    slot->rdma_channel_prefix_matrix =
            torch::empty({kNumServers, kNumChannels}, ints);
    slot->recv_rdma_channel_prefix_matrix =
            torch::empty({kNumServers, kNumChannels}, ints);
    slot->recv_rdma_rank_prefix_sum = torch::empty({kNumServers}, ints);
    slot->gbl_channel_prefix_matrix =
            torch::empty({kWorldSize, kNumChannels}, ints);
    slot->recv_gbl_channel_prefix_matrix =
            torch::empty({kWorldSize, kNumChannels}, ints);
    slot->recv_gbl_rank_prefix_sum = torch::empty({kWorldSize}, ints);
    slot->send_rdma_head =
            torch::empty({kMaxTokensPerRank, kNumServers}, ints);
    slot->send_nvl_head =
            torch::empty({kMaxTransportRows, kRanksPerServer}, ints);
    slot->recv_count = torch::empty({1}, ints);
    slot->recv_rdma_count = torch::empty({1}, ints);
    return slot;
}

} // namespace

BalancedRuntime::~BalancedRuntime() {
    for (auto& state : ring_) {
        if (state.reusable_event != nullptr)
            cudaEventDestroy(state.reusable_event);
    }
}

void BalancedRuntime::configure(int rank, int device_id, int source_meta_bytes,
                                int64_t transport_nvl_bytes,
                                void* local_nvl_base, void** peer_nvl_bases,
                                int** barrier_signal_ptrs,
                                void* symmetric_plan_base,
                                const at::cuda::CUDAStream& comm_stream,
                                int max_cross_server_seeds,
                                int rho_numerator,
                                int rho_denominator) {
    EP_HOST_ASSERT(!configured_);
    EP_HOST_ASSERT(rank >= 0 && rank < kWorldSize);
    EP_HOST_ASSERT(source_meta_bytes > 0);
    EP_HOST_ASSERT(max_cross_server_seeds >= 0 &&
                   max_cross_server_seeds <= kProbeMaxCrossServerSeeds);
    EP_HOST_ASSERT(rho_numerator > 0 && rho_denominator > 0 &&
                   rho_numerator <= rho_denominator);

    rank_ = rank;
    device_id_ = device_id;
    source_meta_bytes_ = source_meta_bytes;
    transport_nvl_bytes_ = transport_nvl_bytes;
    local_nvl_base_ = local_nvl_base;
    peer_nvl_bases_ = peer_nvl_bases;
    barrier_signal_ptrs_ = barrier_signal_ptrs;
    symmetric_plan_base_ = symmetric_plan_base;
    comm_stream_ = comm_stream.stream();
    max_cross_server_seeds_ = max_cross_server_seeds;
    rho_numerator_ = rho_numerator;
    rho_denominator_ = rho_denominator;

    const auto previous_stream = at::cuda::getCurrentCUDAStream(device_id_);
    at::cuda::setCurrentCUDAStream(comm_stream);
    transport_y_ = torch::empty(
            {kMaxTransportRows, kHidden},
            torch::TensorOptions().dtype(torch::kBFloat16).device(
                    torch::Device(PROBEEP_DEVICE_TYPE, device_id_)));
#if defined(PROBEEP_MUSA_BUILD)
    if (kMusaDirectCombine) {
        const auto acc_options = torch::TensorOptions().dtype(torch::kBFloat16)
                .device(torch::Device(PROBEEP_DEVICE_TYPE, device_id_));
        auto* acc_base = static_cast<std::uint8_t*>(local_nvl_base_) +
                transport_nvl_bytes_ + kMusaCombineAccOffset;
        combined_acc_ = torch::from_blob(
                acc_base, {kMaxTokensPerRank, kHidden}, acc_options);
        local_combined_acc_ = torch::empty(
                {kMaxTokensPerRank, kHidden}, acc_options);
    } else {
        const auto acc_options = torch::TensorOptions().dtype(torch::kFloat32)
                .device(torch::Device(PROBEEP_DEVICE_TYPE, device_id_));
        combined_acc_ = torch::empty(
                {kMaxTokensPerRank, kHidden}, acc_options);
        local_combined_acc_ = torch::empty(
                {kMaxTokensPerRank, kHidden}, acc_options);
    }
#endif
    probe_state_ = torch::zeros(
            {static_cast<int64_t>(sizeof(ProbeLocalState) / sizeof(int64_t))},
            torch::TensorOptions().dtype(torch::kInt64).device(
                    torch::Device(PROBEEP_DEVICE_TYPE, device_id_)));
    CUDA_CHECK(cudaMemsetAsync(
            symmetric_plan_base_, 0, kSymmetricRuntimeBytes, comm_stream_));
    for (auto& state : ring_) {
        state.storage = allocate_slot(device_id_, source_meta_bytes_);
        CUDA_CHECK(cudaEventCreateWithFlags(
                &state.reusable_event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(state.reusable_event, comm_stream_));
    }
    at::cuda::setCurrentCUDAStream(previous_stream);
    configured_ = true;
}

std::uint64_t BalancedRuntime::begin_compute_probe(int kind,
                                                   cudaStream_t stream) {
    EP_HOST_ASSERT(configured_);
    EP_HOST_ASSERT(kind >= 0 && kind < kNumProbeKinds);
    const auto generation = ++probe_generations_[kind];
    begin_probe_compute(local_probe_state(), kind, generation, stream);
    return generation;
}

void BalancedRuntime::end_compute_probe(int kind, std::uint64_t generation,
                                        cudaStream_t stream) {
    EP_HOST_ASSERT(configured_);
    EP_HOST_ASSERT(kind >= 0 && kind < kNumProbeKinds);
    EP_HOST_ASSERT(generation > 0 && generation <= probe_generations_[kind]);
    end_probe_compute(local_probe_state(), kind, generation, stream);
}

void BalancedRuntime::reset_probes(cudaStream_t stream) {
    EP_HOST_ASSERT(configured_);
    probe_generations_.fill(0);
    for (auto& state : ring_) {
        EP_HOST_ASSERT(!state.network_probe_pending);
        state.network_probe_kind = -1;
        state.network_probe_generation = 0;
    }
    CUDA_CHECK(cudaMemsetAsync(
            probe_state_.data_ptr(), 0, probe_state_.nbytes(), stream));
    // Each NVSHMEM process owns only its server row.  Invalidate that row's
    // observations so restarted generations cannot be rejected as stale by
    // balanced_publish_paired_state().  Counts and the peer-owned row must
    // survive: the next fused exchange replaces both without a reset-wide
    // collective.
    for (int slot = 0; slot < kPlanRingSlots; ++slot) {
        auto* own_observations = symmetric_plan(slot)
                ->sources[rank_ / kRanksPerServer].observations;
        CUDA_CHECK(cudaMemsetAsync(
                own_observations, 0,
                sizeof(ProbeObservation) * kNumProbeKinds, stream));
    }
}

std::uint64_t BalancedRuntime::active_probe_generation(int kind) const {
    EP_HOST_ASSERT(configured_);
    EP_HOST_ASSERT(kind >= 0 && kind < kNumProbeKinds);
    return probe_generations_[kind];
}

void BalancedRuntime::track_network_probe(const BalancedHandle& handle,
                                          int kind,
                                          std::uint64_t generation) {
    validate(handle);
    EP_HOST_ASSERT(kind >= 0 && kind < kNumProbeKinds);
    EP_HOST_ASSERT(generation > 0 && generation <= probe_generations_[kind]);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(!state.network_probe_pending);
    state.network_probe_pending = true;
    state.network_probe_kind = kind;
    state.network_probe_generation = generation;
}

void BalancedRuntime::mark_network_probe_enqueued(
        const BalancedHandle& handle, int kind,
        std::uint64_t generation) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(state.network_probe_pending);
    EP_HOST_ASSERT(state.network_probe_kind == kind);
    EP_HOST_ASSERT(state.network_probe_generation == generation);
    state.network_probe_pending = false;
}

BalancedHandle BalancedRuntime::acquire(int num_tokens) {
    EP_HOST_ASSERT(configured_);
    EP_HOST_ASSERT(num_tokens > 0 && num_tokens <= kMaxTokensPerRank);

    const int slot = next_slot_;
    auto& state = ring_[slot];
    EP_HOST_ASSERT(state.release_enqueued);
    EP_HOST_ASSERT(!state.weight_stage_pending);
    EP_HOST_ASSERT(!state.weight_transport_enqueued);
    EP_HOST_ASSERT(!state.network_probe_pending);
    CUDA_CHECK(cudaStreamWaitEvent(comm_stream_, state.reusable_event, 0));
    state.release_enqueued = false;
    ++state.generation;
    next_slot_ = (next_slot_ + 1) % kPlanRingSlots;

    CUDA_CHECK(cudaMemsetAsync(
            state.storage->recv_count.data_ptr(), 0, sizeof(int), comm_stream_));
    CUDA_CHECK(cudaMemsetAsync(
            state.storage->recv_rdma_count.data_ptr(), 0, sizeof(int),
            comm_stream_));
    CUDA_CHECK(cudaMemsetAsync(
            state.storage->probe_weight_telemetry.data_ptr(), 0,
            state.storage->probe_weight_telemetry.nbytes(), comm_stream_));
    return BalancedHandle(slot, state.generation, num_tokens, state.storage,
                          this);
}

void BalancedHandle::finish(cudaStream_t completion_stream,
                            bool backward_follows) const {
    if (backward_follows)
        runtime_->defer_release(*this, completion_stream);
    else
        runtime_->release(*this, completion_stream);
}

void BalancedRuntime::release(const BalancedHandle& handle,
                              cudaStream_t completion_stream) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(!state.release_enqueued);
    EP_HOST_ASSERT(!state.backward_pending);
    EP_HOST_ASSERT(!state.weight_stage_pending);
    EP_HOST_ASSERT(!state.weight_transport_enqueued);
    EP_HOST_ASSERT(!state.network_probe_pending);
    CUDA_CHECK(cudaEventRecord(state.reusable_event, completion_stream));
    state.release_enqueued = true;
}

void BalancedRuntime::defer_release(const BalancedHandle& handle,
                                    cudaStream_t completion_stream) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(!state.release_enqueued && !state.backward_pending);
    // This event expresses completion of the forward consumer.  Gradient
    // reduction waits for it before touching replica slots, but it does not
    // make the ring slot reusable yet.
    CUDA_CHECK(cudaEventRecord(state.reusable_event, completion_stream));
    state.backward_pending = true;
}

BalancedSlotStorage& BalancedRuntime::storage(const BalancedHandle& handle) {
    validate(handle);
    return *ring_[handle.slot_].storage;
}

const BalancedSlotStorage& BalancedRuntime::storage(
        const BalancedHandle& handle) const {
    validate(handle);
    return *ring_[handle.slot_].storage;
}

void BalancedRuntime::validate(const BalancedHandle& handle) const {
    EP_HOST_ASSERT(configured_);
    EP_HOST_ASSERT(handle.slot_ >= 0 && handle.slot_ < kPlanRingSlots);
    EP_HOST_ASSERT(handle.runtime_ == this);
    const auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(handle.generation_ == state.generation);
    EP_HOST_ASSERT(handle.storage_.get() == state.storage.get());
}

void BalancedRuntime::register_expert_pools(
        const std::vector<torch::Tensor>& home_weight_shards,
        const std::vector<torch::Tensor>& replica_weight_shards,
        const std::vector<torch::Tensor>& home_grad_shards,
        const std::vector<torch::Tensor>& replica_grad_shards) {
    EP_HOST_ASSERT(configured_);
    EP_HOST_ASSERT(home_weight_shards.size() == replica_weight_shards.size());
    EP_HOST_ASSERT(home_grad_shards.size() == replica_grad_shards.size());
    EP_HOST_ASSERT(!home_weight_shards.empty());
#if !defined(PROBEEP_MUSA_INFERENCE_ONLY)
    EP_HOST_ASSERT(!home_grad_shards.empty());
    EP_HOST_ASSERT(home_weight_shards.size() == home_grad_shards.size());
#else
    EP_HOST_ASSERT(home_grad_shards.empty());
#endif

    home_weight_shards_ = home_weight_shards;
    replica_weight_shards_ = replica_weight_shards;
    home_grad_shards_ = home_grad_shards;
    replica_grad_shards_ = replica_grad_shards;
    home_weight_pointer_tables_.clear();
    home_grad_pointer_tables_.clear();
    home_weight_pointer_tables_.reserve(home_weight_shards.size());
    home_grad_pointer_tables_.reserve(home_grad_shards.size());

    std::vector<WeightShardDescriptor> weight_descriptors(
            home_weight_shards_.size());
    for (std::size_t shard = 0; shard < weight_descriptors.size(); ++shard) {
        const auto& home = home_weight_shards_[shard];
        const auto& replica = replica_weight_shards_[shard];
        EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(home) && PROBEEP_DEVICE_IS_ACCELERATOR(replica));
        EP_HOST_ASSERT(home.device().index() == device_id_ &&
                       replica.device().index() == device_id_);
        EP_HOST_ASSERT(home.dim() >= 2 && home.size(0) == kExpertBanks &&
                       home.size(1) == kLocalExperts);
        EP_HOST_ASSERT(replica.dim() >= 2 && replica.size(0) == kExpertBanks &&
                       replica.size(1) == kReplicaSlots);
        EP_HOST_ASSERT(home.scalar_type() == replica.scalar_type());
        EP_HOST_ASSERT(home.numel() / (kExpertBanks * kLocalExperts) ==
                       replica.numel() / (kExpertBanks * kReplicaSlots));
        auto* home_begin = static_cast<std::uint8_t*>(home.data_ptr());
        auto* replica_begin = static_cast<std::uint8_t*>(replica.data_ptr());
        auto* nvl_begin = static_cast<std::uint8_t*>(local_nvl_base_);
        const auto home_address = reinterpret_cast<std::uintptr_t>(home_begin);
        const auto replica_address = reinterpret_cast<std::uintptr_t>(replica_begin);
        const auto nvl_address = reinterpret_cast<std::uintptr_t>(nvl_begin);
        const auto home_end = home_address +
                (kExpertBanks - 1) * home.stride(0) * home.element_size() +
                kLocalExperts * home.stride(1) * home.element_size();
        const auto replica_end = replica_address +
                (kExpertBanks - 1) * replica.stride(0) * replica.element_size() +
                kReplicaSlots * replica.stride(1) * replica.element_size();
        EP_HOST_ASSERT(home_address >= nvl_address && home_end <=
                nvl_address + transport_nvl_bytes_ +
                        kIpcPlanReserveBytes + kExpertPoolBytes);
        EP_HOST_ASSERT(replica_address >= nvl_address &&
                       replica_end <=
                               nvl_address + transport_nvl_bytes_ +
                                       kIpcPlanReserveBytes + kExpertPoolBytes);

        std::vector<std::uint64_t> master_pointers(kLocalExperts);
        const auto home_stride_bytes = home.stride(1) * home.element_size();
        auto* home_base = static_cast<std::uint8_t*>(home.data_ptr());
        for (int expert = 0; expert < kLocalExperts; ++expert)
            master_pointers[expert] = reinterpret_cast<std::uint64_t>(
                    home_base + expert * home_stride_bytes);
        auto master_pointer_table = copy_bytes_to_device(
                master_pointers.data(),
                master_pointers.size() * sizeof(std::uint64_t), device_id_);
        // The device descriptor retains a raw address into this table.  Keep
        // it alive next to the registered home tensors.
        home_weight_pointer_tables_.push_back(master_pointer_table);

        auto& descriptor = weight_descriptors[shard];
        descriptor.master_expert_ptrs =
                reinterpret_cast<const std::uint64_t*>(
                        master_pointer_table.data_ptr());
        descriptor.home_bank_stride_bytes =
                static_cast<std::uint64_t>(
                        home.stride(0) * home.element_size());
        descriptor.home_buffer_offset_bytes =
                static_cast<std::uint64_t>(home_address - nvl_address);
        descriptor.home_slot_stride_bytes =
                static_cast<std::uint64_t>(home_stride_bytes);
        descriptor.replica_buffer_offset_bytes =
                static_cast<std::uint64_t>(replica_address - nvl_address);
        descriptor.replica_bank_stride_bytes =
                static_cast<std::uint64_t>(
                        replica.stride(0) * replica.element_size());
        descriptor.replica_slot_stride_bytes =
                static_cast<std::uint64_t>(
                        replica.stride(1) * replica.element_size());
        EP_HOST_ASSERT(descriptor.replica_slot_stride_bytes % 16 == 0);
        EP_HOST_ASSERT(descriptor.home_bank_stride_bytes % 16 == 0);
        EP_HOST_ASSERT((home.stride(1) * home.element_size()) % 16 == 0);
        descriptor.num_elements =
                static_cast<std::uint64_t>(
                        replica.numel() / (kExpertBanks * kReplicaSlots));
        descriptor.element_bytes =
                static_cast<std::uint32_t>(home.element_size());
        EP_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(home.data_ptr()) % 16 == 0);
        EP_HOST_ASSERT(replica_address % 16 == 0);
    }
    weight_descriptors_ = copy_bytes_to_device(
            weight_descriptors.data(),
            weight_descriptors.size() * sizeof(WeightShardDescriptor),
            device_id_);

#if defined(PROBEEP_MUSA_INFERENCE_ONLY)
    grad_descriptors_ = torch::Tensor();
#else
    std::vector<Fp32GradShardDescriptor> grad_descriptors(
            home_grad_shards_.size());
    for (std::size_t shard = 0; shard < grad_descriptors.size(); ++shard) {
        const auto& home = home_grad_shards_[shard];
        const auto& replica = replica_grad_shards_[shard];
        EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(home) && PROBEEP_DEVICE_IS_ACCELERATOR(replica));
        EP_HOST_ASSERT(home.device().index() == device_id_ &&
                       replica.device().index() == device_id_);
        EP_HOST_ASSERT(home.scalar_type() == torch::kFloat32 &&
                       replica.scalar_type() == torch::kFloat32);
        EP_HOST_ASSERT(home.dim() >= 2 && home.size(0) == kExpertBanks &&
                       home.size(1) == kLocalExperts);
        EP_HOST_ASSERT(replica.dim() >= 2 && replica.size(0) == kExpertBanks &&
                       replica.size(1) == kReplicaSlots);
        EP_HOST_ASSERT(home.numel() / (kExpertBanks * kLocalExperts) ==
                       replica.numel() / (kExpertBanks * kReplicaSlots));
        auto* replica_begin = static_cast<std::uint8_t*>(replica.data_ptr());
        auto* nvl_begin = static_cast<std::uint8_t*>(local_nvl_base_);
        const auto replica_address = reinterpret_cast<std::uintptr_t>(replica_begin);
        const auto nvl_address = reinterpret_cast<std::uintptr_t>(nvl_begin);
        const auto replica_end = replica_address +
                (kExpertBanks - 1) * replica.stride(0) * replica.element_size() +
                kReplicaSlots * replica.stride(1) * replica.element_size();
        EP_HOST_ASSERT(replica_address >= nvl_address &&
                       replica_end <=
                               nvl_address + transport_nvl_bytes_ +
                                       kIpcPlanReserveBytes + kExpertPoolBytes);

        std::vector<std::uint64_t> master_pointers(kLocalExperts);
        const auto home_stride_bytes = home.stride(1) * home.element_size();
        auto* home_base = static_cast<std::uint8_t*>(home.data_ptr());
        for (int expert = 0; expert < kLocalExperts; ++expert)
            master_pointers[expert] = reinterpret_cast<std::uint64_t>(
                    home_base + expert * home_stride_bytes);
        auto master_pointer_table = copy_bytes_to_device(
                master_pointers.data(),
                master_pointers.size() * sizeof(std::uint64_t), device_id_);
        home_grad_pointer_tables_.push_back(master_pointer_table);

        auto& descriptor = grad_descriptors[shard];
        descriptor.master_expert_ptrs =
                reinterpret_cast<const std::uint64_t*>(
                        master_pointer_table.data_ptr());
        descriptor.master_bank_stride_bytes =
                static_cast<std::uint64_t>(
                        home.stride(0) * home.element_size());
        descriptor.replica_buffer_offset_bytes =
                static_cast<std::uint64_t>(replica_address - nvl_address);
        descriptor.replica_bank_stride_bytes =
                static_cast<std::uint64_t>(
                        replica.stride(0) * replica.element_size());
        descriptor.replica_slot_stride_bytes =
                static_cast<std::uint64_t>(
                        replica.stride(1) * replica.element_size());
        EP_HOST_ASSERT(descriptor.replica_slot_stride_bytes % 16 == 0);
        EP_HOST_ASSERT(descriptor.master_bank_stride_bytes % 16 == 0);
        EP_HOST_ASSERT((home.stride(1) * home.element_size()) % 16 == 0);
        descriptor.num_elements =
                static_cast<std::uint64_t>(
                        replica.numel() / (kExpertBanks * kReplicaSlots));
        EP_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(home.data_ptr()) % 16 == 0);
        EP_HOST_ASSERT(replica_address % 16 == 0);
    }
    grad_descriptors_ = copy_bytes_to_device(
            grad_descriptors.data(),
            grad_descriptors.size() * sizeof(Fp32GradShardDescriptor),
            device_id_);
#endif
}

internode::BalancedExpertTransportContext
BalancedRuntime::make_weight_transport_context(
        const BalancedHandle& handle, int qp_base,
        bool include_local_copy) const {
    validate(handle);
    const auto& slot = storage(handle);
    const auto& state = ring_[handle.slot_];
    const auto transport_epoch =
            handle.generation() * kPlanRingSlots + handle.slot() + 1;
    return internode::BalancedExpertTransportContext{
            slot.probe_seed_rows.data_ptr<std::int64_t>(),
            slot.probe_seed_rail_bytes.data_ptr<std::int64_t>(),
            slot.gathered_counts.data_ptr<int>(),
            slot.probe_observations.data_ptr<std::int64_t>(),
            slot.probe_dispatch_bytes.data_ptr<std::int64_t>(),
            slot.probe_network_bytes.data_ptr<std::int64_t>(),
            slot.probe_seed_summary.data_ptr<std::int64_t>(),
            slot.probe_seed_control.data_ptr<std::int64_t>(),
            include_local_copy ? slot.expert_slot.data_ptr<int>() : nullptr,
            peer_nvl_bases_,
            reinterpret_cast<const WeightShardDescriptor*>(
                    weight_descriptors_.data_ptr()),
            static_cast<int>(home_weight_shards_.size()),
            static_cast<std::uint8_t*>(symmetric_plan_base_),
            handle.expert_bank(),
            handle.weight_slot(),
            handle.generation(),
            transport_epoch,
            slot.probe_weight_telemetry.data_ptr<std::int64_t>(),
            local_probe_state(),
            state.network_probe_kind,
            state.network_probe_generation,
            qp_base,
    };
}

internode::BalancedExpertTransportContext
BalancedRuntime::prepare_fused_weight_stage(const BalancedHandle& handle) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    if (!weight_descriptors_.defined())
        return {};
    EP_HOST_ASSERT(state.weight_stage_pending);
    EP_HOST_ASSERT(!state.weight_transport_enqueued);
    // Weight and Token share DeepEP's channel QP. The existing sender
    // coordinator submits all Weight WQEs first, then starts Token traffic.
    auto context = make_weight_transport_context(handle, 0, true);
    state.weight_transport_enqueued = true;
    return context;
}

void BalancedRuntime::launch_local_weight_prepare(
        const BalancedHandle& handle, cudaStream_t stream,
        bool copy_in_dispatch) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(!state.weight_stage_pending);
    EP_HOST_ASSERT(!state.weight_transport_enqueued);
    if (!weight_descriptors_.defined())
        return;

    const auto& slot = storage(handle);
    const int server = rank_ / kRanksPerServer;
    const auto* domain_replica_expert =
            slot.replica_expert.data_ptr<int>() +
            server * kRanksPerServer * kReplicaSlots;
    const auto barrier_epoch =
            handle.generation() * kPlanRingSlots + handle.slot() + 1;
    launch_replica_bank_barrier(
            peer_nvl_bases_, transport_nvl_bytes_, rank_,
            handle.expert_bank(), 0, barrier_epoch,
            nullptr, -1, 0, stream);
    if (!copy_in_dispatch) {
        launch_direct_replica_weight_copy(
                domain_replica_expert, peer_nvl_bases_,
                reinterpret_cast<const WeightShardDescriptor*>(
                        weight_descriptors_.data_ptr()),
                static_cast<int>(home_weight_shards_.size()), rank_,
                kLocalExperts, kReplicaSlots, handle.expert_bank(), stream);
    }
    state.weight_stage_pending = true;
}

void BalancedRuntime::launch_weight_stage(const BalancedHandle& handle,
                                          cudaStream_t stream) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    if (!weight_descriptors_.defined())
        return;
    if (!state.weight_stage_pending)
        launch_local_weight_prepare(handle, stream);
#if defined(PROBEEP_MUSA_BUILD)
    // A single-server MUSA build has no cross-server Weight transport. The
    // local IPC/NVL replica copy above is the complete stage; do not enter the
    // mtshmem/NVSHMEM stub path just to publish an absent remote transfer.
    if constexpr (kNumServers == 1) {
        state.weight_transport_enqueued = true;
        return;
    }
#endif
    if (state.weight_transport_enqueued)
        return;
    EP_HOST_ASSERT(!state.network_probe_pending);
    const auto context = make_weight_transport_context(handle, 0);
    internode::launch_balanced_expert_transport(
            context, rank_, kNumChannels, stream);
    state.weight_transport_enqueued = true;
}

void BalancedRuntime::launch_weight_commit(const BalancedHandle& handle,
                                           cudaStream_t stream) {
    const auto& slot = storage(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(state.weight_stage_pending);
    EP_HOST_ASSERT(state.weight_transport_enqueued);
    // Stage and commit are always enqueued on Buffer::comm_stream. CUDA's
    // in-stream order is the dependency; a private record/wait event here
    // only adds work and cannot strengthen that ordering.
    const auto barrier_epoch =
            handle.generation() * kPlanRingSlots + handle.slot() + 1;
#if defined(PROBEEP_MUSA_BUILD)
    if constexpr (kNumServers == 1) {
        launch_replica_bank_barrier(
                peer_nvl_bases_, transport_nvl_bytes_, rank_,
                handle.expert_bank(), 1, barrier_epoch,
                local_probe_state(), state.network_probe_kind,
                state.network_probe_generation, stream);
        state.network_probe_kind = -1;
        state.network_probe_generation = 0;
        state.weight_stage_pending = false;
        state.weight_transport_enqueued = false;
        return;
    }
#endif
    // The opening bank barrier was enqueued before Dispatch. Server-local
    // copies and cross-server Weight staging ran inside the fused Dispatch
    // kernel. Materialize only the cross-server RX bytes, then publish this PP
    // bank to the Expert MLP.
    launch_cross_server_replica_weight_materialize(
            slot.probe_seed_rows.data_ptr<std::int64_t>(),
            slot.probe_seed_rail_bytes.data_ptr<std::int64_t>(),
            slot.replica_expert.data_ptr<std::int32_t>(), peer_nvl_bases_,
            reinterpret_cast<const WeightShardDescriptor*>(
                    weight_descriptors_.data_ptr()),
            static_cast<int>(home_weight_shards_.size()), symmetric_plan_base_, rank_,
            kLocalExperts, kReplicaSlots, handle.expert_bank(),
            handle.weight_slot(),
            slot.probe_weight_telemetry.data_ptr<std::int64_t>(), stream);
    // The receiver returns credit only after every RX byte has been copied out
    // of the transport slot. Source completion and ACK CQ retirement remain
    // deferred until this slot is selected again.
    launch_balanced_expert_ack(
            make_weight_transport_context(handle, 0, false), rank_,
            kNumChannels, stream);
    launch_replica_bank_barrier(
            peer_nvl_bases_, transport_nvl_bytes_, rank_,
            handle.expert_bank(), 1, barrier_epoch,
            local_probe_state(), state.network_probe_kind,
            state.network_probe_generation, stream);
    state.network_probe_kind = -1;
    state.network_probe_generation = 0;
    state.weight_stage_pending = false;
    state.weight_transport_enqueued = false;
}

void BalancedRuntime::launch_weight_sync(const BalancedHandle& handle,
                                         cudaStream_t stream) {
    launch_weight_stage(handle, stream);
    launch_weight_commit(handle, stream);
}

void BalancedRuntime::launch_grad_reduce(const BalancedHandle& handle,
                                         cudaStream_t stream) {
    const auto& slot = storage(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(state.backward_pending && !state.release_enqueued);
    CUDA_CHECK(cudaStreamWaitEvent(stream, state.reusable_event, 0));
    const int server = rank_ / kRanksPerServer;
    const auto* domain_replica_expert =
            slot.replica_expert.data_ptr<int>() +
            server * kRanksPerServer * kReplicaSlots;
    intranode::barrier(barrier_signal_ptrs_, rank_ % kRanksPerServer,
                       kRanksPerServer, stream);
    launch_deterministic_fp32_replica_grad_reduce(
            domain_replica_expert, peer_nvl_bases_,
            reinterpret_cast<const Fp32GradShardDescriptor*>(
                    grad_descriptors_.data_ptr()),
            static_cast<int>(home_grad_shards_.size()), rank_,
            kLocalExperts, kReplicaSlots, handle.expert_bank(), stream);
    intranode::barrier(barrier_signal_ptrs_, rank_ % kRanksPerServer,
                       kRanksPerServer, stream);
    state.backward_pending = false;
    release(handle, stream);
}

void BalancedRuntime::complete_backward(const BalancedHandle& handle,
                                        cudaStream_t stream) {
    validate(handle);
    auto& state = ring_[handle.slot_];
    EP_HOST_ASSERT(state.backward_pending && !state.release_enqueued);
    CUDA_CHECK(cudaStreamWaitEvent(stream, state.reusable_event, 0));
    state.backward_pending = false;
    release(handle, stream);
}

} // namespace deep_ep::moonep

namespace deep_ep {

void Buffer::register_balanced_expert_pools(
        const std::vector<torch::Tensor>& home_weight_shards,
        const std::vector<torch::Tensor>& replica_weight_shards,
        const std::vector<torch::Tensor>& home_grad_shards,
        const std::vector<torch::Tensor>& replica_grad_shards) {
    balanced_runtime->register_expert_pools(
            home_weight_shards, replica_weight_shards,
            home_grad_shards, replica_grad_shards);
}

std::optional<EventHandle> Buffer::balanced_weight_sync(
        const moonep::BalancedHandle& handle,
        std::optional<EventHandle>& previous_event, bool async) {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    balanced_runtime->launch_weight_sync(handle, comm_stream);
    if (async)
        return EventHandle(comm_stream);

    stream_wait(compute_stream, comm_stream);
    return std::nullopt;
}

std::optional<EventHandle> Buffer::balanced_weight_stage(
        const moonep::BalancedHandle& handle,
        std::optional<EventHandle>& previous_event, bool async) {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    balanced_runtime->launch_weight_stage(handle, comm_stream);
    if (async)
        return EventHandle(comm_stream);

    stream_wait(compute_stream, comm_stream);
    return std::nullopt;
}

std::optional<EventHandle> Buffer::balanced_weight_commit(
        const moonep::BalancedHandle& handle,
        std::optional<EventHandle>& previous_event, bool async) {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    balanced_runtime->launch_weight_commit(handle, comm_stream);
    if (async)
        return EventHandle(comm_stream);

    stream_wait(compute_stream, comm_stream);
    return std::nullopt;
}

std::optional<EventHandle> Buffer::balanced_grad_reduce(
        const moonep::BalancedHandle& handle,
        std::optional<EventHandle>& previous_event, bool async) {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    balanced_runtime->launch_grad_reduce(handle, comm_stream);
    if (async)
        return EventHandle(comm_stream);

    stream_wait(compute_stream, comm_stream);
    return std::nullopt;
}

std::optional<EventHandle> Buffer::balanced_finish_backward(
        const moonep::BalancedHandle& handle,
        std::optional<EventHandle>& previous_event, bool async) {
    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    balanced_runtime->complete_backward(handle, comm_stream);
    if (async)
        return EventHandle(comm_stream);

    stream_wait(compute_stream, comm_stream);
    return std::nullopt;
}

} // namespace deep_ep

namespace deep_ep::moonep {

void bind_balanced_handle(pybind11::module_& module) {
    module.def("bf16_grouped_mm_out", &bf16_grouped_mm_out,
               pybind11::arg("mat_a"), pybind11::arg("mat_b"),
               pybind11::arg("offsets"), pybind11::arg("output"));
    module.def("fp8_dequantize_rows_out", &fp8_dequantize_rows_out,
               pybind11::arg("input"), pybind11::arg("scales"),
               pybind11::arg("row_end"), pybind11::arg("output"));
    module.def("compact_bf16_rows", &compact_bf16_rows,
               pybind11::arg("input"), pybind11::arg("row_indices"));
    module.def("scatter_bf16_rows", &scatter_bf16_rows,
               pybind11::arg("output"), pybind11::arg("input"),
               pybind11::arg("row_indices"));
    module.def("build_m_idx_from_layout", &build_m_idx_from_layout,
               pybind11::arg("slot_count"), pybind11::arg("slot_begin"),
               pybind11::arg("num_rows"));
    module.def("build_m_idx_and_valid_rows", &build_m_idx_and_valid_rows,
               pybind11::arg("slot_count"), pybind11::arg("slot_begin"),
               pybind11::arg("num_rows"));
    pybind11::class_<BalancedHandle>(module, "ProbeepBalancedHandle")
        .def_property_readonly("slot", &BalancedHandle::slot)
        .def_property_readonly("generation", &BalancedHandle::generation)
        .def_property_readonly("num_tokens", &BalancedHandle::num_tokens)
        .def_property_readonly("expert_bank", &BalancedHandle::expert_bank)
        .def_property_readonly("route_dst", &BalancedHandle::route_dst)
        .def_property_readonly("exec_rank", &BalancedHandle::exec_rank)
        .def_property_readonly("exec_slot", &BalancedHandle::exec_slot)
        .def_property_readonly("is_token_in_rank", &BalancedHandle::is_token_in_rank)
        .def_property_readonly("slot_count", &BalancedHandle::slot_count)
        .def_property_readonly("slot_begin", &BalancedHandle::slot_begin)
        .def_property_readonly("grouped_mm_offsets", &BalancedHandle::grouped_mm_offsets)
        .def_property_readonly("replica_expert", &BalancedHandle::replica_expert)
        .def_property_readonly("slot_expert", &BalancedHandle::slot_expert)
        .def_property_readonly("num_tokens_per_rank", &BalancedHandle::num_tokens_per_rank)
        .def_property_readonly("num_tokens_per_rdma_rank", &BalancedHandle::num_tokens_per_rdma_rank)
        .def_property_readonly("num_tokens_per_exec_slot", &BalancedHandle::num_tokens_per_exec_slot)
        .def_property_readonly("exec_x", &BalancedHandle::exec_x)
        .def_property_readonly("exec_x_scales", &BalancedHandle::exec_x_scales)
        .def_property_readonly("exec_weights", &BalancedHandle::exec_weights)
        .def_property_readonly("exec_y", &BalancedHandle::exec_y)
        .def_property_readonly("combined_x", &BalancedHandle::combined_x)
        .def_property_readonly("recv_count", &BalancedHandle::recv_count)
        .def_property_readonly("recv_src_meta", &BalancedHandle::recv_src_meta)
        .def_property_readonly("recv_route_rows", &BalancedHandle::recv_route_rows)
        .def_property_readonly("probe_observations",
                               &BalancedHandle::probe_observations)
        .def_property_readonly("probe_dispatch_bytes",
                               &BalancedHandle::probe_dispatch_bytes)
        .def_property_readonly("probe_network_bytes",
                               &BalancedHandle::probe_network_bytes)
        .def_property_readonly("probe_tx_headroom",
                               &BalancedHandle::probe_tx_headroom)
        .def_property_readonly("probe_rx_headroom",
                               &BalancedHandle::probe_rx_headroom)
        .def_property_readonly("probe_seed_rows",
                               &BalancedHandle::probe_seed_rows)
        .def_property_readonly("probe_seed_rail_bytes",
                               &BalancedHandle::probe_seed_rail_bytes)
        .def_property_readonly("probe_seed_assigned_tx",
                               &BalancedHandle::probe_seed_assigned_tx)
        .def_property_readonly("probe_seed_assigned_rx",
                               &BalancedHandle::probe_seed_assigned_rx)
        .def_property_readonly("probe_seed_summary",
                               &BalancedHandle::probe_seed_summary)
        .def_property_readonly("probe_seed_control",
                               &BalancedHandle::probe_seed_control)
        .def_property_readonly("probe_weight_telemetry",
                               &BalancedHandle::probe_weight_telemetry);
}

void bind_balanced_buffer(pybind11::class_<Buffer>& buffer_class) {
    namespace py = pybind11;
    buffer_class
        .def("configure_balanced", &Buffer::configure_balanced,
             py::arg("max_cross_server_seeds") = kProbeMaxCrossServerSeeds,
             py::arg("rho_numerator") = kProbeRhoNumerator,
             py::arg("rho_denominator") = kProbeRhoDenominator)
        .def("balanced_probe_reset", &Buffer::balanced_probe_reset)
        .def("balanced_probe_begin", &Buffer::balanced_probe_begin,
             py::arg("compute_kind"))
        .def("balanced_probe_end", &Buffer::balanced_probe_end,
             py::arg("compute_kind"), py::arg("generation"))
        .def("get_balanced_expert_pool_views",
             &Buffer::get_balanced_expert_pool_views)
        .def("balanced_dispatch", &Buffer::balanced_dispatch,
             py::arg("x"), py::arg("x_scales"), py::arg("topk_idx"),
             py::arg("topk_weights"), py::arg("config"),
             py::arg("previous_event"), py::arg("async_finish"),
             py::arg("compute_kind"), py::arg("defer_weight_commit"))
        .def("balanced_combine", &Buffer::balanced_combine,
             py::arg("x"), py::arg("handle"), py::arg("config"),
             py::arg("previous_event"), py::arg("async_finish"),
             py::arg("release_after_combine"))
        .def("balanced_dispatch_backward",
             &Buffer::balanced_dispatch_backward,
             py::arg("grad_out"), py::arg("handle"), py::arg("config"),
             py::arg("previous_event"), py::arg("async_finish"))
        .def("balanced_combine_backward",
             &Buffer::balanced_combine_backward,
             py::arg("exec_grad_x"), py::arg("handle"),
             py::arg("config"), py::arg("previous_event"),
             py::arg("async_finish"))
        .def("register_balanced_expert_pools",
             &Buffer::register_balanced_expert_pools,
             py::arg("home_weight_shards"), py::arg("replica_weight_shards"),
             py::arg("home_grad_shards"), py::arg("replica_grad_shards"))
        .def("balanced_weight_sync", &Buffer::balanced_weight_sync,
             py::arg("handle"), py::arg("previous_event"),
             py::arg("async_finish"))
        .def("balanced_weight_stage", &Buffer::balanced_weight_stage,
             py::arg("handle"), py::arg("previous_event"),
             py::arg("async_finish"))
        .def("balanced_weight_commit", &Buffer::balanced_weight_commit,
             py::arg("handle"), py::arg("previous_event"),
             py::arg("async_finish"))
        .def("balanced_grad_reduce", &Buffer::balanced_grad_reduce,
             py::arg("handle"), py::arg("previous_event"),
             py::arg("async_finish"))
        .def("balanced_finish_backward", &Buffer::balanced_finish_backward,
             py::arg("handle"), py::arg("previous_event"),
             py::arg("async_finish"));
}

} // namespace deep_ep::moonep
