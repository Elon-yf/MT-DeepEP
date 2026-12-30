#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDADataType.h>
#include <cuda_runtime.h>
#include <memory>
#include <pybind11/functional.h>
#include <torch/python.h>

#include "deep_ep.hpp"
#include "kernels/api.cuh"
#include "kernels/configs.cuh"
#include "kernels/moonep_exchange.cuh"
#include "kernels/moonep_plan.cuh"
#include "kernels/moonep_transport.cuh"
#include "moonep_binding.hpp"

#ifdef PROBEEP_MUSA_COMPACT_EXECUTION
constexpr int kMusaPlanTokenPadding = 1;
#else
constexpr int kMusaPlanTokenPadding = deep_ep::moonep::kTokenPadding;
#endif

namespace deep_ep {

void Buffer::configure_balanced(int max_cross_server_seeds,
                                int rho_numerator,
                                int rho_denominator) {
    EP_HOST_ASSERT(available);
    EP_HOST_ASSERT(balanced_mode);
    EP_HOST_ASSERT(num_ranks == moonep::kWorldSize);
    EP_HOST_ASSERT(num_nvl_bytes > 0 and num_rdma_bytes > 0);
    EP_HOST_ASSERT(not low_latency_mode);
    EP_HOST_ASSERT(balanced_runtime);

    auto* symmetric_plan_base =
            static_cast<uint8_t*>(rdma_buffer_ptr) + num_rdma_bytes;
    balanced_runtime->configure(
            rank, device_id, internode::get_source_meta_bytes(), num_nvl_bytes,
            buffer_ptrs[nvl_rank], buffer_ptrs_gpu, barrier_signal_ptrs_gpu,
            symmetric_plan_base, comm_stream, max_cross_server_seeds,
            rho_numerator, rho_denominator);
}

void Buffer::balanced_probe_reset() {
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    balanced_runtime->reset_probes(at::cuda::getCurrentCUDAStream());
}

std::uint64_t Buffer::balanced_probe_begin(int compute_kind) {
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    return balanced_runtime->begin_compute_probe(
            compute_kind, at::cuda::getCurrentCUDAStream());
}

void Buffer::balanced_probe_end(int compute_kind, std::uint64_t generation) {
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    balanced_runtime->end_compute_probe(
            compute_kind, generation, at::cuda::getCurrentCUDAStream());
}

moonep::ExpertPoolViews Buffer::get_balanced_expert_pool_views() const {
    EP_HOST_ASSERT(available);
    EP_HOST_ASSERT(balanced_mode);
    EP_HOST_ASSERT(num_nvl_bytes > 0 and not low_latency_mode);
    return moonep::make_expert_pool_views(
            buffer_ptrs[nvl_rank],
            num_nvl_bytes + moonep::kIpcPlanReserveBytes, device_id);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           moonep::BalancedHandle, std::optional<EventHandle>>
Buffer::balanced_dispatch(const torch::Tensor& x,
                          const torch::Tensor& x_scales,
                          const torch::Tensor& topk_idx,
                          const torch::Tensor& topk_weights,
                          const Config& config,
                          std::optional<EventHandle>& previous_event,
                          bool async, int compute_kind,
                          bool defer_weight_commit) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(x) and x.is_contiguous() and
                   x.scalar_type() == torch::kFloat8_e4m3fn);
    EP_HOST_ASSERT(x.dim() == 2 and x.size(1) == moonep::kHidden);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(x_scales) and x_scales.dim() == 2 and
                   x_scales.scalar_type() == torch::kFloat32);
    EP_HOST_ASSERT(x_scales.size(0) == x.size(0) and
                   x_scales.size(1) == moonep::kFp8Scales);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(topk_idx) and topk_idx.is_contiguous() and
                   topk_idx.scalar_type() == torch::kInt64 and
                   topk_idx.dim() == 2 and topk_idx.size(0) == x.size(0) and
                   topk_idx.size(1) == moonep::kTopK);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(topk_weights) and topk_weights.is_contiguous() and
                   topk_weights.scalar_type() == torch::kFloat32 and
                   topk_weights.sizes() == topk_idx.sizes());
    EP_HOST_ASSERT(x.size(0) <= moonep::kMaxTokensPerRank);
    EP_HOST_ASSERT(config.num_sms == moonep::kNumSms);
    EP_HOST_ASSERT(compute_kind >= 0 &&
                   compute_kind < moonep::kNumProbeKinds);

    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    const int num_tokens = static_cast<int>(x.size(0));
    const int hidden_int4 = static_cast<int>(
            x.size(1) * x.element_size() / sizeof(int4));
    const int nvs = moonep::kNumServers * num_tokens * moonep::kTopK +
                    (moonep::kTokenPadding - 1) * moonep::kExecutionSlots;
    const auto probe_generation =
            balanced_runtime->active_probe_generation(compute_kind);
    auto handle = balanced_runtime->acquire(num_tokens);
    auto& slot = balanced_runtime->storage(handle);
    const auto transport_epoch =
            handle.generation() * moonep::kPlanRingSlots + handle.slot() + 1;
    const auto workspace = moonep::ServerLocalPlanWorkspace{
        slot.local_histogram.data_ptr<int>(),
        slot.local_ordinal.data_ptr<int>(),
        slot.tokens_per_expert_prefix.data_ptr<int>(),
        slot.alloc_prefix.data_ptr<int>(),
        slot.initial_alloc.data_ptr<int>(),
        slot.expert_slot.data_ptr<int>(),
    };

    // Measure the complete fused communication chain, including the planner.
    moonep::begin_probe_network(
            balanced_runtime->local_probe_state(), compute_kind,
            probe_generation, comm_stream);

    moonep::launch_local_histogram_and_ordinal(
            topk_idx.data_ptr<int64_t>(), num_tokens,
            slot.local_histogram.data_ptr<int>(),
            slot.local_ordinal.data_ptr<int>(), comm_stream);
    internode::balanced_publish_paired_state(
            slot.local_histogram.data_ptr<int>(),
            balanced_runtime->local_probe_state(),
            balanced_runtime->symmetric_plan(handle.slot()),
            slot.gathered_counts.data_ptr<int>(),
            reinterpret_cast<std::uint64_t*>(
                    slot.probe_observations.data_ptr<int64_t>()),
            reinterpret_cast<std::uint64_t*>(
                    slot.probe_dispatch_bytes.data_ptr<int64_t>()),
            reinterpret_cast<std::uint64_t*>(
                    slot.probe_network_bytes.data_ptr<int64_t>()),
            buffer_ptrs_gpu,
            balanced_runtime->ipc_plan_reserve_offset(handle.slot()),
            balanced_runtime->ipc_plan_barrier_offset(handle.slot()),
            transport_epoch,
            rank, comm_stream);
    moonep::launch_observed_server_local_plan_from_counts(
            topk_idx.data_ptr<int64_t>(),
            slot.gathered_counts.data_ptr<int>(),
            rank, num_tokens, kMusaPlanTokenPadding, workspace,
            slot.route_dst.data_ptr<int>(), slot.exec_rank.data_ptr<int>(),
            slot.exec_slot.data_ptr<int>(),
            slot.is_token_in_rank.data_ptr<bool>(),
            slot.slot_count.data_ptr<int>(), slot.slot_begin.data_ptr<int>(),
            slot.grouped_mm_offsets.data_ptr<int>(),
            slot.replica_expert.data_ptr<int>(),
            slot.slot_expert.data_ptr<int>(),
            slot.num_tokens_per_rank.data_ptr<int>(),
            slot.num_tokens_per_rdma_rank.data_ptr<int>(),
            slot.num_tokens_per_exec_slot.data_ptr<int>(),
            slot.probe_seed_rows.data_ptr<int64_t>(),
            slot.probe_seed_rail_bytes.data_ptr<int64_t>(),
            slot.probe_seed_assigned_tx.data_ptr<int64_t>(),
            slot.probe_seed_assigned_rx.data_ptr<int64_t>(),
            slot.probe_seed_summary.data_ptr<int64_t>(),
            slot.probe_observations.data_ptr<int64_t>(),
            slot.probe_dispatch_bytes.data_ptr<int64_t>(),
            slot.probe_network_bytes.data_ptr<int64_t>(), compute_kind,
            balanced_runtime->rho_numerator(),
            balanced_runtime->rho_denominator(),
            moonep::kProbePathBytesPerNs, moonep::kProbeMaxHeadroomBytes,
            moonep::kProbeExpertWeightBytes,
            moonep::kProbeAdmissionChunkBytes,
            balanced_runtime->max_cross_server_seeds(),
            slot.probe_tx_headroom.data_ptr<int64_t>(),
            slot.probe_rx_headroom.data_ptr<int64_t>(),
            slot.probe_seed_control.data_ptr<int64_t>(),
            balanced_runtime->local_probe_state(),
            slot.exec_weights.data_ptr<float>(), comm_stream);
    // Open this PP bank before Dispatch. Its existing sender warps refill local
    // replicas while forwarder warps submit cross-server Weight; Token starts
    // only after both Weight paths have reached their readiness boundary.
    balanced_runtime->launch_local_weight_prepare(handle, comm_stream, true);
    if (probe_generation > 0)
        balanced_runtime->track_network_probe(
                handle, compute_kind, probe_generation);
    auto expert_context =
            balanced_runtime->prepare_fused_weight_stage(handle);
    internode::balanced_notify_dispatch(
            slot.num_tokens_per_rank.data_ptr<int>(),
            slot.num_tokens_per_rdma_rank.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(),
            slot.recv_rdma_count.data_ptr<int>(),
            slot.is_token_in_rank.data_ptr<bool>(), num_tokens,
            moonep::kNumChannels, hidden_int4, moonep::kFp8Scales,
            slot.rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.gbl_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_gbl_rank_prefix_sum.data_ptr<int>(),
            rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
            buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
            barrier_signal_ptrs_gpu, rank, comm_stream,
            config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
            num_nvl_bytes, balanced_runtime->local_probe_state(), compute_kind,
            probe_generation, moonep::kDispatchWireBytesPerToken);
    internode::balanced_dispatch(
            slot.exec_x.data_ptr(), slot.exec_x_scales.data_ptr<float>(),
            slot.exec_weights.data_ptr<float>(),
            slot.recv_route_rows.data_ptr<int>(), slot.recv_src_meta.data_ptr(),
            x.data_ptr(), x_scales.data_ptr<float>(),
            slot.route_dst.data_ptr<int>(), topk_weights.data_ptr<float>(),
            slot.send_rdma_head.data_ptr<int>(),
            slot.send_nvl_head.data_ptr<int>(),
            slot.recv_rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_gbl_channel_prefix_matrix.data_ptr<int>(),
            slot.rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.gbl_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_gbl_rank_prefix_sum.data_ptr<int>(),
            slot.is_token_in_rank.data_ptr<bool>(), num_tokens, hidden_int4,
            moonep::kFp8Scales, static_cast<int>(x_scales.stride(0)),
            static_cast<int>(x_scales.stride(1)), nvs,
            rdma_buffer_ptr, config.num_max_rdma_chunked_send_tokens,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens, rank, comm_stream,
            moonep::kNumChannels, expert_context);
    if (probe_generation > 0)
        balanced_runtime->mark_network_probe_enqueued(
                handle, compute_kind, probe_generation);
    // Production paths enqueue the required materialize/bank barrier in the
    // same C++ call. Only the unscored timeline path defers it so the commit
    // can retain an independent visible interval.
    if (!defer_weight_commit)
        balanced_runtime->launch_weight_commit(handle, comm_stream);
    std::optional<EventHandle> event;
    if (async)
        event = EventHandle(comm_stream);
    else
        stream_wait(compute_stream, comm_stream);

    auto exec_x = slot.exec_x.narrow(0, 0, nvs);
    auto exec_scales = slot.exec_x_scales.narrow(0, 0, nvs);
    auto exec_weights = slot.exec_weights.narrow(0, 0, nvs);
    auto local_counts = slot.slot_count.select(0, rank);
    for (auto* tensor : {&x, &x_scales, &topk_idx, &topk_weights})
        tensor->record_stream(comm_stream);
    return {exec_x, exec_scales, exec_weights, local_counts, handle, event};
#elif defined(PROBEEP_MUSA_BUILD)
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    EP_HOST_ASSERT(moonep::kNumServers == 1);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(x) and x.is_contiguous() and
                   x.scalar_type() == torch::kFloat8_e4m3fn);
    EP_HOST_ASSERT(x.dim() == 2 and x.size(1) == moonep::kHidden);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(x_scales) and x_scales.dim() == 2 and
                   x_scales.scalar_type() == torch::kFloat32);
    EP_HOST_ASSERT(x_scales.size(0) == x.size(0) and
                   x_scales.size(1) == moonep::kFp8Scales);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(topk_idx) and topk_idx.is_contiguous() and
                   topk_idx.scalar_type() == torch::kInt64 and
                   topk_idx.dim() == 2 and topk_idx.size(0) == x.size(0) and
                   topk_idx.size(1) == moonep::kTopK);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(topk_weights) and topk_weights.is_contiguous() and
                   topk_weights.scalar_type() == torch::kFloat32 and
                   topk_weights.sizes() == topk_idx.sizes());
    EP_HOST_ASSERT(x.size(0) <= moonep::kMaxTokensPerRank);
    EP_HOST_ASSERT(config.num_sms == moonep::kNumSms);
    EP_HOST_ASSERT(compute_kind >= 0 &&
                   compute_kind < moonep::kNumProbeKinds);
    (void)defer_weight_commit;

    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    const int num_tokens = static_cast<int>(x.size(0));
    const int hidden_int4 = static_cast<int>(
            x.size(1) * x.element_size() / sizeof(int4));
    const int nvs = moonep::kNumServers * num_tokens * moonep::kTopK +
                    (moonep::kTokenPadding - 1) * moonep::kExecutionSlots;
    const auto probe_generation =
            balanced_runtime->active_probe_generation(compute_kind);
    auto handle = balanced_runtime->acquire(num_tokens);
    auto& slot = balanced_runtime->storage(handle);
    const auto transport_epoch =
            handle.generation() * moonep::kPlanRingSlots + handle.slot() + 1;
    const auto workspace = moonep::ServerLocalPlanWorkspace{
        slot.local_histogram.data_ptr<int>(),
        slot.local_ordinal.data_ptr<int>(),
        slot.tokens_per_expert_prefix.data_ptr<int>(),
        slot.alloc_prefix.data_ptr<int>(),
        slot.initial_alloc.data_ptr<int>(),
        slot.expert_slot.data_ptr<int>(),
    };

    moonep::begin_probe_network(
            balanced_runtime->local_probe_state(), compute_kind,
            probe_generation, comm_stream);
    moonep::launch_local_histogram_and_ordinal(
            topk_idx.data_ptr<int64_t>(), num_tokens,
            slot.local_histogram.data_ptr<int>(),
            slot.local_ordinal.data_ptr<int>(), comm_stream);
    internode::balanced_publish_paired_state_local(
            slot.local_histogram.data_ptr<int>(),
            balanced_runtime->local_probe_state(),
            balanced_runtime->symmetric_plan(handle.slot()),
            slot.gathered_counts.data_ptr<int>(),
            reinterpret_cast<std::uint64_t*>(
                    slot.probe_observations.data_ptr<int64_t>()),
            reinterpret_cast<std::uint64_t*>(
                    slot.probe_dispatch_bytes.data_ptr<int64_t>()),
            reinterpret_cast<std::uint64_t*>(
                    slot.probe_network_bytes.data_ptr<int64_t>()),
            buffer_ptrs_gpu,
            balanced_runtime->ipc_plan_reserve_offset(handle.slot()),
            balanced_runtime->ipc_plan_barrier_offset(handle.slot()),
            transport_epoch,
            rank, comm_stream);
    moonep::launch_observed_server_local_plan_from_counts(
            topk_idx.data_ptr<int64_t>(),
            slot.gathered_counts.data_ptr<int>(),
            rank, num_tokens, kMusaPlanTokenPadding, workspace,
            slot.route_dst.data_ptr<int>(), slot.exec_rank.data_ptr<int>(),
            slot.exec_slot.data_ptr<int>(),
            slot.is_token_in_rank.data_ptr<bool>(),
            slot.slot_count.data_ptr<int>(), slot.slot_begin.data_ptr<int>(),
            slot.grouped_mm_offsets.data_ptr<int>(),
            slot.replica_expert.data_ptr<int>(),
            slot.slot_expert.data_ptr<int>(),
            slot.num_tokens_per_rank.data_ptr<int>(),
            slot.num_tokens_per_rdma_rank.data_ptr<int>(),
            slot.num_tokens_per_exec_slot.data_ptr<int>(),
            slot.probe_seed_rows.data_ptr<int64_t>(),
            slot.probe_seed_rail_bytes.data_ptr<int64_t>(),
            slot.probe_seed_assigned_tx.data_ptr<int64_t>(),
            slot.probe_seed_assigned_rx.data_ptr<int64_t>(),
            slot.probe_seed_summary.data_ptr<int64_t>(),
            slot.probe_observations.data_ptr<int64_t>(),
            slot.probe_dispatch_bytes.data_ptr<int64_t>(),
            slot.probe_network_bytes.data_ptr<int64_t>(), compute_kind,
            balanced_runtime->rho_numerator(),
            balanced_runtime->rho_denominator(),
            moonep::kProbePathBytesPerNs, moonep::kProbeMaxHeadroomBytes,
            moonep::kProbeExpertWeightBytes,
            moonep::kProbeAdmissionChunkBytes,
            balanced_runtime->max_cross_server_seeds(),
            slot.probe_tx_headroom.data_ptr<int64_t>(),
            slot.probe_rx_headroom.data_ptr<int64_t>(),
            slot.probe_seed_control.data_ptr<int64_t>(),
            balanced_runtime->local_probe_state(),
            slot.exec_weights.data_ptr<float>(), comm_stream);

    // Only the current execution prefix can be observed by this transaction.
    // Keep padding rows inside nvs zeroed, while avoiding writes to the unused
    // compile-time tail. The receive metadata prefix is written completely by
    // the atomic append producers and is therefore not pre-cleared.
    CUDA_CHECK(cudaMemsetAsync(
            slot.exec_x.data_ptr(), 0,
            static_cast<std::size_t>(nvs) * moonep::kHidden *
                    slot.exec_x.element_size(),
            comm_stream));
    CUDA_CHECK(cudaMemsetAsync(
            slot.exec_x_scales.data_ptr(), 0,
            static_cast<std::size_t>(nvs) * moonep::kFp8Scales *
                    sizeof(float),
            comm_stream));
    CUDA_CHECK(cudaMemsetAsync(
            slot.exec_weights.data_ptr(), 0,
            static_cast<std::size_t>(nvs) * sizeof(float), comm_stream));
    const int num_channels = config.num_sms / 2;
    const int num_memset_int = num_channels * num_ranks * 4;
    CUDA_CHECK(cudaMemsetAsync(
            static_cast<int*>(buffer_ptrs[nvl_rank]) + num_ranks * num_ranks,
            0, num_memset_int * static_cast<int>(sizeof(int)), comm_stream));
    intranode::barrier(barrier_signal_ptrs_gpu, rank, num_ranks, comm_stream);

    internode::balance_local_scatter(
            slot.route_dst.data_ptr<int>(), topk_weights.data_ptr<float>(),
            x.data_ptr(), x_scales.data_ptr<float>(),
            slot.exec_weights.data_ptr<float>(), slot.exec_x.data_ptr(),
            slot.exec_x_scales.data_ptr(),
            slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(),
            reinterpret_cast<int*>(slot.recv_src_meta.data_ptr()),
            num_tokens, hidden_int4, moonep::kFp8Scales,
            static_cast<int>(x_scales.stride(0)),
            moonep::kFp8Scales, nvs, rank, comm_stream);
    internode::balance_route_dispatch(
            slot.exec_x.data_ptr(), slot.exec_x_scales.data_ptr<float>(),
            slot.exec_weights.data_ptr<float>(),
            slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(),
            reinterpret_cast<int*>(slot.recv_src_meta.data_ptr()),
            x.data_ptr(), x_scales.data_ptr<float>(),
            slot.route_dst.data_ptr<int>(), topk_weights.data_ptr<float>(),
            slot.is_token_in_rank.data_ptr<bool>(), num_tokens, hidden_int4,
            moonep::kFp8Scales, static_cast<int>(x_scales.stride(0)),
            static_cast<int>(x_scales.stride(1)), nvs, buffer_ptrs_gpu, rank,
            num_ranks, comm_stream, config.num_sms,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens);

    std::optional<EventHandle> event;
    if (async)
        event = EventHandle(comm_stream);
    else
        stream_wait(compute_stream, comm_stream);

    auto exec_x = slot.exec_x.narrow(0, 0, nvs);
    auto exec_scales = slot.exec_x_scales.narrow(0, 0, nvs);
    auto exec_weights = slot.exec_weights.narrow(0, 0, nvs);
    auto local_counts = slot.slot_count.select(0, rank);
    for (auto* tensor : {&x, &x_scales, &topk_idx, &topk_weights})
        tensor->record_stream(comm_stream);
    return {exec_x, exec_scales, exec_weights, local_counts, handle, event};
#else
    EP_HOST_ASSERT(false and "balanced internode dispatch requires NVSHMEM");
    return {};
#endif
}

std::tuple<torch::Tensor, std::optional<EventHandle>>
Buffer::balanced_combine(const torch::Tensor& x,
                         const moonep::BalancedHandle& handle,
                         const Config& config,
                         std::optional<EventHandle>& previous_event,
                         bool async, bool release_after_combine) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(x) and x.is_contiguous() and
                   x.scalar_type() == torch::kBFloat16 and
                   x.dim() == 2 and x.size(1) == moonep::kHidden);
    EP_HOST_ASSERT(x.size(0) >= moonep::kNumServers * handle.num_tokens() *
                                      moonep::kTopK +
                                  (moonep::kTokenPadding - 1) *
                                      moonep::kExecutionSlots);
    EP_HOST_ASSERT(config.num_sms == moonep::kNumSms);

    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    auto& slot = balanced_runtime->storage(handle);
    const int num_tokens = handle.num_tokens();
    const int nvs = moonep::kNumServers * num_tokens * moonep::kTopK +
                    (moonep::kTokenPadding - 1) * moonep::kExecutionSlots;
    const int hidden_int4 = static_cast<int>(
            moonep::kHidden * sizeof(nv_bfloat16) / sizeof(int4));
    auto& transport_y = balanced_runtime->transport_y();
    internode::launch_precombine_bf16(
            transport_y.data_ptr(), x.data_ptr(),
            slot.exec_weights.data_ptr<float>(),
            slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(), moonep::kHidden,
            num_tokens * moonep::kWorldSize, comm_stream);
    internode::cached_notify(
            hidden_int4, 0, 0, moonep::kTopK, num_ranks,
            moonep::kNumChannels, num_tokens,
            slot.send_rdma_head.data_ptr<int>(),
            slot.recv_rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.send_nvl_head.data_ptr<int>(), rdma_buffer_ptr,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_recv_tokens,
            barrier_signal_ptrs_gpu, rank, comm_stream,
            config.get_rdma_buffer_size_hint(
                    moonep::kHidden * sizeof(nv_bfloat16), num_ranks),
            num_nvl_bytes, false, false);
    internode::balanced_combine(
            slot.combined_x.data_ptr(),
            slot.is_token_in_rank.data_ptr<bool>(), transport_y.data_ptr(),
            nullptr,
            slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(),
            slot.send_rdma_head.data_ptr<int>(),
            slot.send_nvl_head.data_ptr<int>(), slot.recv_src_meta.data_ptr(),
            slot.recv_rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.recv_gbl_channel_prefix_matrix.data_ptr<int>(),
            num_tokens, moonep::kHidden, nvs, rdma_buffer_ptr,
            config.num_max_rdma_chunked_send_tokens,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens, rank, comm_stream,
            moonep::kNumChannels);

    handle.finish(comm_stream, not release_after_combine);
    std::optional<EventHandle> event;
    if (async)
        event = EventHandle(comm_stream);
    else
        stream_wait(compute_stream, comm_stream);
    x.record_stream(comm_stream);
    return {slot.combined_x.narrow(0, 0, num_tokens), event};
#elif defined(PROBEEP_MUSA_BUILD)
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    EP_HOST_ASSERT(moonep::kNumServers == 1);
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(x) and x.is_contiguous() and
                   x.scalar_type() == torch::kBFloat16 and
                   x.dim() == 2 and x.size(1) == moonep::kHidden);
    EP_HOST_ASSERT(x.size(0) >= moonep::kNumServers * handle.num_tokens() *
                                      moonep::kTopK +
                                  (moonep::kTokenPadding - 1) *
                                      moonep::kExecutionSlots);
    EP_HOST_ASSERT(config.num_sms == moonep::kNumSms);

    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    auto& slot = balanced_runtime->storage(handle);
    const int num_tokens = handle.num_tokens();
    const int hidden_int4 = static_cast<int>(
            moonep::kHidden * x.element_size() / sizeof(int4));
    auto& transport_y = balanced_runtime->transport_y();
    // The runtime owns both accumulation targets because every combine is
    // serialized on comm_stream. Reusing them removes the per-iteration
    // allocator path and keeps the whole combine chain on one stream.
    auto& combined_acc = balanced_runtime->combined_acc();
    auto& local_combined_acc = balanced_runtime->local_combined_acc();
    if (moonep::kMusaDirectCombine)
        intranode::barrier(barrier_signal_ptrs_gpu, rank, num_ranks, comm_stream);
    const auto acc_element_size = moonep::kMusaDirectCombine
            ? sizeof(nv_bfloat16) : sizeof(float);
    CUDA_CHECK(cudaMemsetAsync(
            combined_acc.data_ptr(), 0,
            static_cast<std::size_t>(num_tokens) * moonep::kHidden *
                    acc_element_size,
            comm_stream));
    CUDA_CHECK(cudaMemsetAsync(
            local_combined_acc.data_ptr(), 0,
            static_cast<std::size_t>(num_tokens) * moonep::kHidden *
                    acc_element_size,
            comm_stream));
    internode::launch_precombine_bf16(
            transport_y.data_ptr(), x.data_ptr(),
            slot.exec_weights.data_ptr<float>(),
            slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(), moonep::kHidden,
            num_tokens * moonep::kWorldSize, comm_stream);

    const int num_channels = config.num_sms / 2;
    if (!moonep::kMusaDirectCombine) {
        const int num_memset_int = num_channels * num_ranks * 4;
        CUDA_CHECK(cudaMemsetAsync(
                static_cast<int*>(buffer_ptrs[nvl_rank]) + num_ranks * num_ranks,
                0, num_memset_int * static_cast<int>(sizeof(int)), comm_stream));
    }
    // Every destination must finish clearing its target before a peer writes.
    intranode::barrier(barrier_signal_ptrs_gpu, rank, num_ranks, comm_stream);

    internode::balance_route_combine(
            combined_acc.data_ptr(), local_combined_acc.data_ptr(),
            transport_y.data_ptr(),
            reinterpret_cast<int*>(slot.recv_src_meta.data_ptr()),
            slot.recv_count.data_ptr<int>(), num_tokens, hidden_int4,
            buffer_ptrs_gpu, rank, num_ranks, comm_stream, config.num_sms,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens,
            moonep::kMusaDirectCombine ?
                    num_nvl_bytes + moonep::kMusaCombineAccOffset : 0);
    if (moonep::kMusaDirectCombine)
        intranode::barrier(barrier_signal_ptrs_gpu, rank, num_ranks, comm_stream);
    if (moonep::kMusaDirectCombine) {
        internode::launch_finalize_combine_bf16_direct(
                combined_acc.data_ptr(),
                local_combined_acc.data_ptr(),
                slot.combined_x.data_ptr(), num_tokens, moonep::kHidden,
                comm_stream);
    } else {
        internode::launch_finalize_combine_bf16(
                combined_acc.data_ptr<float>(),
                local_combined_acc.data_ptr<float>(),
                slot.combined_x.data_ptr(), num_tokens, moonep::kHidden,
                comm_stream);
    }

    handle.finish(comm_stream, not release_after_combine);
    std::optional<EventHandle> event;
    if (async)
        event = EventHandle(comm_stream);
    else
        stream_wait(compute_stream, comm_stream);
    x.record_stream(comm_stream);
    return {slot.combined_x.narrow(0, 0, num_tokens), event};
#else
    EP_HOST_ASSERT(false and "balanced internode combine requires NVSHMEM");
    return {};
#endif
}

std::tuple<torch::Tensor, std::optional<EventHandle>>
Buffer::balanced_dispatch_backward(
        const torch::Tensor& grad_out,
        const moonep::BalancedHandle& handle,
        const Config& config,
        std::optional<EventHandle>& previous_event,
        bool async) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(grad_out) and grad_out.is_contiguous() and
                   grad_out.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(grad_out.dim() == 2 and
                   grad_out.size(0) == handle.num_tokens() and
                   grad_out.size(1) == moonep::kHidden);
    EP_HOST_ASSERT(config.num_sms == moonep::kNumSms);

    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    auto& slot = balanced_runtime->storage(handle);
    const int num_tokens = handle.num_tokens();
    const int nvs = moonep::kNumServers * num_tokens * moonep::kTopK +
                    (moonep::kTokenPadding - 1) *
                            moonep::kExecutionSlots;
    const int hidden_int4 = static_cast<int>(
            moonep::kHidden * sizeof(nv_bfloat16) / sizeof(int4));
    internode::balanced_cached_dispatch(
            slot.exec_y.data_ptr(), grad_out.data_ptr(),
            slot.route_dst.data_ptr<int>(),
            slot.rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.gbl_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_gbl_rank_prefix_sum.data_ptr<int>(),
            slot.is_token_in_rank.data_ptr<bool>(), num_tokens, hidden_int4,
            nvs, rdma_buffer_ptr,
            config.num_max_rdma_chunked_send_tokens,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens,
            barrier_signal_ptrs_gpu, rank, comm_stream,
            moonep::kNumChannels,
            config.get_rdma_buffer_size_hint(
                    moonep::kHidden * sizeof(nv_bfloat16), num_ranks),
            num_nvl_bytes);
    internode::launch_bf16_route_weight_scale(
            slot.exec_y.data_ptr(), slot.exec_weights.data_ptr<float>(),
            nvs, moonep::kHidden, comm_stream);

    std::optional<EventHandle> event;
    if (async)
        event = EventHandle(comm_stream);
    else
        stream_wait(compute_stream, comm_stream);
    grad_out.record_stream(comm_stream);
    return {slot.exec_y.narrow(0, 0, nvs), event};
#else
    EP_HOST_ASSERT(false and
                   "balanced backward dispatch requires NVSHMEM");
    return {};
#endif
}

std::tuple<torch::Tensor, std::optional<EventHandle>>
Buffer::balanced_combine_backward(
        const torch::Tensor& exec_grad_x,
        const moonep::BalancedHandle& handle,
        const Config& config,
        std::optional<EventHandle>& previous_event,
        bool async) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(balanced_runtime and balanced_runtime->is_configured());
    EP_HOST_ASSERT(PROBEEP_DEVICE_IS_ACCELERATOR(exec_grad_x) and exec_grad_x.is_contiguous() and
                   exec_grad_x.scalar_type() == torch::kBFloat16 and
                   exec_grad_x.dim() == 2 and
                   exec_grad_x.size(1) == moonep::kHidden);
    EP_HOST_ASSERT(config.num_sms == moonep::kNumSms);

    const auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (previous_event.has_value())
        stream_wait(comm_stream, previous_event.value());
    else
        stream_wait(comm_stream, compute_stream);

    auto& slot = balanced_runtime->storage(handle);
    const int num_tokens = handle.num_tokens();
    const int nvs = moonep::kNumServers * num_tokens * moonep::kTopK +
                    (moonep::kTokenPadding - 1) *
                            moonep::kExecutionSlots;
    EP_HOST_ASSERT(exec_grad_x.size(0) >= nvs);
    const int hidden_int4 = static_cast<int>(
            moonep::kHidden * sizeof(nv_bfloat16) / sizeof(int4));
    auto& transport_y = balanced_runtime->transport_y();
    internode::launch_precombine_bf16(
            transport_y.data_ptr(), exec_grad_x.data_ptr(), nullptr,
            slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(), moonep::kHidden,
            num_tokens * moonep::kWorldSize, comm_stream);
    internode::cached_notify(
            hidden_int4, 0, 0, moonep::kTopK, num_ranks,
            moonep::kNumChannels, num_tokens,
            slot.send_rdma_head.data_ptr<int>(),
            slot.recv_rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.send_nvl_head.data_ptr<int>(), rdma_buffer_ptr,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_recv_tokens,
            barrier_signal_ptrs_gpu, rank, comm_stream,
            config.get_rdma_buffer_size_hint(
                    moonep::kHidden * sizeof(nv_bfloat16), num_ranks),
            num_nvl_bytes, false, false);
    internode::balanced_combine(
            slot.combined_x.data_ptr(),
            slot.is_token_in_rank.data_ptr<bool>(), transport_y.data_ptr(),
            nullptr, slot.recv_route_rows.data_ptr<int>(),
            slot.recv_count.data_ptr<int>(),
            slot.send_rdma_head.data_ptr<int>(),
            slot.send_nvl_head.data_ptr<int>(),
            slot.recv_src_meta.data_ptr(),
            slot.recv_rdma_channel_prefix_matrix.data_ptr<int>(),
            slot.recv_rdma_rank_prefix_sum.data_ptr<int>(),
            slot.recv_gbl_channel_prefix_matrix.data_ptr<int>(),
            num_tokens, moonep::kHidden, nvs, rdma_buffer_ptr,
            config.num_max_rdma_chunked_send_tokens,
            config.num_max_rdma_chunked_recv_tokens, buffer_ptrs_gpu,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens, rank, comm_stream,
            moonep::kNumChannels);

    std::optional<EventHandle> event;
    if (async)
        event = EventHandle(comm_stream);
    else
        stream_wait(compute_stream, comm_stream);
    exec_grad_x.record_stream(comm_stream);
    return {slot.combined_x.narrow(0, 0, num_tokens), event};
#else
    EP_HOST_ASSERT(false and "balanced backward combine requires NVSHMEM");
    return {};
#endif
}

Buffer::Buffer(int rank, int num_ranks, int64_t num_nvl_bytes,
               int64_t num_rdma_bytes, bool low_latency_mode,
               bool explicitly_destroy, bool balanced_mode):
        rank(rank), num_ranks(num_ranks),
        num_nvl_bytes(num_nvl_bytes), num_rdma_bytes(num_rdma_bytes),
        low_latency_mode(low_latency_mode),
        balanced_mode(balanced_mode),
        explicitly_destroy(explicitly_destroy),
        comm_stream(at::cuda::getStreamFromPool(true)) {
    if (balanced_mode)
        balanced_runtime = std::make_unique<moonep::BalancedRuntime>();

    // Metadata memory
    const auto balanced_nvl_tail = balanced_mode ?
#if defined(PROBEEP_MUSA_BUILD)
                    moonep::kMusaCombineAccTailBytes : 0;
#else
            moonep::kIpcPlanReserveBytes +
                    moonep::kExpertPoolInferenceBytes : 0;
#endif
    const auto balanced_rdma_tail = balanced_mode ?
            moonep::kSymmetricRuntimeBytes : 0;
    num_nvl_allocation_bytes = num_nvl_bytes > 0 ?
            num_nvl_bytes + balanced_nvl_tail : 0;
    num_rdma_allocation_bytes = num_rdma_bytes > 0 ?
            num_rdma_bytes + balanced_rdma_tail : 0;
    int64_t barrier_signal_bytes = NUM_MAX_NVL_PEERS * sizeof(int);
    int64_t buffer_ptr_bytes = NUM_MAX_NVL_PEERS * sizeof(void*);
    int64_t barrier_signal_ptr_bytes = NUM_MAX_NVL_PEERS * sizeof(int*);

    // Common checks
    EP_HOST_ASSERT(num_nvl_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0 and (num_nvl_bytes <= std::numeric_limits<int>::max() or num_rdma_bytes == 0));
    EP_HOST_ASSERT(num_rdma_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0 and (low_latency_mode or num_rdma_bytes <= std::numeric_limits<int>::max()));
    EP_HOST_ASSERT(0 <= rank and rank < num_ranks and (num_ranks <= NUM_MAX_NVL_PEERS * NUM_MAX_RDMA_PEERS or low_latency_mode));
    EP_HOST_ASSERT(num_ranks < NUM_MAX_NVL_PEERS or num_ranks % NUM_MAX_NVL_PEERS == 0);
    if (num_rdma_bytes > 0)
#ifdef PROBEEP_MUSA_LOCAL_SYMMETRIC
        // MUSA single-server build: the buffer never issues cross-PE traffic,
        // so the balanced plan ring may reuse this allocation as its
        // symmetric storage even inside a narrow NVLink domain.
        EP_HOST_ASSERT(num_ranks > NUM_MAX_NVL_PEERS or low_latency_mode or
                       moonep::kNumServers == 1);
#else
        EP_HOST_ASSERT(num_ranks > NUM_MAX_NVL_PEERS or low_latency_mode);
#endif

    // Get ranks
    CUDA_CHECK(cudaGetDevice(&device_id));
    rdma_rank = rank / NUM_MAX_NVL_PEERS, nvl_rank = rank % NUM_MAX_NVL_PEERS;
    num_rdma_ranks = std::max(1, num_ranks / NUM_MAX_NVL_PEERS), num_nvl_ranks = std::min(num_ranks, NUM_MAX_NVL_PEERS);
#ifdef DISABLE_NVSHMEM
    EP_HOST_ASSERT(num_rdma_ranks == 1 and not low_latency_mode and "NVSHMEM is disabled during compilation");
#endif

    // Get device info
    cudaDeviceProp device_prop = {};
    CUDA_CHECK(cudaGetDeviceProperties(&device_prop, device_id));
    num_device_sms = device_prop.multiProcessorCount;

    if (num_nvl_bytes > 0) {
        // Local IPC: alloc local memory and set local IPC handles
        CUDA_CHECK(cudaMalloc(&buffer_ptrs[nvl_rank], num_nvl_allocation_bytes + barrier_signal_bytes + buffer_ptr_bytes + barrier_signal_ptr_bytes));
        CUDA_CHECK(cudaIpcGetMemHandle(&ipc_handles[nvl_rank], buffer_ptrs[nvl_rank]));
        buffer_ptrs_gpu = reinterpret_cast<void**>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_allocation_bytes + barrier_signal_bytes);

        // Set barrier signals
        barrier_signal_ptrs[nvl_rank] = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_allocation_bytes);
        barrier_signal_ptrs_gpu = reinterpret_cast<int**>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_allocation_bytes + barrier_signal_bytes + buffer_ptr_bytes);

        // No need to synchronize, will do a full device sync during `sync`
        if (balanced_mode)
            CUDA_CHECK(cudaMemsetAsync(
                    static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_bytes,
                    0, moonep::kIpcPlanReserveBytes, comm_stream));
        CUDA_CHECK(cudaMemsetAsync(barrier_signal_ptrs[nvl_rank], 0, barrier_signal_bytes, comm_stream));
    }

    // Create 32 MiB workspace
    CUDA_CHECK(cudaMalloc(&workspace, NUM_WORKSPACE_BYTES));
    CUDA_CHECK(cudaMemsetAsync(workspace, 0, NUM_WORKSPACE_BYTES, comm_stream));

    // Normal dispatch counters are generation-scoped.  Do not collapse these
    // into one mapped value: an overlapping dispatch may otherwise clear the
    // previous generation's completion marker before its host poll returns.
    const auto counter_slots = static_cast<std::size_t>(kNormalCounterRingSlots);
    CUDA_CHECK(cudaMallocHost(&moe_recv_counter,
                              counter_slots * sizeof(int),
                              cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&moe_recv_counter_mapped, const_cast<int*>(moe_recv_counter), 0));
    for (int slot = 0; slot < kNormalCounterRingSlots; ++slot)
        moe_recv_counter[slot] = -1;

    // MoE expert-level counter
    CUDA_CHECK(cudaMallocHost(&moe_recv_expert_counter,
                              counter_slots * sizeof(int) * NUM_MAX_LOCAL_EXPERTS,
                              cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&moe_recv_expert_counter_mapped, const_cast<int*>(moe_recv_expert_counter), 0));
    for (int slot = 0; slot < kNormalCounterRingSlots; ++slot)
        for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++ i)
            moe_recv_expert_counter[slot * NUM_MAX_LOCAL_EXPERTS + i] = -1;

    // MoE RDMA-level counter
    if (num_rdma_ranks > 0) {
        CUDA_CHECK(cudaMallocHost(&moe_recv_rdma_counter,
                                  counter_slots * sizeof(int),
                                  cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&moe_recv_rdma_counter_mapped, const_cast<int*>(moe_recv_rdma_counter), 0));
        for (int slot = 0; slot < kNormalCounterRingSlots; ++slot)
            moe_recv_rdma_counter[slot] = -1;
    }
}

int Buffer::reserve_normal_counter_slot() {
    EP_HOST_ASSERT(normal_dispatch_generation != UINT64_MAX);
    const auto generation = ++normal_dispatch_generation;
    const int slot = static_cast<int>((generation - 1) % kNormalCounterRingSlots);
    // Only fence the slot being recycled.  The previous data-plane dispatch
    // may still be consuming the transport window even when its mapped
    // counters have already been published to the host.
    if (normal_counter_slot_events[slot] != nullptr)
        normal_counter_slot_events[slot]->synchronize();
    moe_recv_counter[slot] = -1;
    for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++i)
        moe_recv_expert_counter[slot * NUM_MAX_LOCAL_EXPERTS + i] = -1;
    if (moe_recv_rdma_counter != nullptr)
        moe_recv_rdma_counter[slot] = -1;
    return slot;
}

void Buffer::record_normal_counter_slot_event(
        int slot, const at::cuda::CUDAStream& stream) {
    EP_HOST_ASSERT(slot >= 0 and slot < kNormalCounterRingSlots);
    // EventHandle returns this shared pointer to the Python caller.  Never
    // re-record an event object that an older generation may still hold: doing
    // so would silently retarget that handle to the generation currently
    // occupying the recycled slot.  The slot owns the newest fence for
    // reserve-time reclamation; each generation keeps its own immutable event
    // object through the returned handle.
    auto event = std::make_shared<torch::Event>(PROBEEP_DEVICE_TYPE);
    event->record(stream);
    normal_counter_slot_events[slot] = std::move(event);
}

Buffer::~Buffer() noexcept(false) {
    if (not explicitly_destroy) {
        destroy();
    } else if (not destroyed) {
        printf("WARNING: destroy() was not called before DeepEP buffer destruction, which can leak resources.\n");
        fflush(stdout);
    }
}

bool Buffer::is_available() const {
    return available;
}

bool Buffer::is_internode_available() const {
    return is_available() and num_ranks > NUM_MAX_NVL_PEERS;
}

int Buffer::get_num_rdma_ranks() const {
    return num_rdma_ranks;
}

int Buffer::get_rdma_rank() const {
    return rdma_rank;
}

int Buffer::get_root_rdma_rank(bool global) const {
    return global ? nvl_rank : 0;
}

int Buffer::get_local_device_id() const {
    return device_id;
}

pybind11::bytearray Buffer::get_local_ipc_handle() const {
    return {ipc_handles[nvl_rank].reserved, CUDA_IPC_HANDLE_SIZE};
}

pybind11::bytearray Buffer::get_local_nvshmem_unique_id() const {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(rdma_rank == 0 and "Only RDMA rank 0 can get NVSHMEM unique ID");
    auto unique_id = internode::get_unique_id();
    return {reinterpret_cast<const char*>(unique_id.data()), unique_id.size()};
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
#endif
}

torch::Tensor Buffer::get_local_buffer_tensor(const pybind11::object& dtype, int64_t offset, bool use_rdma_buffer) const {
    torch::ScalarType casted_dtype = torch::python::detail::py_object_to_dtype(dtype);
    auto element_bytes = static_cast<int64_t>(elementSize(casted_dtype));
    auto base_ptr = static_cast<uint8_t*>(use_rdma_buffer ? rdma_buffer_ptr : buffer_ptrs[nvl_rank]) + offset;
    auto num_bytes = use_rdma_buffer ? num_rdma_bytes : num_nvl_bytes;
    return torch::from_blob(base_ptr, num_bytes / element_bytes, torch::TensorOptions().dtype(casted_dtype).device(PROBEEP_DEVICE_TYPE_AT));
}

torch::Stream Buffer::get_comm_stream() const {
    return comm_stream;
}

void Buffer::destroy() {
    EP_HOST_ASSERT(not destroyed);

    // Synchronize
    CUDA_CHECK(cudaDeviceSynchronize());
    balanced_runtime.reset();

    if (num_nvl_bytes > 0) {
        // Barrier
        intranode::barrier(barrier_signal_ptrs_gpu, nvl_rank, num_nvl_ranks, comm_stream);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Close remote IPC
        if (is_available()) {
            for (int i = 0; i < num_nvl_ranks; ++ i) if (i != nvl_rank)
                CUDA_CHECK(cudaIpcCloseMemHandle(buffer_ptrs[i]));
        }

        // Free local buffer and error flag
        CUDA_CHECK(cudaFree(buffer_ptrs[nvl_rank]));
    }

    // Free NVSHMEM
#ifndef DISABLE_NVSHMEM
    if (is_available() and num_rdma_bytes > 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
        internode::barrier();
        internode::free(rdma_buffer_ptr);
        internode::finalize();
    }
#endif
#ifdef PROBEEP_MUSA_LOCAL_SYMMETRIC
    // MUSA single-server build: release the locally allocated plan ring.
    if (rdma_buffer_ptr != nullptr) {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(rdma_buffer_ptr));
        rdma_buffer_ptr = nullptr;
    }
#endif

    // Free workspace and MoE counter
    CUDA_CHECK(cudaFree(workspace));
    CUDA_CHECK(cudaFreeHost(const_cast<int*>(moe_recv_counter)));

    // Free chunked mode staffs
    CUDA_CHECK(cudaFreeHost(const_cast<int*>(moe_recv_expert_counter)));
    if (moe_recv_rdma_counter != nullptr)
        CUDA_CHECK(cudaFreeHost(const_cast<int*>(moe_recv_rdma_counter)));

    destroyed = true;
    available = false;
}

void Buffer::sync(const std::vector<int> &device_ids,
                  const std::vector<std::optional<pybind11::bytearray>> &all_gathered_handles,
                  const std::optional<pybind11::bytearray>& root_unique_id_opt) {
    EP_HOST_ASSERT(not is_available());

    // Sync IPC handles
    if (num_nvl_bytes > 0) {
        EP_HOST_ASSERT(num_ranks == device_ids.size());
        EP_HOST_ASSERT(device_ids.size() == all_gathered_handles.size());
        for (int i = 0, offset = rdma_rank * num_nvl_ranks; i < num_nvl_ranks; ++ i) {
            EP_HOST_ASSERT(all_gathered_handles[offset + i].has_value());
            auto handle_str = std::string(all_gathered_handles[offset + i].value());
            EP_HOST_ASSERT(handle_str.size() == CUDA_IPC_HANDLE_SIZE);
            if (offset + i != rank) {
                std::memcpy(ipc_handles[i].reserved, handle_str.c_str(), CUDA_IPC_HANDLE_SIZE);
                CUDA_CHECK(cudaIpcOpenMemHandle(&buffer_ptrs[i], ipc_handles[i], cudaIpcMemLazyEnablePeerAccess));
                barrier_signal_ptrs[i] = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs[i]) + num_nvl_allocation_bytes);
            } else {
                EP_HOST_ASSERT(std::memcmp(ipc_handles[i].reserved, handle_str.c_str(), CUDA_IPC_HANDLE_SIZE) == 0);
            }
        }

        // Copy all buffer and barrier signal pointers to GPU
        CUDA_CHECK(cudaMemcpy(buffer_ptrs_gpu, buffer_ptrs, sizeof(void*) * NUM_MAX_NVL_PEERS, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(barrier_signal_ptrs_gpu, barrier_signal_ptrs, sizeof(int*) * NUM_MAX_NVL_PEERS, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Sync NVSHMEM handles and allocate memory
#ifndef DISABLE_NVSHMEM
    if (num_rdma_bytes > 0) {
        // Initialize NVSHMEM
        EP_HOST_ASSERT(root_unique_id_opt.has_value());
        std::vector<uint8_t> root_unique_id(root_unique_id_opt->size());
        auto root_unique_id_str = root_unique_id_opt->cast<std::string>();
        std::memcpy(root_unique_id.data(), root_unique_id_str.c_str(), root_unique_id_opt->size());
        auto nvshmem_rank = low_latency_mode ? rank : rdma_rank;
        auto num_nvshmem_ranks = low_latency_mode ? num_ranks : num_rdma_ranks;
        EP_HOST_ASSERT(nvshmem_rank == internode::init(root_unique_id, nvshmem_rank, num_nvshmem_ranks, low_latency_mode));
        internode::barrier();

        // Allocate
        rdma_buffer_ptr = internode::alloc(num_rdma_allocation_bytes, NUM_BUFFER_ALIGNMENT_BYTES);

        // Clean buffer (mainly for low-latency mode)
        CUDA_CHECK(cudaMemset(rdma_buffer_ptr, 0, num_rdma_allocation_bytes));

        // Barrier
        internode::barrier();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
#endif

#ifdef PROBEEP_MUSA_LOCAL_SYMMETRIC
    // MUSA single-server build: no NVSHMEM process group is created, so the
    // plan ring that the balanced path treats as symmetric storage is backed
    // by a local allocation of the same size and offset layout.
    if (num_rdma_bytes > 0 and rdma_buffer_ptr == nullptr) {
        CUDA_CHECK(cudaMalloc(&rdma_buffer_ptr, num_rdma_allocation_bytes));
        CUDA_CHECK(cudaMemsetAsync(rdma_buffer_ptr, 0, num_rdma_allocation_bytes,
                                   comm_stream));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
#endif

    // Ready to use
    available = true;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
Buffer::get_dispatch_layout(const torch::Tensor& topk_idx, int num_experts,
                            std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
    EP_HOST_ASSERT(topk_idx.dim() == 2);
    EP_HOST_ASSERT(topk_idx.is_contiguous());
    EP_HOST_ASSERT(num_experts > 0);

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        at::cuda::setCurrentCUDAStream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    auto num_tokens = static_cast<int>(topk_idx.size(0)), num_topk = static_cast<int>(topk_idx.size(1));
    auto num_tokens_per_rank = torch::empty({num_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
    auto num_tokens_per_rdma_rank = std::optional<torch::Tensor>();
    auto num_tokens_per_expert = torch::empty({num_experts}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
    auto is_token_in_rank = torch::empty({num_tokens, num_ranks}, dtype(torch::kBool).device(PROBEEP_DEVICE_TYPE));
    if (is_internode_available())
        num_tokens_per_rdma_rank = torch::empty({num_rdma_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));

    layout::get_dispatch_layout(topk_idx.data_ptr<int64_t>(),
                                num_tokens_per_rank.data_ptr<int>(),
                                num_tokens_per_rdma_rank.has_value() ? num_tokens_per_rdma_rank.value().data_ptr<int>() : nullptr,
                                num_tokens_per_expert.data_ptr<int>(),
                                is_token_in_rank.data_ptr<bool>(),
                                num_tokens, num_topk, num_ranks, num_experts,
                                comm_stream);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto& t: {topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto& to: {num_tokens_per_rdma_rank}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        at::cuda::setCurrentCUDAStream(compute_stream);

    return {num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
Buffer::intranode_dispatch(const torch::Tensor& x, const std::optional<torch::Tensor>& x_scales,
                           const std::optional<torch::Tensor>& topk_idx, const std::optional<torch::Tensor>& topk_weights,
                           const std::optional<torch::Tensor>& num_tokens_per_rank, const torch::Tensor& is_token_in_rank, const std::optional<torch::Tensor>& num_tokens_per_expert,
                           int cached_num_recv_tokens, const std::optional<torch::Tensor>& cached_rank_prefix_matrix, const std::optional<torch::Tensor>& cached_channel_prefix_matrix,
                           int expert_alignment, int num_worst_tokens, const Config& config,
                           std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
    bool cached_mode = cached_rank_prefix_matrix.has_value();
    const int counter_slot = cached_mode ? -1 : reserve_normal_counter_slot();
    int* recv_counter_mapped = cached_mode ? nullptr :
            moe_recv_counter_mapped + counter_slot;
    int* recv_expert_counter_mapped = cached_mode ? nullptr :
            moe_recv_expert_counter_mapped +
            counter_slot * NUM_MAX_LOCAL_EXPERTS;
    volatile int* recv_counter = cached_mode ? nullptr :
            moe_recv_counter + counter_slot;
    volatile int* recv_expert_counter = cached_mode ? nullptr :
            moe_recv_expert_counter + counter_slot * NUM_MAX_LOCAL_EXPERTS;

    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rank_prefix_matrix.has_value());
        EP_HOST_ASSERT(cached_channel_prefix_matrix.has_value());
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank.has_value());
        EP_HOST_ASSERT(num_tokens_per_expert.has_value());
    }

    // Type checks
    EP_HOST_ASSERT(is_token_in_rank.scalar_type() == torch::kBool);
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rank_prefix_matrix->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_channel_prefix_matrix->scalar_type() == torch::kInt32);
    } else {
        EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == torch::kInt32);
    }

    // Shape and contiguous checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
    EP_HOST_ASSERT(is_token_in_rank.dim() == 2 and is_token_in_rank.is_contiguous());
    EP_HOST_ASSERT(is_token_in_rank.size(0) == x.size(0) and is_token_in_rank.size(1) == num_ranks);
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rank_prefix_matrix->dim() == 2 and cached_rank_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_rank_prefix_matrix->size(0) == num_ranks and cached_rank_prefix_matrix->size(1) == num_ranks);
        EP_HOST_ASSERT(cached_channel_prefix_matrix->dim() == 2 and cached_channel_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_channel_prefix_matrix->size(0) == num_ranks and cached_channel_prefix_matrix->size(1) == num_channels);
    } else {
        EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
        EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);
    }

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
    auto num_experts = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0)), num_local_experts = num_experts / num_ranks;

    // Top-k checks
    int num_topk = 0;
    int64_t* topk_idx_ptr = nullptr;
    float* topk_weights_ptr = nullptr;
    EP_HOST_ASSERT(topk_idx.has_value() == topk_weights.has_value());
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(num_tokens == topk_idx->size(0) and num_tokens == topk_weights->size(0));
        EP_HOST_ASSERT(num_topk == topk_weights->size(1));
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        topk_idx_ptr = topk_idx->data_ptr<int64_t>();
        topk_weights_ptr = topk_weights->data_ptr<float>();
    }

    // FP8 scales checks
    float* x_scales_ptr = nullptr;
    int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == torch::kFloat32 or x_scales->scalar_type() == torch::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr = static_cast<float*>(x_scales->data_ptr());
        scale_token_stride = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        at::cuda::setCurrentCUDAStream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    // Create handles (only return for non-cached mode)
    int num_recv_tokens = -1;
    auto rank_prefix_matrix = torch::Tensor();
    auto channel_prefix_matrix = torch::Tensor();
    std::vector<int> num_recv_tokens_per_expert_list;

    // Barrier or send sizes
    // To clean: channel start/end offset, head and tail
    int num_memset_int = num_channels * num_ranks * 4;
    if (cached_mode) {
        num_recv_tokens = cached_num_recv_tokens;
        rank_prefix_matrix = cached_rank_prefix_matrix.value();
        channel_prefix_matrix = cached_channel_prefix_matrix.value();

        // Copy rank prefix matrix and clean flags
        intranode::cached_notify_dispatch(rank_prefix_matrix.data_ptr<int>(), num_memset_int,
                                          buffer_ptrs_gpu, barrier_signal_ptrs_gpu, rank, num_ranks,
                                          comm_stream);
    } else {
        rank_prefix_matrix = torch::empty({num_ranks, num_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));

        // Send sizes
        // Meta information:
        //  - Size prefix by ranks, shaped as `[num_ranks, num_ranks]`
        //  - Size prefix by experts (not used later), shaped as `[num_ranks, num_local_experts]`
        // NOTES: no more token dropping in this version
        EP_HOST_ASSERT(num_ranks * (num_ranks + num_local_experts) * sizeof(int) <= num_nvl_bytes);
        intranode::notify_dispatch(num_tokens_per_rank->data_ptr<int>(), recv_counter_mapped, num_ranks,
                                   num_tokens_per_expert->data_ptr<int>(), recv_expert_counter_mapped, num_experts,
                                   num_tokens, is_token_in_rank.data_ptr<bool>(), channel_prefix_matrix.data_ptr<int>(),
                                   rank_prefix_matrix.data_ptr<int>(),
                                   num_memset_int, expert_alignment,
                                   buffer_ptrs_gpu, barrier_signal_ptrs_gpu, rank,
                                   comm_stream, num_channels);

        if (num_worst_tokens > 0) {
            // No CPU sync, just allocate the worst case
            num_recv_tokens = num_worst_tokens;

            // Must be forward with top-k stuffs
            EP_HOST_ASSERT(topk_idx.has_value());
            EP_HOST_ASSERT(topk_weights.has_value());
        } else {
            // Synchronize total received tokens and tokens per expert
            auto start_time = std::chrono::high_resolution_clock::now();
            while (true) {
                // Read total count
                num_recv_tokens = static_cast<int>(*recv_counter);

                // Read per-expert count
                bool ready = (num_recv_tokens >= 0);
                for (int i = 0; i < num_local_experts and ready; ++i)
                    ready &= recv_expert_counter[i] >= 0;

                if (ready)
                    break;

                // Timeout check
                if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_time).count() > NUM_CPU_TIMEOUT_SECS)
                    throw std::runtime_error("DeepEP error: CPU recv timeout");
            }
            num_recv_tokens_per_expert_list = std::vector<int>(recv_expert_counter,
                                                               recv_expert_counter + num_local_experts);
        }
    }

    // Allocate new tensors
    auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
    auto recv_src_idx = torch::empty({num_recv_tokens}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
    auto recv_topk_idx = std::optional<torch::Tensor>(), recv_topk_weights = std::optional<torch::Tensor>(), recv_x_scales = std::optional<torch::Tensor>();
    auto recv_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
    auto send_head = torch::empty({num_tokens, num_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));

    // Assign pointers
    int64_t* recv_topk_idx_ptr = nullptr;
    float* recv_topk_weights_ptr = nullptr;
    float* recv_x_scales_ptr = nullptr;
    if (topk_idx.has_value()) {
        recv_topk_idx = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
        recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
        recv_topk_idx_ptr = recv_topk_idx->data_ptr<int64_t>();
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    }
    if (x_scales.has_value()) {
        recv_x_scales = x_scales->dim() == 1 ?
                        torch::empty({num_recv_tokens}, x_scales->options()) :
                        torch::empty({num_recv_tokens, num_scales}, x_scales->options());
        recv_x_scales_ptr = static_cast<float*>(recv_x_scales->data_ptr());
    }

    // Dispatch
    EP_HOST_ASSERT(num_ranks * num_ranks * sizeof(int) +                                                                    // Size prefix matrix
                   num_channels * num_ranks * sizeof(int) +                                                                 // Channel start offset
                   num_channels * num_ranks * sizeof(int) +                                                                 // Channel end offset
                   num_channels * num_ranks * sizeof(int) * 2 +                                                             // Queue head and tail
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * hidden * recv_x.element_size() +     // Data buffer
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * sizeof(int) +                        // Source index buffer
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * num_topk * sizeof(int64_t) +         // Top-k index buffer
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * num_topk * sizeof(float) +           // Top-k weight buffer
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * sizeof(float) * num_scales           // FP8 scale buffer
                   <= num_nvl_bytes);
    intranode::dispatch(recv_x.data_ptr(), recv_x_scales_ptr, recv_src_idx.data_ptr<int>(), recv_topk_idx_ptr, recv_topk_weights_ptr, recv_channel_prefix_matrix.data_ptr<int>(),
                        send_head.data_ptr<int>(),
                        x.data_ptr(), x_scales_ptr, topk_idx_ptr, topk_weights_ptr,
                        is_token_in_rank.data_ptr<bool>(), channel_prefix_matrix.data_ptr<int>(),
                        num_tokens, num_worst_tokens, static_cast<int>(hidden * recv_x.element_size() / sizeof(int4)),
                        num_topk, num_experts, num_scales,
                        scale_token_stride, scale_hidden_stride,
                        buffer_ptrs_gpu, rank, num_ranks, comm_stream, config.num_sms,
                        config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens);

    if (not cached_mode)
        record_normal_counter_slot_event(counter_slot, comm_stream);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = cached_mode
                ? EventHandle(comm_stream)
                : EventHandle(normal_counter_slot_events[counter_slot]);
        for (auto& t: {x, is_token_in_rank, rank_prefix_matrix, channel_prefix_matrix, recv_x, recv_src_idx, recv_channel_prefix_matrix, send_head}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto& to: {x_scales, topk_idx, topk_weights, num_tokens_per_rank, num_tokens_per_expert, cached_channel_prefix_matrix, cached_rank_prefix_matrix, recv_topk_idx, recv_topk_weights, recv_x_scales}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        at::cuda::setCurrentCUDAStream(compute_stream);

    // Return values
    return {recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head, event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::intranode_combine(const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
                          const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
                          const torch::Tensor& src_idx, const torch::Tensor& rank_prefix_matrix, const torch::Tensor& channel_prefix_matrix,
                          const torch::Tensor& send_head, const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT(src_idx.dim() == 1 and src_idx.is_contiguous() and src_idx.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(send_head.dim() == 2 and send_head.is_contiguous() and send_head.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(rank_prefix_matrix.dim() == 2 and rank_prefix_matrix.is_contiguous() and rank_prefix_matrix.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(channel_prefix_matrix.dim() == 2 and channel_prefix_matrix.is_contiguous() and channel_prefix_matrix.scalar_type() == torch::kInt32);

    // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    int num_channels = config.num_sms / 2;

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
    auto num_recv_tokens = static_cast<int>(send_head.size(0));
    EP_HOST_ASSERT(src_idx.size(0) == num_tokens);
    EP_HOST_ASSERT(send_head.size(1) == num_ranks);
    EP_HOST_ASSERT(rank_prefix_matrix.size(0) == num_ranks and rank_prefix_matrix.size(1) == num_ranks);
    EP_HOST_ASSERT(channel_prefix_matrix.size(0) == num_ranks and channel_prefix_matrix.size(1) == num_channels);
    EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4) == 0);

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        at::cuda::setCurrentCUDAStream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    int num_topk = 0;
    auto recv_topk_weights = std::optional<torch::Tensor>();
    float* topk_weights_ptr = nullptr;
    float* recv_topk_weights_ptr = nullptr;
    if (topk_weights.has_value()) {
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(topk_weights->size(0) == num_tokens);
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        num_topk = static_cast<int>(topk_weights->size(1));
        topk_weights_ptr = topk_weights->data_ptr<float>();
        recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    }

    // Launch barrier and reset queue head and tail
    EP_HOST_ASSERT(num_channels * num_ranks * sizeof(int) * 2 <= num_nvl_bytes);
    intranode::cached_notify_combine(buffer_ptrs_gpu, send_head.data_ptr<int>(),
                                     num_channels, num_recv_tokens, num_channels * num_ranks * 2,
                                     barrier_signal_ptrs_gpu, rank, num_ranks,
                                     comm_stream);

    // Assign bias pointers
    auto bias_opts = std::vector<std::optional<torch::Tensor>>({bias_0, bias_1});
    void* bias_ptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++ i) if (bias_opts[i].has_value()) {
        auto bias = bias_opts[i].value();
        EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
        EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
        EP_HOST_ASSERT(bias.size(0) == num_recv_tokens and bias.size(1) == hidden);
        bias_ptrs[i] = bias.data_ptr();
    }

    // Combine data
    auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
    EP_HOST_ASSERT(num_channels * num_ranks * sizeof(int) * 2 +                                                      // Queue head and tail
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * hidden * x.element_size() +    // Data buffer
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * sizeof(int) +                  // Source index buffer
                   num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens * num_topk * sizeof(float)       // Top-k weight buffer
                   <= num_nvl_bytes);
    intranode::combine(at::cuda::ScalarTypeToCudaDataType(x.scalar_type()),
                       recv_x.data_ptr(), recv_topk_weights_ptr,
                       x.data_ptr(), topk_weights_ptr, bias_ptrs[0], bias_ptrs[1],
                       src_idx.data_ptr<int>(), rank_prefix_matrix.data_ptr<int>(), channel_prefix_matrix.data_ptr<int>(),
                       send_head.data_ptr<int>(), num_tokens, num_recv_tokens, hidden, num_topk,
                       buffer_ptrs_gpu, rank, num_ranks,
                       comm_stream, config.num_sms,
                       config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto& t: {x, src_idx, send_head, rank_prefix_matrix, channel_prefix_matrix, recv_x}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto& to: {topk_weights, recv_topk_weights, bias_0, bias_1}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        at::cuda::setCurrentCUDAStream(compute_stream);

    return {recv_x, recv_topk_weights, event};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::internode_dispatch(const torch::Tensor& x, const std::optional<torch::Tensor>& x_scales,
                           const std::optional<torch::Tensor>& topk_idx, const std::optional<torch::Tensor>& topk_weights,
                           const std::optional<torch::Tensor>& num_tokens_per_rank, const std::optional<torch::Tensor>& num_tokens_per_rdma_rank,
                           const torch::Tensor& is_token_in_rank, const std::optional<torch::Tensor>& num_tokens_per_expert,
                           int cached_num_recv_tokens, int cached_num_rdma_recv_tokens,
                           const std::optional<torch::Tensor>& cached_rdma_channel_prefix_matrix, const std::optional<torch::Tensor>& cached_recv_rdma_rank_prefix_sum,
                           const std::optional<torch::Tensor>& cached_gbl_channel_prefix_matrix, const std::optional<torch::Tensor>& cached_recv_gbl_rank_prefix_sum,
                           int expert_alignment, const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
#ifndef DISABLE_NVSHMEM
    // In dispatch, CPU will busy-wait until GPU receive tensor size metadata from other ranks, which can be quite long.
    // If users of DeepEP need to execute other Python code on other threads, such as KV transfer, their code will get stuck due to GIL
    // unless we release GIL here.
    pybind11::gil_scoped_release release;

    const int num_channels = config.num_sms / 2;
    EP_HOST_ASSERT(config.num_sms % 2 == 0);
    EP_HOST_ASSERT(0 < get_num_rdma_ranks() and get_num_rdma_ranks() <= NUM_MAX_RDMA_PEERS);

    bool cached_mode = cached_rdma_channel_prefix_matrix.has_value();
    const int counter_slot = cached_mode ? -1 : reserve_normal_counter_slot();
    int* recv_counter_mapped = cached_mode ? nullptr :
            moe_recv_counter_mapped + counter_slot;
    int* recv_expert_counter_mapped = cached_mode ? nullptr :
            moe_recv_expert_counter_mapped +
            counter_slot * NUM_MAX_LOCAL_EXPERTS;
    int* recv_rdma_counter_mapped = cached_mode ? nullptr :
            moe_recv_rdma_counter_mapped + counter_slot;
    volatile int* recv_counter = cached_mode ? nullptr :
            moe_recv_counter + counter_slot;
    volatile int* recv_expert_counter = cached_mode ? nullptr :
            moe_recv_expert_counter + counter_slot * NUM_MAX_LOCAL_EXPERTS;
    volatile int* recv_rdma_counter = cached_mode ? nullptr :
            moe_recv_rdma_counter + counter_slot;
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix.has_value());
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum.has_value());
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix.has_value());
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum.has_value());
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank.has_value());
        EP_HOST_ASSERT(num_tokens_per_rdma_rank.has_value());
        EP_HOST_ASSERT(num_tokens_per_expert.has_value());
    }

    // Type checks
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->scalar_type() == torch::kInt32);
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(num_tokens_per_rdma_rank->scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == torch::kInt32);
    }

    // Shape and contiguous checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
    if (cached_mode) {
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->dim() == 2 and cached_rdma_channel_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->size(0) == num_rdma_ranks and cached_rdma_channel_prefix_matrix->size(1) == num_channels);
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->dim() == 1 and cached_recv_rdma_rank_prefix_sum->is_contiguous());
        EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->size(0) == num_rdma_ranks);
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->dim() == 2 and cached_gbl_channel_prefix_matrix->is_contiguous());
        EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->size(0) == num_ranks and cached_gbl_channel_prefix_matrix->size(1) == num_channels);
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->dim() == 1 and cached_recv_gbl_rank_prefix_sum->is_contiguous());
        EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->size(0) == num_ranks);
    } else {
        EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_rdma_rank->dim() == 1 and num_tokens_per_rdma_rank->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
        EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);
        EP_HOST_ASSERT(num_tokens_per_rdma_rank->size(0) == num_rdma_ranks);
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
        EP_HOST_ASSERT(num_tokens_per_expert->size(0) / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
    }

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1)), hidden_int4 = static_cast<int>(x.size(1) * x.element_size() / sizeof(int4));
    auto num_experts = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0)), num_local_experts = num_experts / num_ranks;

    // Top-k checks
    int num_topk = 0;
    int64_t* topk_idx_ptr = nullptr;
    float* topk_weights_ptr = nullptr;
    EP_HOST_ASSERT(topk_idx.has_value() == topk_weights.has_value());
    if (topk_idx.has_value()) {
        num_topk = static_cast<int>(topk_idx->size(1));
        EP_HOST_ASSERT(num_experts > 0);
        EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(num_tokens == topk_idx->size(0) and num_tokens == topk_weights->size(0));
        EP_HOST_ASSERT(num_topk == topk_weights->size(1));
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        topk_idx_ptr = topk_idx->data_ptr<int64_t>();
        topk_weights_ptr = topk_weights->data_ptr<float>();
    }

    // FP8 scales checks
    float* x_scales_ptr = nullptr;
    int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
    if (x_scales.has_value()) {
        EP_HOST_ASSERT(x.element_size() == 1);
        EP_HOST_ASSERT(x_scales->scalar_type() == torch::kFloat32 or x_scales->scalar_type() == torch::kInt);
        EP_HOST_ASSERT(x_scales->dim() == 2);
        EP_HOST_ASSERT(x_scales->size(0) == num_tokens);
        num_scales = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
        x_scales_ptr = static_cast<float*>(x_scales->data_ptr());
        scale_token_stride = static_cast<int>(x_scales->stride(0));
        scale_hidden_stride = static_cast<int>(x_scales->stride(1));
    }

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        at::cuda::setCurrentCUDAStream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    // Create handles (only return for non-cached mode)
    int num_recv_tokens = -1, num_rdma_recv_tokens = -1;
    auto rdma_channel_prefix_matrix = torch::Tensor();
    auto recv_rdma_rank_prefix_sum = torch::Tensor();
    auto gbl_channel_prefix_matrix = torch::Tensor();
    auto recv_gbl_rank_prefix_sum = torch::Tensor();
    std::vector<int> num_recv_tokens_per_expert_list;

    // Barrier or send sizes
    if (cached_mode) {
        num_recv_tokens = cached_num_recv_tokens;
        num_rdma_recv_tokens = cached_num_rdma_recv_tokens;
        rdma_channel_prefix_matrix = cached_rdma_channel_prefix_matrix.value();
        recv_rdma_rank_prefix_sum = cached_recv_rdma_rank_prefix_sum.value();
        gbl_channel_prefix_matrix = cached_gbl_channel_prefix_matrix.value();
        recv_gbl_rank_prefix_sum = cached_recv_gbl_rank_prefix_sum.value();

        // Just a barrier and clean flags
        internode::cached_notify(hidden_int4, num_scales, num_topk, num_topk,
                                 num_ranks, num_channels, 0, nullptr,
                                 nullptr, nullptr, nullptr,
                                 rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
                                 buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
                                 barrier_signal_ptrs_gpu, rank, comm_stream,
                                 config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
                                 num_nvl_bytes, true, low_latency_mode);
    } else {
        rdma_channel_prefix_matrix = torch::empty({num_rdma_ranks, num_channels}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        recv_rdma_rank_prefix_sum = torch::empty({num_rdma_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        gbl_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        recv_gbl_rank_prefix_sum = torch::empty({num_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));

        // Send sizes
        internode::notify_dispatch(num_tokens_per_rank->data_ptr<int>(), recv_counter_mapped, num_ranks,
                                   num_tokens_per_rdma_rank->data_ptr<int>(), recv_rdma_counter_mapped,
                                   num_tokens_per_expert->data_ptr<int>(), recv_expert_counter_mapped, num_experts,
                                   is_token_in_rank.data_ptr<bool>(), num_tokens, num_channels,
                                   hidden_int4, num_scales, num_topk, expert_alignment,
                                   rdma_channel_prefix_matrix.data_ptr<int>(), recv_rdma_rank_prefix_sum.data_ptr<int>(),
                                   gbl_channel_prefix_matrix.data_ptr<int>(), recv_gbl_rank_prefix_sum.data_ptr<int>(),
                                   rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
                                   buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
                                   barrier_signal_ptrs_gpu, rank, comm_stream,
                                   config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
                                   num_nvl_bytes, low_latency_mode);

        // Synchronize total received tokens and tokens per expert
        auto start_time = std::chrono::high_resolution_clock::now();
        while (true) {
            // Read total count
            num_recv_tokens = static_cast<int>(*recv_counter);
            num_rdma_recv_tokens = static_cast<int>(*recv_rdma_counter);

            // Read per-expert count
            bool ready = (num_recv_tokens >= 0) and (num_rdma_recv_tokens >= 0);
            for (int i = 0; i < num_local_experts and ready; ++ i)
                ready &= recv_expert_counter[i] >= 0;

            if (ready)
                break;

            // Timeout check
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_time).count() > NUM_CPU_TIMEOUT_SECS) {
                printf("Global rank: %d, normal counter slot: %d, num_recv_tokens: %d, num_rdma_recv_tokens: %d\n",
                       rank, counter_slot, num_recv_tokens, num_rdma_recv_tokens);
                for (int i = 0; i < num_local_experts; ++ i)
                    printf("moe_recv_expert_counter[%d]: %d\n", i, recv_expert_counter[i]);
                throw std::runtime_error("DeepEP error: timeout (dispatch CPU)");
            }
        }
        num_recv_tokens_per_expert_list = std::vector<int>(recv_expert_counter,
                                                           recv_expert_counter + num_local_experts);
    }

    // Allocate new tensors
    auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
    auto recv_topk_idx = std::optional<torch::Tensor>(), recv_topk_weights = std::optional<torch::Tensor>(), recv_x_scales = std::optional<torch::Tensor>();
    auto recv_src_meta = std::optional<torch::Tensor>();
    auto recv_rdma_channel_prefix_matrix = std::optional<torch::Tensor>();
    auto recv_gbl_channel_prefix_matrix = std::optional<torch::Tensor>();
    auto send_rdma_head = std::optional<torch::Tensor>();
    auto send_nvl_head = std::optional<torch::Tensor>();
    if (not cached_mode) {
        recv_src_meta = torch::empty({num_recv_tokens, internode::get_source_meta_bytes()}, dtype(torch::kByte).device(PROBEEP_DEVICE_TYPE));
        recv_rdma_channel_prefix_matrix = torch::empty({num_rdma_ranks, num_channels}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        recv_gbl_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        send_rdma_head = torch::empty({num_tokens, num_rdma_ranks}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
        send_nvl_head = torch::empty({num_rdma_recv_tokens, NUM_MAX_NVL_PEERS}, dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
    }

    // Assign pointers
    int64_t* recv_topk_idx_ptr = nullptr;
    float* recv_topk_weights_ptr = nullptr;
    float* recv_x_scales_ptr = nullptr;
    if (topk_idx.has_value()) {
        recv_topk_idx = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
        recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
        recv_topk_idx_ptr = recv_topk_idx->data_ptr<int64_t>();
        recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
    }
    if (x_scales.has_value()) {
        recv_x_scales = x_scales->dim() == 1 ?
                        torch::empty({num_recv_tokens}, x_scales->options()) :
                        torch::empty({num_recv_tokens, num_scales}, x_scales->options());
        recv_x_scales_ptr = static_cast<float*>(recv_x_scales->data_ptr());
    }

    // Launch data dispatch
    // NOTES: the buffer size checks are moved into the `.cu` file
    internode::dispatch(recv_x.data_ptr(), recv_x_scales_ptr, recv_topk_idx_ptr, recv_topk_weights_ptr,
                        cached_mode ? nullptr : recv_src_meta->data_ptr(),
                        x.data_ptr(), x_scales_ptr, topk_idx_ptr, topk_weights_ptr,
                        cached_mode ? nullptr : send_rdma_head->data_ptr<int>(), cached_mode ? nullptr : send_nvl_head->data_ptr<int>(),
                        cached_mode ? nullptr : recv_rdma_channel_prefix_matrix->data_ptr<int>(),
                        cached_mode ? nullptr : recv_gbl_channel_prefix_matrix->data_ptr<int>(),
                        rdma_channel_prefix_matrix.data_ptr<int>(), recv_rdma_rank_prefix_sum.data_ptr<int>(),
                        gbl_channel_prefix_matrix.data_ptr<int>(), recv_gbl_rank_prefix_sum.data_ptr<int>(),
                        is_token_in_rank.data_ptr<bool>(),
                        num_tokens, hidden_int4, num_scales, num_topk, num_experts,
                        scale_token_stride, scale_hidden_stride,
                        rdma_buffer_ptr, config.num_max_rdma_chunked_send_tokens, config.num_max_rdma_chunked_recv_tokens,
                        buffer_ptrs_gpu, config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens,
                        rank, num_ranks, cached_mode,
                        comm_stream, num_channels, low_latency_mode);

    if (not cached_mode)
        record_normal_counter_slot_event(counter_slot, comm_stream);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = cached_mode
                ? EventHandle(comm_stream)
                : EventHandle(normal_counter_slot_events[counter_slot]);
        for (auto& t: {x, is_token_in_rank, recv_x,
                       rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto& to: {x_scales, topk_idx, topk_weights,
                        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert,
                        cached_rdma_channel_prefix_matrix, cached_recv_rdma_rank_prefix_sum,
                        cached_gbl_channel_prefix_matrix, cached_recv_gbl_rank_prefix_sum,
                        recv_topk_idx, recv_topk_weights, recv_x_scales,
                        recv_rdma_channel_prefix_matrix, recv_gbl_channel_prefix_matrix, send_rdma_head, send_nvl_head,
                        recv_src_meta}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        at::cuda::setCurrentCUDAStream(compute_stream);

    // Return values
    return {recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list,
            rdma_channel_prefix_matrix, gbl_channel_prefix_matrix,
            recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
            recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
            recv_src_meta, send_rdma_head, send_nvl_head, event};
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
    return {};
#endif
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
Buffer::internode_combine(const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
                          const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
                          const torch::Tensor& src_meta, const torch::Tensor& is_combined_token_in_rank,
                          const torch::Tensor& rdma_channel_prefix_matrix, const torch::Tensor& rdma_rank_prefix_sum, const torch::Tensor& gbl_channel_prefix_matrix,
                          const torch::Tensor& combined_rdma_head, const torch::Tensor& combined_nvl_head,
                          const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
#ifndef DISABLE_NVSHMEM
    const int num_channels = config.num_sms / 2;
    EP_HOST_ASSERT(config.num_sms % 2 == 0);

    // Shape and contiguous checks
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
    EP_HOST_ASSERT(src_meta.dim() == 2 and src_meta.is_contiguous() and src_meta.scalar_type() == torch::kByte);
    EP_HOST_ASSERT(is_combined_token_in_rank.dim() == 2 and is_combined_token_in_rank.is_contiguous() and is_combined_token_in_rank.scalar_type() == torch::kBool);
    EP_HOST_ASSERT(rdma_channel_prefix_matrix.dim() == 2 and rdma_channel_prefix_matrix.is_contiguous() and rdma_channel_prefix_matrix.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(rdma_rank_prefix_sum.dim() == 1 and rdma_rank_prefix_sum.is_contiguous() and rdma_rank_prefix_sum.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(gbl_channel_prefix_matrix.dim() == 2 and gbl_channel_prefix_matrix.is_contiguous() and gbl_channel_prefix_matrix.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(combined_rdma_head.dim() == 2 and combined_rdma_head.is_contiguous() and combined_rdma_head.scalar_type() == torch::kInt32);
    EP_HOST_ASSERT(combined_nvl_head.dim() == 2 and combined_nvl_head.is_contiguous() and combined_nvl_head.scalar_type() == torch::kInt32);

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1)), hidden_int4 = static_cast<int>(x.size(1) * x.element_size() / sizeof(int4));
    auto num_combined_tokens = static_cast<int>(is_combined_token_in_rank.size(0));
    EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4) == 0);
    EP_HOST_ASSERT(src_meta.size(1) == internode::get_source_meta_bytes());
    EP_HOST_ASSERT(is_combined_token_in_rank.size(1) == num_ranks);
    EP_HOST_ASSERT(rdma_channel_prefix_matrix.size(0) == num_rdma_ranks and rdma_channel_prefix_matrix.size(1) == num_channels);
    EP_HOST_ASSERT(rdma_rank_prefix_sum.size(0) == num_rdma_ranks);
    EP_HOST_ASSERT(gbl_channel_prefix_matrix.size(0) == num_ranks and gbl_channel_prefix_matrix.size(1) == num_channels);
    EP_HOST_ASSERT(combined_rdma_head.dim() == 2 and combined_rdma_head.size(0) == num_combined_tokens and combined_rdma_head.size(1) == num_rdma_ranks);
    EP_HOST_ASSERT(combined_nvl_head.dim() == 2 and combined_nvl_head.size(1) == NUM_MAX_NVL_PEERS);

    // Allocate all tensors on comm stream if set
    // NOTES: do not allocate tensors upfront!
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    if (allocate_on_comm_stream) {
        EP_HOST_ASSERT(previous_event.has_value() and async);
        at::cuda::setCurrentCUDAStream(comm_stream);
    }

    // Wait previous tasks to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else {
        stream_wait(comm_stream, compute_stream);
    }

    // Top-k checks
    int num_topk = 0;
    auto combined_topk_weights = std::optional<torch::Tensor>();
    float* topk_weights_ptr = nullptr;
    float* combined_topk_weights_ptr = nullptr;
    if (topk_weights.has_value()) {
        EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
        EP_HOST_ASSERT(topk_weights->size(0) == num_tokens);
        EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
        num_topk = static_cast<int>(topk_weights->size(1));
        topk_weights_ptr = topk_weights->data_ptr<float>();
        combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
        combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
    }

    // Extra check for avoid-dead-lock design
    EP_HOST_ASSERT(config.num_max_nvl_chunked_recv_tokens % num_rdma_ranks == 0);
    EP_HOST_ASSERT(config.num_max_nvl_chunked_send_tokens <= config.num_max_nvl_chunked_recv_tokens / num_rdma_ranks);

    // Launch barrier and reset queue head and tail
    internode::cached_notify(hidden_int4, 0, 0, num_topk,
                             num_ranks, num_channels,
                             num_combined_tokens, combined_rdma_head.data_ptr<int>(),
                             rdma_channel_prefix_matrix.data_ptr<int>(), rdma_rank_prefix_sum.data_ptr<int>(), combined_nvl_head.data_ptr<int>(),
                             rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
                             buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
                             barrier_signal_ptrs_gpu, rank, comm_stream,
                             config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
                             num_nvl_bytes, false, low_latency_mode);

    // Assign bias pointers
    auto bias_opts = std::vector<std::optional<torch::Tensor>>({bias_0, bias_1});
    void* bias_ptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++ i) if (bias_opts[i].has_value()) {
        auto bias = bias_opts[i].value();
        EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
        EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
        EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
        bias_ptrs[i] = bias.data_ptr();
    }

    // Launch data combine
    auto combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
    internode::combine(at::cuda::ScalarTypeToCudaDataType(x.scalar_type()),
                       combined_x.data_ptr(), combined_topk_weights_ptr,
                       is_combined_token_in_rank.data_ptr<bool>(),
                       x.data_ptr(), topk_weights_ptr, bias_ptrs[0], bias_ptrs[1],
                       combined_rdma_head.data_ptr<int>(), combined_nvl_head.data_ptr<int>(),
                       src_meta.data_ptr(), rdma_channel_prefix_matrix.data_ptr<int>(), rdma_rank_prefix_sum.data_ptr<int>(), gbl_channel_prefix_matrix.data_ptr<int>(),
                       num_tokens, num_combined_tokens, hidden, num_topk,
                       rdma_buffer_ptr, config.num_max_rdma_chunked_send_tokens, config.num_max_rdma_chunked_recv_tokens,
                       buffer_ptrs_gpu, config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens,
                       rank, num_ranks, comm_stream, num_channels, low_latency_mode);

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        event = EventHandle(comm_stream);
        for (auto& t: {x, src_meta,
                       is_combined_token_in_rank, rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix,
                       combined_x, combined_rdma_head, combined_nvl_head}) {
            t.record_stream(comm_stream);
            if (allocate_on_comm_stream)
                t.record_stream(compute_stream);
        }
        for (auto& to: {topk_weights, combined_topk_weights, bias_0, bias_1}) {
            to.has_value() ? to->record_stream(comm_stream) : void();
            if (allocate_on_comm_stream)
                to.has_value() ? to->record_stream(compute_stream) : void();
        }
    } else {
        stream_wait(compute_stream, comm_stream);
    }

    // Switch back compute stream
    if (allocate_on_comm_stream)
        at::cuda::setCurrentCUDAStream(compute_stream);

    // Return values
    return {combined_x, combined_topk_weights, event};
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
    return {};
#endif
}

void Buffer::clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(low_latency_mode);

    auto layout = LowLatencyLayout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    auto clean_meta_0 = layout.buffers[0].clean_meta();
    auto clean_meta_1 = layout.buffers[1].clean_meta();

    auto check_boundary = [=](void* ptr, size_t num_bytes) {
        auto offset = reinterpret_cast<int64_t>(ptr) - reinterpret_cast<int64_t>(rdma_buffer_ptr);
        EP_HOST_ASSERT(0 <= offset and offset + num_bytes <= num_rdma_bytes);
    };
    check_boundary(clean_meta_0.first, clean_meta_0.second * sizeof(int));
    check_boundary(clean_meta_1.first, clean_meta_1.second * sizeof(int));

    internode_ll::clean_low_latency_buffer(clean_meta_0.first, clean_meta_0.second,
                                           clean_meta_1.first, clean_meta_1.second,
                                           at::cuda::getCurrentCUDAStream());
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
#endif
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
Buffer::low_latency_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx,
                             const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                             const std::optional<torch::Tensor>& dispatch_wait_recv_cost_stats,
                             int num_max_dispatch_tokens_per_rank, int num_experts,
                             bool use_fp8, bool round_scale, bool use_ue8m0,
                             bool async, bool return_recv_hook) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(low_latency_mode);

    // Tensor checks
    // By default using `ptp128c` FP8 cast
    EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(1) % sizeof(int4) == 0 and x.size(1) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(x.size(0) == topk_idx.size(0) and x.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(num_experts % num_ranks == 0);

    // Diagnosis tensors
    if (cumulative_local_expert_recv_stats.has_value()) {
        EP_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        EP_HOST_ASSERT(cumulative_local_expert_recv_stats->dim() == 1 and cumulative_local_expert_recv_stats->is_contiguous());
        EP_HOST_ASSERT(cumulative_local_expert_recv_stats->size(0) == num_experts / num_ranks);
    }
    if (dispatch_wait_recv_cost_stats.has_value()) {
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->dim() == 1 and dispatch_wait_recv_cost_stats->is_contiguous());
        EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->size(0) == num_ranks);
    }

    auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
    auto num_topk = static_cast<int>(topk_idx.size(1));
    auto num_local_experts = num_experts / num_ranks;

    // Buffer control
    LowLatencyLayout layout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    EP_HOST_ASSERT(layout.total_bytes <= num_rdma_bytes);
    auto buffer = layout.buffers[low_latency_buffer_idx];
    auto next_buffer = layout.buffers[low_latency_buffer_idx ^= 1];

    // Wait previous tasks to be finished
    // NOTES: the hook mode will always use the default stream
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
    EP_HOST_ASSERT(not (async and return_recv_hook));
    if (not return_recv_hook)
        stream_wait(launch_stream, compute_stream);

    // Allocate packed tensors
    auto packed_recv_x = torch::empty({num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden},
                                      x.options().dtype(use_fp8 ? torch::kFloat8_e4m3fn: torch::kBFloat16));
    auto packed_recv_src_info = torch::empty({num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank}, torch::dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));
    auto packed_recv_layout_range = torch::empty({num_local_experts, num_ranks}, torch::dtype(torch::kInt64).device(PROBEEP_DEVICE_TYPE));
    auto packed_recv_count = torch::empty({num_local_experts}, torch::dtype(torch::kInt32).device(PROBEEP_DEVICE_TYPE));

    // Allocate column-majored scales
    auto packed_recv_x_scales = std::optional<torch::Tensor>();
    void* packed_recv_x_scales_ptr = nullptr;
    EP_HOST_ASSERT((num_ranks * num_max_dispatch_tokens_per_rank) % 4 == 0 and "TMA requires the number of tokens to be multiple of 4");

    if (use_fp8) {
        // TODO: support unaligned cases
        EP_HOST_ASSERT(hidden % 512 == 0);
        if (not use_ue8m0) {
            packed_recv_x_scales = torch::empty({num_local_experts, hidden / 128, num_ranks * num_max_dispatch_tokens_per_rank},
                                                torch::dtype(torch::kFloat32).device(PROBEEP_DEVICE_TYPE));
        } else {
            EP_HOST_ASSERT(round_scale);
            packed_recv_x_scales = torch::empty({num_local_experts, hidden / 512, num_ranks * num_max_dispatch_tokens_per_rank},
                                                torch::dtype(torch::kInt).device(PROBEEP_DEVICE_TYPE));
        }
        packed_recv_x_scales = torch::transpose(packed_recv_x_scales.value(), 1, 2);
        packed_recv_x_scales_ptr = packed_recv_x_scales->data_ptr();
    }

    // Kernel launch
    auto next_clean_meta = next_buffer.clean_meta();
    auto launcher = [=](int phases) {
        internode_ll::dispatch(packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
                               packed_recv_src_info.data_ptr<int>(), packed_recv_layout_range.data_ptr<int64_t>(),
                               packed_recv_count.data_ptr<int>(),
                               cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr,
                               dispatch_wait_recv_cost_stats.has_value() ? dispatch_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                               buffer.dispatch_rdma_recv_data_buffer, buffer.dispatch_rdma_recv_count_buffer,
                               buffer.dispatch_rdma_send_buffer,
                               x.data_ptr(), topk_idx.data_ptr<int64_t>(),
                               next_clean_meta.first, next_clean_meta.second,
                               num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                               num_topk, num_experts, rank, num_ranks,
                               use_fp8, round_scale, use_ue8m0,
                               workspace, num_device_sms,
                               launch_stream, phases);
    };
    launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
        // so in Python API, we must wrap all tensors into the event handle.
        event = EventHandle(launch_stream);
    } else if (not return_recv_hook) {
        stream_wait(compute_stream, launch_stream);
    }

    // Receiver callback
    std::optional<std::function<void()>> recv_hook = std::nullopt;
    if (return_recv_hook)
        recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };

    // Return values
    return {packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, event, recv_hook};
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
    return {};
#endif
}

std::tuple<torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
Buffer::low_latency_combine(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                            const torch::Tensor& src_info, const torch::Tensor& layout_range,
                            const std::optional<torch::Tensor>& combine_wait_recv_cost_stats,
                            int num_max_dispatch_tokens_per_rank, int num_experts,
                            bool use_logfmt, bool zero_copy, bool async, bool return_recv_hook,
                            const std::optional<torch::Tensor>& out) {
#ifndef DISABLE_NVSHMEM
    EP_HOST_ASSERT(low_latency_mode);

    // Tensor checks
    EP_HOST_ASSERT(x.dim() == 3 and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
    EP_HOST_ASSERT(x.size(0) == num_experts / num_ranks);
    EP_HOST_ASSERT(x.size(1) == num_ranks * num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(x.size(2) % sizeof(int4) == 0 and x.size(2) % 128 == 0);
    EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    EP_HOST_ASSERT(topk_idx.size(0) == topk_weights.size(0) and topk_idx.size(1) == topk_weights.size(1));
    EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(topk_weights.dim() == 2 and topk_weights.is_contiguous());
    EP_HOST_ASSERT(topk_weights.size(0) <= num_max_dispatch_tokens_per_rank);
    EP_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat32);
    EP_HOST_ASSERT(src_info.dim() == 2 and src_info.is_contiguous());
    EP_HOST_ASSERT(src_info.scalar_type() == torch::kInt32 and x.size(0) == src_info.size(0));
    EP_HOST_ASSERT(layout_range.dim() == 2 and layout_range.is_contiguous());
    EP_HOST_ASSERT(layout_range.scalar_type() == torch::kInt64);
    EP_HOST_ASSERT(layout_range.size(0) == num_experts / num_ranks and layout_range.size(1) == num_ranks);

    if (combine_wait_recv_cost_stats.has_value()) {
        EP_HOST_ASSERT(combine_wait_recv_cost_stats->scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(combine_wait_recv_cost_stats->dim() == 1 and combine_wait_recv_cost_stats->is_contiguous());
        EP_HOST_ASSERT(combine_wait_recv_cost_stats->size(0) == num_ranks);
    }

    auto hidden = static_cast<int>(x.size(2));
    auto num_topk = static_cast<int>(topk_weights.size(1));
    auto num_combined_tokens = static_cast<int>(topk_weights.size(0));

    // Buffer control
    LowLatencyLayout layout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    EP_HOST_ASSERT(layout.total_bytes <= num_rdma_bytes);
    auto buffer = layout.buffers[low_latency_buffer_idx];
    auto next_buffer = layout.buffers[low_latency_buffer_idx ^= 1];

    // Wait previous tasks to be finished
    // NOTES: the hook mode will always use the default stream
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
    EP_HOST_ASSERT(not (async and return_recv_hook));
    if (not return_recv_hook)
        stream_wait(launch_stream, compute_stream);

    // Allocate output tensor
    torch::Tensor combined_x;
    if (out.has_value()) {
        EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
        EP_HOST_ASSERT(out->size(0) == num_combined_tokens and out->size(1) == hidden);
        EP_HOST_ASSERT(out->scalar_type() == x.scalar_type());
        combined_x = out.value();
    } else {
        combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
    }

    // Kernel launch
    auto next_clean_meta = next_buffer.clean_meta();
    auto launcher = [=](int phases) {
        internode_ll::combine(combined_x.data_ptr(),
                              buffer.combine_rdma_recv_data_buffer, buffer.combine_rdma_recv_flag_buffer,
                              buffer.combine_rdma_send_buffer,
                              x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
                              src_info.data_ptr<int>(), layout_range.data_ptr<int64_t>(),
                              combine_wait_recv_cost_stats.has_value() ? combine_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                              next_clean_meta.first, next_clean_meta.second,
                              num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                              num_topk, num_experts, rank, num_ranks,
                              use_logfmt,
                              workspace, num_device_sms,
                              launch_stream, phases, zero_copy);
    };
    launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

    // Wait streams
    std::optional<EventHandle> event;
    if (async) {
        // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
        // so in Python API, we must wrap all tensors into the event handle.
        event = EventHandle(launch_stream);
    } else if (not return_recv_hook) {
        stream_wait(compute_stream, launch_stream);
    }

    // Receiver callback
    std::optional<std::function<void()>> recv_hook = std::nullopt;
    if (return_recv_hook)
        recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };

    // Return values
    return {combined_x, event, recv_hook};
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
    return {};
#endif
}

torch::Tensor
Buffer::get_next_low_latency_combine_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) const {
#ifndef DISABLE_NVSHMEM
    LowLatencyLayout layout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);

    auto buffer = layout.buffers[low_latency_buffer_idx];
    auto dtype = torch::kBFloat16;
    auto num_msg_elems = static_cast<int>(buffer.num_bytes_per_combine_msg / elementSize(torch::kBFloat16));

    EP_HOST_ASSERT(buffer.num_bytes_per_combine_msg % elementSize(torch::kBFloat16) == 0);
    return torch::from_blob(buffer.combine_rdma_send_buffer_data_start,
                            {num_experts / num_ranks, num_ranks * num_max_dispatch_tokens_per_rank, hidden},
                            {num_ranks * num_max_dispatch_tokens_per_rank * num_msg_elems, num_msg_elems, 1},
                            torch::TensorOptions().dtype(dtype).device(PROBEEP_DEVICE_TYPE));
#else
    EP_HOST_ASSERT(false and "NVSHMEM is disabled during compilation");
    return {};
#endif
}

bool is_sm90_compiled() {
#ifndef DISABLE_SM90_FEATURES
    return true;
#else
    return false;
#endif
}

// Capability probe for the balanced/internode transport: it needs the NVSHMEM
// symmetric-memory backend, which the MUSA build excludes.
bool is_nvshmem_compiled() {
#ifndef DISABLE_NVSHMEM
    return true;
#else
    return false;
#endif
}

} // namespace deep_ep

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepEP: an efficient expert-parallel communication library";

    pybind11::class_<deep_ep::Config>(m, "ProbeepConfig")
        .def(pybind11::init<int, int, int, int, int>(),
             py::arg("num_sms") = 20,
             py::arg("num_max_nvl_chunked_send_tokens") = 6, py::arg("num_max_nvl_chunked_recv_tokens") = 256,
             py::arg("num_max_rdma_chunked_send_tokens") = 6, py::arg("num_max_rdma_chunked_recv_tokens") = 256)
        .def("get_nvl_buffer_size_hint", &deep_ep::Config::get_nvl_buffer_size_hint)
        .def("get_rdma_buffer_size_hint", &deep_ep::Config::get_rdma_buffer_size_hint);
    m.def("get_low_latency_rdma_size_hint", &deep_ep::get_low_latency_rdma_size_hint);
    m.def("plan_server_local",
          [](const torch::Tensor& topk_idx,
             int ranks_per_server,
             int local_experts,
             int replica_slots,
             int token_padding) {
              auto plan = deep_ep::moonep::plan_server_local_cuda(
                  topk_idx, ranks_per_server, local_experts, replica_slots, token_padding);
              pybind11::dict result;
              result["route_dst"] = plan.route_dst;
              result["exec_rank"] = plan.exec_rank;
              result["exec_slot"] = plan.exec_slot;
              result["is_token_in_rank"] = plan.is_token_in_rank;
              result["slot_count"] = plan.slot_count;
              result["slot_begin"] = plan.slot_begin;
              result["replica_expert"] = plan.replica_expert;
              result["slot_expert"] = plan.slot_expert;
              result["num_tokens_per_rank"] = plan.num_tokens_per_rank;
              result["num_tokens_per_rdma_rank"] = plan.num_tokens_per_rdma_rank;
              result["num_tokens_per_exec_expert"] = plan.num_tokens_per_exec_expert;
              result["nvs"] = plan.nvs;
              return result;
          },
          py::arg("topk_idx"),
          py::arg("ranks_per_server") = 8,
          py::arg("local_experts") = 16,
          py::arg("replica_slots") = 16,
          py::arg("token_padding") = 8);
    m.def("_diagnostic_create_observed_planner_workspace",
          [](const torch::Tensor& reference) {
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(reference) && reference.is_contiguous() &&
                          reference.scalar_type() == torch::kInt32,
                          "reference must be a contiguous CUDA int32 tensor");
              const auto ints = reference.options().dtype(torch::kInt32);
              const auto longs = reference.options().dtype(torch::kInt64);
              pybind11::dict workspace;
              workspace["tokens_per_expert_prefix"] = torch::empty(
                      {deep_ep::moonep::kWorldSize,
                       deep_ep::moonep::kNumExperts}, ints);
              workspace["alloc_prefix"] = torch::empty(
                      {deep_ep::moonep::kNumExperts,
                       deep_ep::moonep::kWorldSize}, ints);
              workspace["initial_alloc"] = torch::empty(
                      {deep_ep::moonep::kNumExperts,
                       deep_ep::moonep::kWorldSize}, ints);
              workspace["expert_slot"] = torch::empty(
                      {deep_ep::moonep::kWorldSize,
                       deep_ep::moonep::kNumExperts}, ints);
              workspace["slot_count"] = torch::empty(
                      {deep_ep::moonep::kWorldSize,
                       deep_ep::moonep::kExecutionSlots}, ints);
              workspace["slot_begin"] = torch::empty(
                      {deep_ep::moonep::kWorldSize,
                       deep_ep::moonep::kExecutionSlots}, ints);
              workspace["replica_expert"] = torch::empty(
                      {deep_ep::moonep::kWorldSize,
                       deep_ep::moonep::kReplicaSlots}, ints);
              workspace["slot_expert"] = torch::empty(
                      {deep_ep::moonep::kWorldSize,
                       deep_ep::moonep::kExecutionSlots}, ints);
              workspace["num_tokens_per_rank"] = torch::empty(
                      {deep_ep::moonep::kWorldSize}, ints);
              workspace["num_tokens_per_rdma_rank"] = torch::empty(
                      {deep_ep::moonep::kNumServers}, ints);
              workspace["num_tokens_per_exec_expert"] = torch::empty(
                      {deep_ep::moonep::kWorldSize *
                       deep_ep::moonep::kExecutionSlots}, ints);
              workspace["seeds"] = torch::empty(
                      {deep_ep::moonep::kProbeMaxCrossServerSeeds,
                       deep_ep::moonep::kProbeSeedFields}, longs);
              workspace["rail_bytes"] = torch::empty(
                      {deep_ep::moonep::kProbeMaxCrossServerSeeds,
                       deep_ep::moonep::kRanksPerServer}, longs);
              workspace["assigned_tx_bytes"] = torch::empty(
                      {deep_ep::moonep::kWorldSize}, longs);
              workspace["assigned_rx_bytes"] = torch::empty(
                      {deep_ep::moonep::kWorldSize}, longs);
              workspace["summary"] = torch::empty(
                      {deep_ep::moonep::kProbeSeedSummaryFields}, longs);
              workspace["tx_headroom_bytes"] = torch::empty(
                      {deep_ep::moonep::kWorldSize}, longs);
              workspace["rx_headroom_bytes"] = torch::empty(
                      {deep_ep::moonep::kWorldSize}, longs);
              workspace["control"] = torch::empty(
                      {deep_ep::moonep::kProbeSeedControlFields}, longs);
              return workspace;
          },
          py::arg("reference"));
    m.def("_diagnostic_run_observed_cross_server_controller",
          [](const torch::Tensor& expert_counts,
             const torch::Tensor& source_expert_prefix,
             const torch::Tensor& observations,
             const torch::Tensor& dispatch_bytes,
             const torch::Tensor& network_bytes,
             const pybind11::dict& workspace,
             int compute_kind,
             int rho_numerator,
             int rho_denominator,
             int64_t path_bytes_per_ns,
             int64_t max_headroom_bytes,
             int64_t expert_weight_bytes,
             int64_t admission_chunk_bytes,
             int max_seeds) {
              const auto ranks = deep_ep::moonep::kWorldSize;
              const auto servers = deep_ep::moonep::kNumServers;
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(expert_counts) &&
                          expert_counts.is_contiguous() &&
                          expert_counts.scalar_type() == torch::kInt32 &&
                          expert_counts.numel() == deep_ep::moonep::kNumExperts,
                          "expert_counts must be contiguous CUDA int32 [E]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(source_expert_prefix) &&
                          source_expert_prefix.is_contiguous() &&
                          source_expert_prefix.scalar_type() == torch::kInt32 &&
                          source_expert_prefix.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumExperts}),
                          "source_expert_prefix must be contiguous CUDA int32 [R,E]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(observations) && observations.is_contiguous() &&
                          observations.scalar_type() == torch::kInt64 &&
                          observations.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumProbeKinds,
                                   deep_ep::moonep::kProbeObservationFields}),
                          "observations must be contiguous CUDA int64 [R,2,9]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(dispatch_bytes) &&
                          dispatch_bytes.is_contiguous() &&
                          dispatch_bytes.scalar_type() == torch::kInt64 &&
                          dispatch_bytes.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumProbeKinds,
                                   servers}),
                          "dispatch_bytes must be contiguous CUDA int64 [R,2,N]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(network_bytes) &&
                          network_bytes.is_contiguous() &&
                          network_bytes.scalar_type() == torch::kInt64 &&
                          network_bytes.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumProbeKinds}),
                          "network_bytes must be contiguous CUDA int64 [R,2]");
              TORCH_CHECK(expert_counts.get_device() ==
                                  source_expert_prefix.get_device() &&
                          expert_counts.get_device() == observations.get_device() &&
                          expert_counts.get_device() == dispatch_bytes.get_device() &&
                          expert_counts.get_device() == network_bytes.get_device(),
                          "planner inputs must be on one CUDA device");
              auto get = [&](const char* name, int64_t numel) {
                  TORCH_CHECK(workspace.contains(pybind11::str(name)),
                              "planner workspace is missing ", name);
                  auto tensor = workspace[pybind11::str(name)].cast<torch::Tensor>();
                  TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous() &&
                              tensor.scalar_type() == torch::kInt64 &&
                              tensor.get_device() == expert_counts.get_device() &&
                              tensor.numel() == numel,
                              "invalid planner workspace tensor: ", name);
                  return tensor;
              };
              auto tx_headroom = get("tx_headroom_bytes", ranks);
              auto rx_headroom = get("rx_headroom_bytes", ranks);
              auto seeds = get(
                      "seeds", deep_ep::moonep::kProbeMaxCrossServerSeeds *
                               deep_ep::moonep::kProbeSeedFields);
              auto rail = get(
                      "rail_bytes",
                      deep_ep::moonep::kProbeMaxCrossServerSeeds *
                              deep_ep::moonep::kRanksPerServer);
              auto assigned_tx = get("assigned_tx_bytes", ranks);
              auto assigned_rx = get("assigned_rx_bytes", ranks);
              auto summary = get(
                      "summary", deep_ep::moonep::kProbeSeedSummaryFields);
              auto control = get(
                      "control", deep_ep::moonep::kProbeSeedControlFields);
              deep_ep::moonep::launch_observed_cross_server_seed_plan_with_network(
                      expert_counts.data_ptr<int>(),
                      source_expert_prefix.data_ptr<int>(),
                      observations.data_ptr<int64_t>(),
                      dispatch_bytes.data_ptr<int64_t>(),
                      network_bytes.data_ptr<int64_t>(),
                      deep_ep::moonep::kProbeObservationFields, compute_kind,
                      rho_numerator, rho_denominator, path_bytes_per_ns,
                      max_headroom_bytes, expert_weight_bytes,
                      admission_chunk_bytes, max_seeds,
                      tx_headroom.data_ptr<int64_t>(),
                      rx_headroom.data_ptr<int64_t>(),
                      seeds.data_ptr<int64_t>(), rail.data_ptr<int64_t>(),
                      assigned_tx.data_ptr<int64_t>(),
                      assigned_rx.data_ptr<int64_t>(),
                      summary.data_ptr<int64_t>(), control.data_ptr<int64_t>(),
                      at::cuda::getCurrentCUDAStream());
          },
          py::arg("expert_counts"), py::arg("source_expert_prefix"),
          py::arg("observations"),
          py::arg("dispatch_bytes"), py::arg("network_bytes"),
          py::arg("workspace"), py::arg("compute_kind"),
          py::arg("rho_numerator") = deep_ep::moonep::kProbeRhoNumerator,
          py::arg("rho_denominator") = deep_ep::moonep::kProbeRhoDenominator,
          py::arg("path_bytes_per_ns") = deep_ep::moonep::kProbePathBytesPerNs,
          py::arg("max_headroom_bytes") =
                  deep_ep::moonep::kProbeMaxHeadroomBytes,
          py::arg("expert_weight_bytes") =
                  deep_ep::moonep::kProbeExpertWeightBytes,
          py::arg("admission_chunk_bytes") =
                  deep_ep::moonep::kProbeAdmissionChunkBytes,
          py::arg("max_seeds") =
                  deep_ep::moonep::kProbeMaxCrossServerSeeds);
    m.def("_diagnostic_run_observed_server_local_planner",
          [](const torch::Tensor& global_counts,
             const torch::Tensor& observations,
             const torch::Tensor& dispatch_bytes,
             const torch::Tensor& network_bytes,
             const pybind11::dict& workspace,
             int source_rank,
             int compute_kind,
             int rho_numerator,
             int rho_denominator,
             int64_t path_bytes_per_ns,
             int64_t max_headroom_bytes,
             int64_t expert_weight_bytes,
             int64_t admission_chunk_bytes,
             int max_seeds) {
              const auto ranks = deep_ep::moonep::kWorldSize;
              const auto experts = deep_ep::moonep::kNumExperts;
              const auto servers = deep_ep::moonep::kNumServers;
              const auto slots = deep_ep::moonep::kExecutionSlots;
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(global_counts) &&
                          global_counts.is_contiguous() &&
                          global_counts.scalar_type() == torch::kInt32 &&
                          global_counts.sizes() == torch::IntArrayRef(
                                  {ranks, experts}),
                          "global_counts must be contiguous CUDA int32 [R,E]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(observations) && observations.is_contiguous() &&
                          observations.scalar_type() == torch::kInt64 &&
                          observations.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumProbeKinds,
                                   deep_ep::moonep::kProbeObservationFields}),
                          "observations must be contiguous CUDA int64 [R,2,9]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(dispatch_bytes) &&
                          dispatch_bytes.is_contiguous() &&
                          dispatch_bytes.scalar_type() == torch::kInt64 &&
                          dispatch_bytes.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumProbeKinds,
                                   servers}),
                          "dispatch_bytes must be contiguous CUDA int64 [R,2,N]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(network_bytes) &&
                          network_bytes.is_contiguous() &&
                          network_bytes.scalar_type() == torch::kInt64 &&
                          network_bytes.sizes() == torch::IntArrayRef(
                                  {ranks, deep_ep::moonep::kNumProbeKinds}),
                          "network_bytes must be contiguous CUDA int64 [R,2]");
              TORCH_CHECK(global_counts.get_device() == observations.get_device() &&
                          global_counts.get_device() == dispatch_bytes.get_device() &&
                          global_counts.get_device() == network_bytes.get_device(),
                          "planner inputs must be on one CUDA device");
              TORCH_CHECK(source_rank >= 0 && source_rank < ranks,
                          "source_rank is outside the compiled EP world");
              auto get = [&](const char* name, torch::ScalarType dtype,
                             int64_t numel) {
                  TORCH_CHECK(workspace.contains(pybind11::str(name)),
                              "planner workspace is missing ", name);
                  auto tensor = workspace[pybind11::str(name)].cast<torch::Tensor>();
                  TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(tensor) && tensor.is_contiguous() &&
                              tensor.scalar_type() == dtype &&
                              tensor.get_device() == global_counts.get_device() &&
                              tensor.numel() == numel,
                              "invalid planner workspace tensor: ", name);
                  return tensor;
              };
              auto prefix = get("tokens_per_expert_prefix", torch::kInt32,
                                ranks * experts);
              auto alloc = get("alloc_prefix", torch::kInt32, experts * ranks);
              auto initial = get("initial_alloc", torch::kInt32, experts * ranks);
              auto expert_slot = get("expert_slot", torch::kInt32,
                                     ranks * experts);
              auto slot_count = get("slot_count", torch::kInt32, ranks * slots);
              auto slot_begin = get("slot_begin", torch::kInt32, ranks * slots);
              auto replica_expert = get(
                      "replica_expert", torch::kInt32,
                      ranks * deep_ep::moonep::kReplicaSlots);
              auto slot_expert = get("slot_expert", torch::kInt32,
                                     ranks * slots);
              auto per_rank = get("num_tokens_per_rank", torch::kInt32, ranks);
              auto per_rdma = get("num_tokens_per_rdma_rank", torch::kInt32,
                                  servers);
              auto per_expert = get("num_tokens_per_exec_expert", torch::kInt32,
                                    ranks * slots);
              auto seeds = get(
                      "seeds", torch::kInt64,
                      deep_ep::moonep::kProbeMaxCrossServerSeeds *
                              deep_ep::moonep::kProbeSeedFields);
              auto rail = get(
                      "rail_bytes", torch::kInt64,
                      deep_ep::moonep::kProbeMaxCrossServerSeeds *
                              deep_ep::moonep::kRanksPerServer);
              auto assigned_tx = get("assigned_tx_bytes", torch::kInt64, ranks);
              auto assigned_rx = get("assigned_rx_bytes", torch::kInt64, ranks);
              auto summary = get("summary", torch::kInt64,
                                 deep_ep::moonep::kProbeSeedSummaryFields);
              auto tx_headroom = get("tx_headroom_bytes", torch::kInt64, ranks);
              auto rx_headroom = get("rx_headroom_bytes", torch::kInt64, ranks);
              auto control = get("control", torch::kInt64,
                                 deep_ep::moonep::kProbeSeedControlFields);
              const auto planner_workspace =
                      deep_ep::moonep::ServerLocalPlanWorkspace{
                              nullptr, nullptr, prefix.data_ptr<int>(),
                              alloc.data_ptr<int>(), initial.data_ptr<int>(),
                              expert_slot.data_ptr<int>()};
              deep_ep::moonep::launch_observed_server_local_planner_only_from_counts(
                      global_counts.data_ptr<int>(), source_rank,
                      deep_ep::moonep::kTokenPadding, planner_workspace,
                      slot_count.data_ptr<int>(), slot_begin.data_ptr<int>(),
                      replica_expert.data_ptr<int>(),
                      slot_expert.data_ptr<int>(), per_rank.data_ptr<int>(),
                      per_rdma.data_ptr<int>(), per_expert.data_ptr<int>(),
                      seeds.data_ptr<int64_t>(), rail.data_ptr<int64_t>(),
                      assigned_tx.data_ptr<int64_t>(),
                      assigned_rx.data_ptr<int64_t>(),
                      summary.data_ptr<int64_t>(),
                      observations.data_ptr<int64_t>(),
                      dispatch_bytes.data_ptr<int64_t>(),
                      network_bytes.data_ptr<int64_t>(), compute_kind,
                      rho_numerator, rho_denominator, path_bytes_per_ns,
                      max_headroom_bytes, expert_weight_bytes,
                      admission_chunk_bytes, max_seeds,
                      tx_headroom.data_ptr<int64_t>(),
                      rx_headroom.data_ptr<int64_t>(),
                      control.data_ptr<int64_t>(),
                      at::cuda::getCurrentCUDAStream());
          },
          py::arg("global_counts"), py::arg("observations"),
          py::arg("dispatch_bytes"), py::arg("network_bytes"),
          py::arg("workspace"), py::arg("source_rank"),
          py::arg("compute_kind"),
          py::arg("rho_numerator") = deep_ep::moonep::kProbeRhoNumerator,
          py::arg("rho_denominator") = deep_ep::moonep::kProbeRhoDenominator,
          py::arg("path_bytes_per_ns") = deep_ep::moonep::kProbePathBytesPerNs,
          py::arg("max_headroom_bytes") =
                  deep_ep::moonep::kProbeMaxHeadroomBytes,
          py::arg("expert_weight_bytes") =
                  deep_ep::moonep::kProbeExpertWeightBytes,
          py::arg("admission_chunk_bytes") =
                  deep_ep::moonep::kProbeAdmissionChunkBytes,
          py::arg("max_seeds") =
                  deep_ep::moonep::kProbeMaxCrossServerSeeds);
    m.def("plan_cross_server_seeds",
          [](const torch::Tensor& expert_counts,
             const torch::Tensor& tx_headroom_bytes,
             const torch::Tensor& rx_headroom_bytes,
             int64_t expert_weight_bytes,
             int64_t admission_chunk_bytes,
             int max_seeds) {
              auto plan = deep_ep::moonep::plan_cross_server_seeds_cuda(
                      expert_counts, tx_headroom_bytes, rx_headroom_bytes,
                      expert_weight_bytes, admission_chunk_bytes, max_seeds);
              pybind11::dict result;
              result["seeds"] = plan.seeds;
              result["rail_bytes"] = plan.rail_bytes;
              result["assigned_tx_bytes"] = plan.assigned_tx_bytes;
              result["assigned_rx_bytes"] = plan.assigned_rx_bytes;
              result["summary"] = plan.summary;
              return result;
          },
          py::arg("expert_counts"),
          py::arg("tx_headroom_bytes"),
          py::arg("rx_headroom_bytes"),
          py::arg("expert_weight_bytes") = deep_ep::moonep::kProbeExpertWeightBytes,
          py::arg("admission_chunk_bytes") =
                  deep_ep::moonep::kProbeAdmissionChunkBytes,
          py::arg("max_seeds") = deep_ep::moonep::kProbeMaxCrossServerSeeds);
    m.def("plan_cross_server_seeds_from_observations",
          [](const torch::Tensor& expert_counts,
             const torch::Tensor& observations,
             const torch::Tensor& dispatch_bytes,
             int compute_kind,
             int rho_numerator,
             int rho_denominator,
             int64_t path_bytes_per_ns,
             int64_t max_headroom_bytes,
             int64_t expert_weight_bytes,
             int64_t admission_chunk_bytes,
             int max_seeds) {
              auto observed =
                      deep_ep::moonep::plan_cross_server_seeds_from_observations_cuda(
                              expert_counts, observations, dispatch_bytes,
                              compute_kind, rho_numerator, rho_denominator,
                              path_bytes_per_ns, max_headroom_bytes,
                              expert_weight_bytes, admission_chunk_bytes,
                              max_seeds);
              pybind11::dict result;
              result["tx_headroom_bytes"] = observed.tx_headroom_bytes;
              result["rx_headroom_bytes"] = observed.rx_headroom_bytes;
              result["seeds"] = observed.seed_plan.seeds;
              result["rail_bytes"] = observed.seed_plan.rail_bytes;
              result["assigned_tx_bytes"] =
                      observed.seed_plan.assigned_tx_bytes;
              result["assigned_rx_bytes"] =
                      observed.seed_plan.assigned_rx_bytes;
              result["summary"] = observed.seed_plan.summary;
              result["control"] = observed.control;
              return result;
          },
          py::arg("expert_counts"), py::arg("observations"),
          py::arg("dispatch_bytes"), py::arg("compute_kind"),
          py::arg("rho_numerator") = deep_ep::moonep::kProbeRhoNumerator,
          py::arg("rho_denominator") = 100,
          py::arg("path_bytes_per_ns") = 25,
          py::arg("max_headroom_bytes") = 128ll * 1024 * 1024,
          py::arg("expert_weight_bytes") = deep_ep::moonep::kProbeExpertWeightBytes,
          py::arg("admission_chunk_bytes") =
                  deep_ep::moonep::kProbeAdmissionChunkBytes,
          py::arg("max_seeds") = deep_ep::moonep::kProbeMaxCrossServerSeeds);

    pybind11::class_<deep_ep::EventHandle>(m, "ProbeepEventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &deep_ep::EventHandle::current_stream_wait);

    deep_ep::moonep::bind_balanced_handle(m);
    auto buffer_class = pybind11::class_<deep_ep::Buffer>(m, "ProbeepBuffer")
        .def(pybind11::init<int, int, int64_t, int64_t, bool, bool, bool>(),
             py::arg("rank"), py::arg("num_ranks"),
             py::arg("num_nvl_bytes"), py::arg("num_rdma_bytes"),
             py::arg("low_latency_mode"), py::arg("explicitly_destroy"),
             py::arg("balanced_mode") = false)
        .def("is_available", &deep_ep::Buffer::is_available)
        .def("get_num_rdma_ranks", &deep_ep::Buffer::get_num_rdma_ranks)
        .def("get_rdma_rank", &deep_ep::Buffer::get_rdma_rank)
        .def("get_root_rdma_rank", &deep_ep::Buffer::get_root_rdma_rank)
        .def("get_local_device_id", &deep_ep::Buffer::get_local_device_id)
        .def("get_local_ipc_handle", &deep_ep::Buffer::get_local_ipc_handle)
        .def("get_local_nvshmem_unique_id", &deep_ep::Buffer::get_local_nvshmem_unique_id)
        .def("get_normal_counter_ring_slots", &deep_ep::Buffer::get_normal_counter_ring_slots)
        .def("get_normal_dispatch_generation", &deep_ep::Buffer::get_normal_dispatch_generation)
        .def("get_local_buffer_tensor", &deep_ep::Buffer::get_local_buffer_tensor)
        .def("get_comm_stream", &deep_ep::Buffer::get_comm_stream)
        .def("sync", &deep_ep::Buffer::sync)
        .def("destroy", &deep_ep::Buffer::destroy)
        .def("get_dispatch_layout", &deep_ep::Buffer::get_dispatch_layout)
        .def("intranode_dispatch", &deep_ep::Buffer::intranode_dispatch)
        .def("intranode_combine", &deep_ep::Buffer::intranode_combine)
        .def("internode_dispatch", &deep_ep::Buffer::internode_dispatch)
        .def("internode_combine", &deep_ep::Buffer::internode_combine)
        .def("clean_low_latency_buffer", &deep_ep::Buffer::clean_low_latency_buffer)
        .def("low_latency_dispatch", &deep_ep::Buffer::low_latency_dispatch)
        .def("low_latency_combine", &deep_ep::Buffer::low_latency_combine)
        .def("get_next_low_latency_combine_buffer", &deep_ep::Buffer::get_next_low_latency_combine_buffer);
    deep_ep::moonep::bind_balanced_buffer(buffer_class);

    m.def("get_balanced_num_servers", []() {
        return deep_ep::moonep::kNumServers;
    });
    m.def("get_balanced_world_size", []() {
        return deep_ep::moonep::kWorldSize;
    });
    m.def("get_balanced_num_experts", []() {
        return deep_ep::moonep::kNumExperts;
    });
    m.def("get_balanced_hidden", []() {
        return deep_ep::moonep::kHidden;
    });
    m.def("get_balanced_ffn_intermediate", []() {
        return deep_ep::moonep::kExpertIntermediate;
    });
    m.def("get_balanced_max_tokens_per_rank", []() {
        return deep_ep::moonep::kMaxTokensPerRank;
    });
    m.def("is_sm90_compiled", deep_ep::is_sm90_compiled);
    m.def("is_nvshmem_compiled", deep_ep::is_nvshmem_compiled);
    m.def("reduce_route_values",
          [](const torch::Tensor& route_values,
             const torch::Tensor& route_order,
             const torch::Tensor& route_offsets,
             const torch::Tensor& reduced) {
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_values) &&
                          route_values.is_contiguous() &&
                          route_values.scalar_type() == torch::kFloat32 &&
                          route_values.dim() == 2,
                          "route_values must be contiguous accelerator float32 [R,H]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_order) &&
                          route_order.is_contiguous() &&
                          route_order.scalar_type() == torch::kInt64 &&
                          route_order.dim() == 1 &&
                          route_order.numel() == route_values.size(0),
                          "route_order must be contiguous accelerator int64 [R]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_offsets) &&
                          route_offsets.is_contiguous() &&
                          route_offsets.scalar_type() == torch::kInt32 &&
                          route_offsets.dim() == 1 &&
                          route_offsets.numel() == reduced.size(0) + 1,
                          "route_offsets must be contiguous accelerator int32 [T+1]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(reduced) &&
                          reduced.is_contiguous() &&
                          reduced.scalar_type() == torch::kFloat32 &&
                          reduced.dim() == 2 &&
                          reduced.size(1) == route_values.size(1),
                          "reduced must be contiguous accelerator float32 [T,H]");
              TORCH_CHECK(route_values.get_device() == route_order.get_device() &&
                          route_values.get_device() == route_offsets.get_device() &&
                          route_values.get_device() == reduced.get_device(),
                          "route reduction tensors must share one device");
              deep_ep::internode::launch_route_reduce(
                      route_values.data_ptr<float>(),
                      route_order.data_ptr<int64_t>(),
                      route_offsets.data_ptr<int>(),
                      reduced.data_ptr<float>(),
                      static_cast<int>(reduced.size(0)),
                      static_cast<int>(reduced.size(1)),
                      at::cuda::getCurrentCUDAStream());
          },
          py::arg("route_values"), py::arg("route_order"),
          py::arg("route_offsets"), py::arg("reduced"));
    m.def("reduce_route_bf16_values",
          [](const torch::Tensor& route_values,
             const torch::Tensor& route_weights,
             const torch::Tensor& route_order,
             const torch::Tensor& route_offsets,
             const torch::Tensor& reduced) {
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_values) &&
                          route_values.is_contiguous() &&
                          route_values.scalar_type() == torch::kBFloat16 &&
                          route_values.dim() == 2,
                          "route_values must be contiguous accelerator bf16 [R,H]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_weights) &&
                          route_weights.is_contiguous() &&
                          route_weights.scalar_type() == torch::kFloat32 &&
                          route_weights.dim() == 1 &&
                          route_weights.numel() == route_values.size(0),
                          "route_weights must be contiguous accelerator float32 [R]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_order) &&
                          route_order.is_contiguous() &&
                          route_order.scalar_type() == torch::kInt64 &&
                          route_order.dim() == 1 &&
                          route_order.numel() == route_values.size(0),
                          "route_order must be contiguous accelerator int64 [R]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_offsets) &&
                          route_offsets.is_contiguous() &&
                          route_offsets.scalar_type() == torch::kInt32 &&
                          route_offsets.dim() == 1 &&
                          route_offsets.numel() == reduced.size(0) + 1,
                          "route_offsets must be contiguous accelerator int32 [T+1]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(reduced) &&
                          reduced.is_contiguous() &&
                          reduced.scalar_type() == torch::kFloat32 &&
                          reduced.dim() == 2 &&
                          reduced.size(1) == route_values.size(1),
                          "reduced must be contiguous accelerator float32 [T,H]");
              TORCH_CHECK(route_values.get_device() == route_weights.get_device() &&
                          route_values.get_device() == route_order.get_device() &&
                          route_values.get_device() == route_offsets.get_device() &&
                          route_values.get_device() == reduced.get_device(),
                          "route reduction tensors must share one device");
              deep_ep::internode::launch_route_reduce_bf16(
                      route_values.data_ptr(), route_weights.data_ptr<float>(),
                      route_order.data_ptr<int64_t>(),
                      route_offsets.data_ptr<int>(), reduced.data_ptr<float>(),
                      static_cast<int>(reduced.size(0)),
                      static_cast<int>(reduced.size(1)),
                      at::cuda::getCurrentCUDAStream());
          },
          py::arg("route_values"), py::arg("route_weights"),
          py::arg("route_order"), py::arg("route_offsets"),
          py::arg("reduced"));
    m.def("reduce_route_bf16_values_out",
          [](const torch::Tensor& route_values,
             const torch::Tensor& route_weights,
             const torch::Tensor& route_order,
             const torch::Tensor& route_offsets,
             const torch::Tensor& reduced) {
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_values) &&
                          route_values.is_contiguous() &&
                          route_values.scalar_type() == torch::kBFloat16 &&
                          route_values.dim() == 2,
                          "route_values must be contiguous accelerator bf16 [R,H]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_weights) &&
                          route_weights.is_contiguous() &&
                          route_weights.scalar_type() == torch::kFloat32 &&
                          route_weights.dim() == 1 &&
                          route_weights.numel() == route_values.size(0),
                          "route_weights must be contiguous accelerator float32 [R]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_order) &&
                          route_order.is_contiguous() &&
                          route_order.scalar_type() == torch::kInt64 &&
                          route_order.dim() == 1 &&
                          route_order.numel() == route_values.size(0),
                          "route_order must be contiguous accelerator int64 [R]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(route_offsets) &&
                          route_offsets.is_contiguous() &&
                          route_offsets.scalar_type() == torch::kInt32 &&
                          route_offsets.dim() == 1 &&
                          route_offsets.numel() == reduced.size(0) + 1,
                          "route_offsets must be contiguous accelerator int32 [T+1]");
              TORCH_CHECK(PROBEEP_DEVICE_IS_ACCELERATOR(reduced) &&
                          reduced.is_contiguous() &&
                          reduced.scalar_type() == torch::kBFloat16 &&
                          reduced.dim() == 2 &&
                          reduced.size(1) == route_values.size(1),
                          "reduced must be contiguous accelerator bf16 [T,H]");
              TORCH_CHECK(route_values.get_device() == route_weights.get_device() &&
                          route_values.get_device() == route_order.get_device() &&
                          route_values.get_device() == route_offsets.get_device() &&
                          route_values.get_device() == reduced.get_device(),
                          "route reduction tensors must share one device");
              deep_ep::internode::launch_route_reduce_bf16_out(
                      route_values.data_ptr(), route_weights.data_ptr<float>(),
                      route_order.data_ptr<int64_t>(),
                      route_offsets.data_ptr<int>(), reduced.data_ptr(),
                      static_cast<int>(reduced.size(0)),
                      static_cast<int>(reduced.size(1)),
                      at::cuda::getCurrentCUDAStream());
          },
          py::arg("route_values"), py::arg("route_weights"),
          py::arg("route_order"), py::arg("route_offsets"),
          py::arg("reduced"));
}
