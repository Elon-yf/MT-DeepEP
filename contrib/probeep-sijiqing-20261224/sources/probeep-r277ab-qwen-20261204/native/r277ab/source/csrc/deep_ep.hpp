#pragma once

// Forcibly disable NDEBUG
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>
#include <array>
#include <memory>
#include <tuple>
#include <vector>

#include "config.hpp"
#include "event.hpp"
#include "kernels/configs.cuh"
#include "kernels/exception.cuh"
#include "moonep_expert_pool.hpp"
#include "moonep_runtime.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME deep_ep_cpp
#endif

namespace deep_ep {

struct Buffer {
    EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS == 8, "The number of maximum NVLink peers must be 8");

    // Normal dispatch publishes receive sizes through host-mapped counters.
    // A single counter is unsafe when the caller keeps two dispatches in
    // flight: the next dispatch can clear the counter while the previous
    // generation is still being consumed.  Keep a small, bounded ring.  The
    // host-side size exchange completes before a slot is reused, while the
    // returned tensor/event handle keeps the data-plane storage alive.
    static constexpr int kNormalCounterRingSlots = 4;

private:
    // Low-latency mode buffer
    int low_latency_buffer_idx = 0;
    bool low_latency_mode = false;

    // NVLink Buffer
    int64_t num_nvl_bytes;
    // Physical allocation includes the CUDA-IPC plan tail while all original
    // DeepEP transport kernels continue to receive num_nvl_bytes unchanged.
    int64_t num_nvl_allocation_bytes = 0;
    bool balanced_mode = false;
    void* buffer_ptrs[NUM_MAX_NVL_PEERS] = {nullptr};
    void** buffer_ptrs_gpu = nullptr;

    // NVSHMEM Buffer
    int64_t num_rdma_bytes;
    // The paired count exchange uses a symmetric tail outside the original
    // RDMA transport extent.
    int64_t num_rdma_allocation_bytes = 0;
    void* rdma_buffer_ptr = nullptr;

    // Device info and communication
    int device_id;
    int num_device_sms;
    int rank, rdma_rank, nvl_rank;
    int num_ranks, num_rdma_ranks, num_nvl_ranks;
    cudaIpcMemHandle_t ipc_handles[NUM_MAX_NVL_PEERS];

    // Token and expert-weight traffic share one ordered communication stream.
    // Weight/Replica are logical phases, not a third physical CUDA stream.
    at::cuda::CUDAStream comm_stream;

    // After IPC/NVSHMEM synchronization, this flag will be true
    bool available = false;

    // Whether explicit `destroy()` is required.
    bool explicitly_destroy;
    // After `destroy()` be called, this flag will be true
    bool destroyed = false;

    // Barrier signals
    int* barrier_signal_ptrs[NUM_MAX_NVL_PEERS] = {nullptr};
    int** barrier_signal_ptrs_gpu = nullptr;

    // Workspace
    void* workspace = nullptr;

    // Host-side MoE info
    volatile int* moe_recv_counter = nullptr;
    int* moe_recv_counter_mapped = nullptr;

    // Host-side expert-level MoE info
    volatile int* moe_recv_expert_counter = nullptr;
    int* moe_recv_expert_counter_mapped = nullptr;

    // Host-side RDMA-level MoE info
    volatile int* moe_recv_rdma_counter = nullptr;
    int* moe_recv_rdma_counter_mapped = nullptr;

    // Monotonic normal-dispatch generation.  All ranks enter the collective
    // in the same order, so generation % ring-size selects the same counter
    // slot on every rank without adding a collective or a host sync.
    std::uint64_t normal_dispatch_generation = 0;

    // A mapped counter slot cannot be reset while its prior data-plane
    // dispatch is still consuming the transport window.  Reuse is guarded by
    // one stream event per slot so the native path never needs a device-wide
    // synchronize.
    std::array<std::shared_ptr<torch::Event>, kNormalCounterRingSlots>
            normal_counter_slot_events{};

    int reserve_normal_counter_slot();
    void record_normal_counter_slot_event(
            int slot, const at::cuda::CUDAStream& stream);

    // Allocated once by configure_balanced(); all iteration-sized planner,
    // receive and grouped-execution tensors live in its three-slot ring.
    std::unique_ptr<moonep::BalancedRuntime> balanced_runtime;

public:
    Buffer(int rank, int num_ranks, int64_t num_nvl_bytes,
           int64_t num_rdma_bytes, bool low_latency_mode,
           bool explicitly_destroy, bool balanced_mode);

    ~Buffer() noexcept(false);

    bool is_available() const;

    int get_normal_counter_ring_slots() const {
        return kNormalCounterRingSlots;
    }

    std::uint64_t get_normal_dispatch_generation() const {
        return normal_dispatch_generation;
    }

    bool is_internode_available() const;

    int get_num_rdma_ranks() const;

    int get_rdma_rank() const;

    int get_root_rdma_rank(bool global) const;

    int get_local_device_id() const;

    pybind11::bytearray get_local_ipc_handle() const;

    pybind11::bytearray get_local_nvshmem_unique_id() const;

    torch::Tensor get_local_buffer_tensor(const pybind11::object& dtype, int64_t offset, bool use_rdma_buffer) const;

    torch::Stream get_comm_stream() const;

    void configure_balanced(
            int max_cross_server_seeds = moonep::kProbeMaxCrossServerSeeds,
            int rho_numerator = moonep::kProbeRhoNumerator,
            int rho_denominator = moonep::kProbeRhoDenominator);

    void balanced_probe_reset();

    std::uint64_t balanced_probe_begin(int compute_kind);

    void balanced_probe_end(int compute_kind, std::uint64_t generation);

    moonep::ExpertPoolViews get_balanced_expert_pool_views() const;

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
               moonep::BalancedHandle, std::optional<EventHandle>>
    balanced_dispatch(const torch::Tensor& x, const torch::Tensor& x_scales,
                      const torch::Tensor& topk_idx,
                      const torch::Tensor& topk_weights,
                      const Config& config,
                      std::optional<EventHandle>& previous_event,
                      bool async, int compute_kind,
                      bool defer_weight_commit);

    std::tuple<torch::Tensor, std::optional<EventHandle>>
    balanced_combine(const torch::Tensor& x,
                     const moonep::BalancedHandle& handle,
                     const Config& config,
                     std::optional<EventHandle>& previous_event,
                     bool async, bool release_after_combine);

    std::tuple<torch::Tensor, std::optional<EventHandle>>
    balanced_dispatch_backward(
            const torch::Tensor& grad_out,
            const moonep::BalancedHandle& handle,
            const Config& config,
            std::optional<EventHandle>& previous_event,
            bool async);

    std::tuple<torch::Tensor, std::optional<EventHandle>>
    balanced_combine_backward(
            const torch::Tensor& exec_grad_x,
            const moonep::BalancedHandle& handle,
            const Config& config,
            std::optional<EventHandle>& previous_event,
            bool async);

    void register_balanced_expert_pools(
            const std::vector<torch::Tensor>& home_weight_shards,
            const std::vector<torch::Tensor>& replica_weight_shards,
            const std::vector<torch::Tensor>& home_grad_shards,
            const std::vector<torch::Tensor>& replica_grad_shards);

    std::optional<EventHandle>
    balanced_weight_stage(const moonep::BalancedHandle& handle,
                          std::optional<EventHandle>& previous_event,
                          bool async);

    std::optional<EventHandle>
    balanced_weight_commit(const moonep::BalancedHandle& handle,
                           std::optional<EventHandle>& previous_event,
                           bool async);

    std::optional<EventHandle>
    balanced_weight_sync(const moonep::BalancedHandle& handle,
                         std::optional<EventHandle>& previous_event,
                         bool async);

    std::optional<EventHandle>
    balanced_grad_reduce(const moonep::BalancedHandle& handle,
                         std::optional<EventHandle>& previous_event,
                         bool async);

    std::optional<EventHandle>
    balanced_finish_backward(const moonep::BalancedHandle& handle,
                             std::optional<EventHandle>& previous_event,
                             bool async);

    void sync(const std::vector<int>& device_ids, const std::vector<std::optional<pybind11::bytearray>>& all_gathered_handles, const std::optional<pybind11::bytearray>& root_unique_id_opt);

    void destroy();

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
    get_dispatch_layout(const torch::Tensor& topk_idx, int num_experts, std::optional<EventHandle>& previous_event,
                        bool async, bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
    intranode_dispatch(const torch::Tensor& x, const std::optional<torch::Tensor>& x_scales,
                       const std::optional<torch::Tensor>& topk_idx, const std::optional<torch::Tensor>& topk_weights,
                       const std::optional<torch::Tensor>& num_tokens_per_rank, const torch::Tensor& is_token_in_rank, const std::optional<torch::Tensor>& num_tokens_per_expert,
                       int cached_num_recv_tokens, const std::optional<torch::Tensor>& cached_rank_prefix_matrix, const std::optional<torch::Tensor>& cached_channel_prefix_matrix,
                       int expert_alignment, int num_worst_tokens, const Config& config,
                       std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    intranode_combine(const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
                      const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
                      const torch::Tensor& src_idx, const torch::Tensor& rank_prefix_matrix, const torch::Tensor& channel_prefix_matrix,
                      const torch::Tensor& send_head, const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_dispatch(const torch::Tensor& x, const std::optional<torch::Tensor>& x_scales,
                       const std::optional<torch::Tensor>& topk_idx, const std::optional<torch::Tensor>& topk_weights,
                       const std::optional<torch::Tensor>& num_tokens_per_rank, const std::optional<torch::Tensor>& num_tokens_per_rdma_rank,
                       const torch::Tensor& is_token_in_rank, const std::optional<torch::Tensor>& num_tokens_per_expert,
                       int cached_num_recv_tokens, int cached_num_rdma_recv_tokens,
                       const std::optional<torch::Tensor>& cached_rdma_channel_prefix_matrix, const std::optional<torch::Tensor>& cached_recv_rdma_rank_prefix_sum,
                       const std::optional<torch::Tensor>& cached_gbl_channel_prefix_matrix, const std::optional<torch::Tensor>& cached_recv_gbl_rank_prefix_sum,
                       int expert_alignment, const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_combine(const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
                      const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
                      const torch::Tensor& src_meta, const torch::Tensor& is_combined_token_in_rank,
                      const torch::Tensor& rdma_channel_prefix_matrix, const torch::Tensor& rdma_rank_prefix_sum, const torch::Tensor& gbl_channel_prefix_matrix,
                      const torch::Tensor& combined_rdma_head, const torch::Tensor& combined_nvl_head,
                      const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream);

    void clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx,
                         const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                         const std::optional<torch::Tensor>& dispatch_wait_recv_cost_stats,
                         int num_max_dispatch_tokens_per_rank, int num_experts,
                         bool use_fp8, bool round_scale, bool use_ue8m0,
                         bool async, bool return_recv_hook);

    std::tuple<torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_combine(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                        const torch::Tensor& src_info, const torch::Tensor& layout_range,
                        const std::optional<torch::Tensor>& combine_wait_recv_cost_stats,
                        int num_max_dispatch_tokens_per_rank, int num_experts,
                        bool use_logfmt, bool zero_copy, bool async, bool return_recv_hook,
                        const std::optional<torch::Tensor>& out = std::nullopt);

    torch::Tensor
    get_next_low_latency_combine_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) const;
};

} // namespace deep_ep
