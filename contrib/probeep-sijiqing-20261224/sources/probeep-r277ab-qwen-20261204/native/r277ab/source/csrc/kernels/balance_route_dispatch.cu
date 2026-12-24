// MUSA route-major balanced dispatch, block 3: single-server cross-rank IPC.
//
// Reuses the already-working intranode IPC buffer_ptrs layout (prefix matrix
// at the front of each peer buffer, then per-channel ring slots) but ships
// ProbeEP replica routes instead of DeepEP's one-token-one-home-rank traffic:
// each source token is written once per destination rank that owns at least
// one route_dst, and the receiver fans that hidden into every local exec_row
// encoded as dest*nvs+row.
//
// Constraints for mp_31 (fwq-shell musa-cuda-migration pitfalls 11, 19, 20):
//   - no TMA / mbarrier
//   - no while(true) + __all_sync CFG
//   - named barriers via EP_BAR_STATE, not bar.sync
//   - publish-before-wait, converged spin, clock64() in the wait body

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"
#include "buffer.cuh"

#ifndef DEEPEP_BALANCED_TOPK
#define DEEPEP_BALANCED_TOPK 8
#endif

namespace deep_ep::internode {
namespace {
constexpr int kTopK = DEEPEP_BALANCED_TOPK;
}

namespace {

__host__ __device__ __forceinline__ int
balance_bytes_per_token(int hidden_int4, int num_scales) {
    const int raw = hidden_int4 * static_cast<int>(sizeof(int4)) +
                    num_scales * static_cast<int>(sizeof(float)) +
                    kTopK * static_cast<int>(sizeof(int)) +
                    kTopK * static_cast<int>(sizeof(float)) +
                    static_cast<int>(sizeof(int));
    return (raw + 15) & ~15;
}

template <int kNumRanks>
__global__ void __launch_bounds__(256, 1)
balance_route_dispatch_kernel(
        int4* exec_x,
        float* exec_x_scales,
        float* exec_route_weight,
        int* recv_route_rows,
        int* recv_count,
        int* recv_src_meta,
        const int4* x,
        const float* x_scales,
        const int* route_dst,
        const float* route_weight,
        const bool* is_token_in_rank,
        int num_tokens, int hidden_int4, int num_scales,
        int scale_token_stride, int scale_hidden_stride, int nvs,
        void** buffer_ptrs, int rank,
        int num_max_send_tokens, int num_recv_buffer_tokens) {
    EP_BAR_STATE_DECLARE_AND_INIT();
    const int num_sms = static_cast<int>(gridDim.x);
    const int sm_id = static_cast<int>(blockIdx.x);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = get_lane_id();
    const bool is_sender = (sm_id % 2) == 0;
    EP_DEVICE_ASSERT(num_sms % 2 == 0);
    EP_DEVICE_ASSERT(kNumRanks <= 32);
    EP_DEVICE_ASSERT(kTopK <= 32);

    const int num_threads_per_rank = 256 / kNumRanks;
    const int num_channels = num_sms / 2;
    const int responsible_rank = thread_id / num_threads_per_rank;
    const int responsible_channel = sm_id / 2;
    const int warp_id_in_rank = (thread_id % num_threads_per_rank) / 32;
    const int num_warps_per_rank = num_threads_per_rank / 32;
    EP_DEVICE_ASSERT(num_threads_per_rank % 32 == 0);
    EP_DEVICE_ASSERT(responsible_rank < kNumRanks);

    const int bytes_per_token = balance_bytes_per_token(hidden_int4, num_scales);
    const int ints_per_token = bytes_per_token / static_cast<int>(sizeof(int));
    EP_DEVICE_ASSERT(bytes_per_token % static_cast<int>(sizeof(int4)) == 0);

    auto ptr = reinterpret_cast<void*>(
            static_cast<int8_t*>(buffer_ptrs[is_sender ? responsible_rank : rank]) +
            kNumRanks * kNumRanks * sizeof(int));
    const int target_rank = is_sender ? rank : responsible_rank;
    const int num_channels_total = num_channels * kNumRanks;
    const int channel_rank_offset = responsible_channel * kNumRanks + target_rank;

    auto channel_start_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_end_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_head_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_tail_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    auto channel_payload = Buffer<int>(
            ptr, num_channels_total * num_recv_buffer_tokens * ints_per_token,
            channel_rank_offset * num_recv_buffer_tokens * ints_per_token);

    if (is_sender) {
        int token_start_idx, token_end_idx;
        get_channel_task_range(num_tokens, num_channels, responsible_channel,
                               token_start_idx, token_end_idx);

        int cached_channel_tail_idx = 0;
        int cached_channel_head_idx = 0;
        int send_count = 0;
        // Local replicas are written by balance_local_scatter; skip the
        // self-rank IPC loop so recv_count only tracks remote tokens.
        const bool skip_self = (responsible_rank == rank);
        for (int token_idx = token_start_idx; token_idx < token_end_idx; ++token_idx) {
            if (skip_self)
                continue;
            if (!is_token_in_rank[token_idx * kNumRanks + responsible_rank])
                continue;
            ++send_count;
        }

        if (warp_id_in_rank == 0 && lane_id == 0) {
            const int start = 0;
            st_relaxed_sys_global(channel_start_offset.buffer(), -start - 1);
            st_relaxed_sys_global(channel_end_offset.buffer(), -send_count - 1);
        }
        __syncwarp();

        for (int token_idx = token_start_idx; token_idx < token_end_idx && !skip_self; ) {
            auto start_time = clock64();
            if (lane_id == 0) {
                while (true) {
                    cached_channel_head_idx =
                            ld_volatile_global(channel_head_idx.buffer());
                    const int used = cached_channel_tail_idx - cached_channel_head_idx;
                    if (num_recv_buffer_tokens - used >= num_max_send_tokens)
                        break;
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("balance_route_dispatch sender timeout rank=%d dst=%d ch=%d\n",
                               rank, responsible_rank, responsible_channel);
                        trap();
                    }
                }
            }
            cached_channel_head_idx = __shfl_sync(0xffffffff, cached_channel_head_idx, 0);

            int chunk_token_idx = 0;
            while (chunk_token_idx < num_max_send_tokens && token_idx < token_end_idx) {
                if (!is_token_in_rank[token_idx * kNumRanks + responsible_rank]) {
                    ++token_idx;
                    continue;
                }
                const int dst_slot_idx =
                        (cached_channel_tail_idx++) % num_recv_buffer_tokens;
                if (cached_channel_tail_idx % num_warps_per_rank == warp_id_in_rank) {
                    auto* slot = reinterpret_cast<uint8_t*>(
                            channel_payload.buffer() + dst_slot_idx * ints_per_token);
                    auto* dst_x = reinterpret_cast<int4*>(slot);
                    const auto* src_x = x + token_idx * hidden_int4;
                    UNROLLED_WARP_COPY(5, lane_id, hidden_int4, dst_x, src_x,
                                       ld_nc_global, st_na_global);

                    auto* dst_scales = reinterpret_cast<float*>(
                            dst_x + hidden_int4);
                    if (x_scales != nullptr && num_scales > 0) {
                        for (int i = lane_id; i < num_scales; i += 32) {
                            const auto offset = token_idx * scale_token_stride +
                                                i * scale_hidden_stride;
                            dst_scales[i] = ld_nc_global(x_scales + offset);
                        }
                    }
                    auto* dst_routes = reinterpret_cast<int*>(
                            dst_scales + num_scales);
                    auto* dst_weights = reinterpret_cast<float*>(
                            dst_routes + kTopK);
                    if (lane_id < kTopK) {
                        dst_routes[lane_id] = ld_nc_global(
                                route_dst + token_idx * kTopK + lane_id);
                        dst_weights[lane_id] = ld_nc_global(
                                route_weight + token_idx * kTopK + lane_id);
                    }
                    if (lane_id == 0)
                        reinterpret_cast<int*>(dst_weights + kTopK)[0] =
                                token_idx;
                }
                ++chunk_token_idx;
                ++token_idx;
            }

            EP_BAR_SYNC_EXPR(responsible_rank, num_threads_per_rank);
            if (warp_id_in_rank == 0 && lane_id == 0)
                st_release_sys_global(channel_tail_idx.buffer(),
                                      cached_channel_tail_idx);
        }
    } else {
        int start_offset = 0, end_offset = 0;
        {
            auto start_time = clock64();
            if (lane_id == 0) {
                while ((start_offset = ld_volatile_global(
                                channel_start_offset.buffer())) == 0) {
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("balance_route_dispatch recv prefix timeout rank=%d src=%d ch=%d\n",
                               rank, responsible_rank, responsible_channel);
                        trap();
                    }
                }
                while ((end_offset = ld_volatile_global(
                                channel_end_offset.buffer())) == 0) {
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("balance_route_dispatch recv end timeout rank=%d src=%d ch=%d\n",
                               rank, responsible_rank, responsible_channel);
                        trap();
                    }
                }
                start_offset = -start_offset - 1;
                end_offset = -end_offset - 1;
            }
        }
        start_offset = __shfl_sync(0xffffffff, start_offset, 0);
        end_offset = __shfl_sync(0xffffffff, end_offset, 0);
        int num_tokens_to_recv = end_offset - start_offset;

        __shared__ volatile int shared_tail[kNumRanks];
        int cached_head = 0, cached_tail = 0;
        while (num_tokens_to_recv > 0) {
            auto start_time = clock64();
            if ((thread_id % num_threads_per_rank) == 0) {
                while (true) {
                    cached_tail = ld_acquire_sys_global(channel_tail_idx.buffer());
                    if (cached_head != cached_tail) {
                        shared_tail[responsible_rank] = cached_tail;
                        break;
                    }
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("balance_route_dispatch recv data timeout rank=%d src=%d ch=%d remain=%d\n",
                               rank, responsible_rank, responsible_channel,
                               num_tokens_to_recv);
                        trap();
                    }
                }
            }
            EP_BAR_SYNC_EXPR(responsible_rank, num_threads_per_rank);
            cached_tail = shared_tail[responsible_rank];

            const int num_recv_tokens = cached_tail - cached_head;
            for (int chunk_idx = warp_id_in_rank; chunk_idx < num_recv_tokens;
                 chunk_idx += num_warps_per_rank) {
                const int token_idx_in_buffer =
                        (cached_head + chunk_idx) % num_recv_buffer_tokens;
                const auto* slot = reinterpret_cast<const uint8_t*>(
                        channel_payload.buffer() +
                        token_idx_in_buffer * ints_per_token);
                const auto* src_x = reinterpret_cast<const int4*>(slot);
                const auto* src_scales = reinterpret_cast<const float*>(
                        src_x + hidden_int4);
                const auto* src_routes = reinterpret_cast<const int*>(
                        src_scales + num_scales);
                const auto* src_weights = reinterpret_cast<const float*>(
                        src_routes + kTopK);
                const int src_token = ld_nc_global(
                        reinterpret_cast<const int*>(src_weights + kTopK));

                const int encoded = (lane_id < kTopK)
                        ? ld_nc_global(src_routes + lane_id) : 0;
                const int exec_row = encoded - rank * nvs;
                const bool is_local = lane_id < kTopK &&
                        static_cast<unsigned>(exec_row) <
                                static_cast<unsigned>(nvs);
                const unsigned local_mask =
                        __ballot_sync(0xffffffffu, is_local);

                int recv_token_idx = -1;
                if (lane_id == 0)
                    recv_token_idx = atomicAdd(recv_count, 1);
                recv_token_idx = __shfl_sync(0xffffffffu, recv_token_idx, 0);
                if (lane_id < kTopK && recv_route_rows != nullptr)
                    recv_route_rows[recv_token_idx * kTopK + lane_id] =
                            is_local ? exec_row : -1;
                if (lane_id == 0 && recv_src_meta != nullptr) {
                    recv_src_meta[recv_token_idx * 2] = responsible_rank;
                    recv_src_meta[recv_token_idx * 2 + 1] = src_token;
                }

                if (is_local)
                    exec_route_weight[exec_row] =
                            ld_nc_global(src_weights + lane_id);

                unsigned routes = local_mask;
                while (routes != 0) {
                    const int route = __ffs(static_cast<int>(routes)) - 1;
                    const int local_exec_row =
                            __shfl_sync(0xffffffffu, exec_row, route);
                    auto* dst_x = exec_x +
                            static_cast<int64_t>(local_exec_row) * hidden_int4;
                    UNROLLED_WARP_COPY(5, lane_id, hidden_int4, dst_x, src_x,
                                       ld_nc_global, st_na_global);
                    if (exec_x_scales != nullptr && num_scales > 0) {
                        for (int i = lane_id; i < num_scales; i += 32)
                            exec_x_scales[local_exec_row * num_scales + i] =
                                    ld_nc_global(src_scales + i);
                    }
                    routes &= routes - 1u;
                }
            }

            cached_head += num_recv_tokens;
            num_tokens_to_recv -= num_recv_tokens;
            EP_BAR_SYNC_EXPR(responsible_rank, num_threads_per_rank);
            if (warp_id_in_rank == num_warps_per_rank - 1 && lane_id == 0)
                st_relaxed_sys_global(channel_head_idx.buffer(), cached_head);
        }

        (void)sm_id;
    }
}

}  // namespace

void balance_route_dispatch(
        void* exec_x, float* exec_x_scales, float* exec_route_weight,
        int* recv_route_rows, int* recv_count, int* recv_src_meta,
        const void* x, const float* x_scales, const int* route_dst,
        const float* route_weight,
        const bool* is_token_in_rank, int num_tokens, int hidden_int4,
        int num_scales, int scale_token_stride, int scale_hidden_stride,
        int nvs, void** buffer_ptrs, int rank, int num_ranks,
        cudaStream_t stream, int num_sms, int num_max_send_tokens,
        int num_recv_buffer_tokens) {
    constexpr int kNumThreads = 256;
    EP_HOST_ASSERT(num_sms % 2 == 0);
    EP_HOST_ASSERT(num_ranks == 2 || num_ranks == 4 || num_ranks == 8);
    EP_HOST_ASSERT(num_max_send_tokens > 0);
    EP_HOST_ASSERT(num_recv_buffer_tokens > 0);
    SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);
#define BALANCE_ROUTE_DISPATCH_CASE(ranks) { \
    LAUNCH_KERNEL(&cfg, (balance_route_dispatch_kernel<ranks>), \
        reinterpret_cast<int4*>(exec_x), exec_x_scales, exec_route_weight, \
        recv_route_rows, recv_count, recv_src_meta, \
        reinterpret_cast<const int4*>(x), x_scales, route_dst, route_weight, \
        is_token_in_rank, num_tokens, \
        hidden_int4, num_scales, scale_token_stride, scale_hidden_stride, nvs, \
        buffer_ptrs, rank, num_max_send_tokens, num_recv_buffer_tokens); \
} break
    SWITCH_RANKS(BALANCE_ROUTE_DISPATCH_CASE);
#undef BALANCE_ROUTE_DISPATCH_CASE
}

}  // namespace deep_ep::internode
