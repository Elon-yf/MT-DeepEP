// MUSA route-major balanced combine, single-server IPC reverse path.
//
// launch_precombine_bf16 first reduces replica exec_y rows into one hidden
// per received transport token. This kernel then ships that hidden plus the
// original source token index back to the source rank over the existing
// intranode IPC ring. Remote rows use atomic accumulation because one source
// token may have landed on several destination ranks; the local row has unique
// ownership and uses a direct store.
//
// Same mp_31 constraints as balance_route_dispatch.cu.

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"
#include "buffer.cuh"

#include <cuda_bf16.h>

#ifndef DEEPEP_BALANCED_TOPK
#define DEEPEP_BALANCED_TOPK 8
#endif

namespace deep_ep::internode {
namespace {
constexpr int kTopK = DEEPEP_BALANCED_TOPK;
}

namespace {

__host__ __device__ __forceinline__ int
balance_combine_ints_per_token(int hidden_int4) {
    const int raw = hidden_int4 * static_cast<int>(sizeof(int4)) +
                    static_cast<int>(sizeof(int));  // src token idx
    return ((raw + 15) & ~15) / static_cast<int>(sizeof(int));
}

// One route-major transport row represents all expert routes for one
// source-token/destination-rank pair. Local rows are unique by construction;
// The remote row can collide with other remote ranks, so the general path uses
// atomic accumulation. In the two-rank specialization there is only one
// remote writer per source token, so both sides can use plain stores.
template <bool kDirectStore>
__device__ __forceinline__ void combine_bf16_row(float* __restrict__ dst,
                                                  const int4* __restrict__ src,
                                                  int hidden_int4,
                                                  int lane_id) {
    for (int col = lane_id; col < hidden_int4; col += 32) {
        const int4 packed = ld_nc_global(src + col);
        const auto* pairs =
                reinterpret_cast<const __nv_bfloat162*>(&packed);
        if constexpr (kDirectStore) {
            const float2 v0 = __bfloat1622float2(pairs[0]);
            const float2 v1 = __bfloat1622float2(pairs[1]);
            const float2 v2 = __bfloat1622float2(pairs[2]);
            const float2 v3 = __bfloat1622float2(pairs[3]);
            const float4 lo = {v0.x, v0.y, v1.x, v1.y};
            const float4 hi = {v2.x, v2.y, v3.x, v3.y};
            auto* out = reinterpret_cast<float4*>(dst + col * 8);
            out[0] = lo;
            out[1] = hi;
            continue;
        }
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 value = __bfloat1622float2(pairs[pair]);
            const int offset = col * 8 + pair * 2;
            atomicAdd(dst + offset, value.x);
            atomicAdd(dst + offset + 1, value.y);
        }
    }
}

__device__ __forceinline__ void combine_bf16_row_direct(
        int4* __restrict__ dst,
        const int4* __restrict__ src,
        int hidden_int4,
        int lane_id) {
    for (int col = lane_id; col < hidden_int4; col += 32)
        dst[col] = ld_nc_global(src + col);
}

template <int kNumRanks>
__global__ void __launch_bounds__(256, 1)
balance_route_combine_kernel(
        float* combined_acc,
        float* local_acc,
        const int4* transport_y,
        const int* recv_src_meta,
        const int* recv_count,
        int hidden_int4,
        void** buffer_ptrs, int rank,
        int num_max_send_tokens, int num_recv_buffer_tokens,
        std::int64_t direct_acc_offset) {
    EP_BAR_STATE_DECLARE_AND_INIT();
    const int num_sms = static_cast<int>(gridDim.x);
    const int sm_id = static_cast<int>(blockIdx.x);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = get_lane_id();
    const bool is_sender = (sm_id % 2) == 0;
    EP_DEVICE_ASSERT(num_sms % 2 == 0);
    EP_DEVICE_ASSERT(kNumRanks <= 32);
    (void)kTopK;

    const int num_threads_per_rank = 256 / kNumRanks;
    const int num_channels = num_sms / 2;
    const int responsible_rank = thread_id / num_threads_per_rank;
    const int responsible_channel = sm_id / 2;
    const int warp_id_in_rank = (thread_id % num_threads_per_rank) / 32;
    const int num_warps_per_rank = num_threads_per_rank / 32;
    EP_DEVICE_ASSERT(num_threads_per_rank % 32 == 0);
    EP_DEVICE_ASSERT(responsible_rank < kNumRanks);

    const int ints_per_token = balance_combine_ints_per_token(hidden_int4);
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

    const int num_recv = recv_count != nullptr ? *recv_count : 0;

    // For two ranks, each source token has at most one remote destination.
    // Write the precombined row directly into the source rank's symmetric
    // accumulation region and skip the intermediate payload ring entirely.
    // The host inserts an IPC barrier after this kernel before finalization.
    if (kNumRanks == 2 && direct_acc_offset > 0) {
        if (!is_sender)
            return;
        for (int row = responsible_channel +
                                  warp_id_in_rank * num_channels;
             row < num_recv;
             row += num_channels * num_warps_per_rank) {
            const int src_rank = recv_src_meta[row * 2];
            const int src_token = recv_src_meta[row * 2 + 1];
            const auto* src_x = transport_y +
                    static_cast<int64_t>(row) * hidden_int4;
            int4* dst = nullptr;
            if (src_rank == rank && responsible_rank == rank) {
                dst = reinterpret_cast<int4*>(local_acc) +
                        static_cast<int64_t>(src_token) * hidden_int4;
            } else if (src_rank == responsible_rank) {
                auto* peer_base = reinterpret_cast<std::uint8_t*>(
                        buffer_ptrs[responsible_rank]);
                dst = reinterpret_cast<int4*>(peer_base + direct_acc_offset) +
                        static_cast<int64_t>(src_token) * hidden_int4;
            } else {
                continue;
            }
            combine_bf16_row_direct(dst, src_x, hidden_int4, lane_id);
        }
        // Fence on the writing threads before the following kernel signals
        // completion to peers. MUSA system fences are per issuing thread, so
        // every lane that may have copied row data participates.
        __threadfence_system();
        return;
    }

    if (is_sender) {
        // Channel partitioning is only a send-side load split. Every sender
        // still has to scan the whole recv_count prefix because recv rows are
        // filled by concurrent atomics, not by channel order.
        const int token_start_idx = 0;
        const int token_end_idx = num_recv;

        int send_count = 0;
        const bool skip_self = (responsible_rank == rank);
        for (int row = token_start_idx; row < token_end_idx; ++row) {
            if ((row % num_channels) != responsible_channel)
                continue;
            if (skip_self)
                continue;
            const int src_rank = recv_src_meta[row * 2];
            if (src_rank == responsible_rank)
                ++send_count;
        }
        // Local replicas never left this rank. Fold them into local_acc
        // here so combine does not wait on a self-IPC ring that dispatch
        // never populated.
        if (skip_self) {
            // Rows for one channel are interleaved by num_channels. Start at
            // this warp's residue and stride over the other warps in the rank
            // group, so each local row is inspected exactly once.
            for (int row = responsible_channel +
                                  warp_id_in_rank * num_channels;
                 row < token_end_idx;
                 row += num_channels * num_warps_per_rank) {
                const int src_rank = recv_src_meta[row * 2];
                if (src_rank != rank)
                    continue;
                int src_token = 0;
                if (lane_id == 0)
                    src_token = recv_src_meta[row * 2 + 1];
                src_token = __shfl_sync(0xffffffff, src_token, 0);
                const auto* src_x = transport_y +
                        static_cast<int64_t>(row) * hidden_int4;
                float* dst = local_acc +
                        static_cast<int64_t>(src_token) * hidden_int4 * 8;
                combine_bf16_row<true>(dst, src_x, hidden_int4, lane_id);
            }
        }

        if (warp_id_in_rank == 0 && lane_id == 0) {
            st_relaxed_sys_global(channel_start_offset.buffer(), -0 - 1);
            st_relaxed_sys_global(channel_end_offset.buffer(), -send_count - 1);
        }
        __syncwarp();

        int cached_tail = 0, cached_head = 0;
        for (int row = token_start_idx; row < token_end_idx; ) {
            auto start_time = clock64();
            if (lane_id == 0) {
                while (true) {
                    cached_head = ld_volatile_global(channel_head_idx.buffer());
                    const int used = cached_tail - cached_head;
                    if (num_recv_buffer_tokens - used >= num_max_send_tokens)
                        break;
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("balance_route_combine sender timeout rank=%d dst=%d\n",
                               rank, responsible_rank);
                        trap();
                    }
                }
            }
            cached_head = __shfl_sync(0xffffffff, cached_head, 0);

            int chunk = 0;
            while (chunk < num_max_send_tokens && row < token_end_idx) {
                if ((row % num_channels) != responsible_channel || skip_self) {
                    ++row;
                    continue;
                }
                const int src_rank = recv_src_meta[row * 2];
                if (src_rank != responsible_rank) {
                    ++row;
                    continue;
                }
                const int src_token = recv_src_meta[row * 2 + 1];
                const int dst_slot = (cached_tail++) % num_recv_buffer_tokens;
                if (cached_tail % num_warps_per_rank == warp_id_in_rank) {
                    auto* slot = reinterpret_cast<uint8_t*>(
                            channel_payload.buffer() + dst_slot * ints_per_token);
                    auto* dst_x = reinterpret_cast<int4*>(slot);
                    const auto* src_x = transport_y +
                            static_cast<int64_t>(row) * hidden_int4;
                    UNROLLED_WARP_COPY(5, lane_id, hidden_int4, dst_x, src_x,
                                       ld_nc_global, st_na_global);
                    if (lane_id == 0)
                        reinterpret_cast<int*>(dst_x + hidden_int4)[0] = src_token;
                }
                ++chunk;
                ++row;
            }
            EP_BAR_SYNC_EXPR(responsible_rank, num_threads_per_rank);
            if (warp_id_in_rank == 0 && lane_id == 0)
                st_release_sys_global(channel_tail_idx.buffer(), cached_tail);
        }
    } else {
        int start_offset = 0, end_offset = 0;
        auto start_time = clock64();
        if (lane_id == 0) {
            while ((start_offset = ld_volatile_global(
                            channel_start_offset.buffer())) == 0) {
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf("balance_route_combine recv prefix timeout rank=%d src=%d\n",
                           rank, responsible_rank);
                    trap();
                }
            }
            while ((end_offset = ld_volatile_global(
                            channel_end_offset.buffer())) == 0) {
                if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                    printf("balance_route_combine recv end timeout rank=%d src=%d\n",
                           rank, responsible_rank);
                    trap();
                }
            }
            start_offset = -start_offset - 1;
            end_offset = -end_offset - 1;
        }
        start_offset = __shfl_sync(0xffffffff, start_offset, 0);
        end_offset = __shfl_sync(0xffffffff, end_offset, 0);
        int remain = end_offset - start_offset;
        __shared__ volatile int shared_tail[kNumRanks];
        int cached_head = 0, cached_tail = 0;
        while (remain > 0) {
            start_time = clock64();
            if ((thread_id % num_threads_per_rank) == 0) {
                while (true) {
                    cached_tail = ld_acquire_sys_global(channel_tail_idx.buffer());
                    if (cached_head != cached_tail) {
                        shared_tail[responsible_rank] = cached_tail;
                        break;
                    }
                    if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                        printf("balance_route_combine recv data timeout rank=%d src=%d remain=%d\n",
                               rank, responsible_rank, remain);
                        trap();
                    }
                }
            }
            EP_BAR_SYNC_EXPR(responsible_rank, num_threads_per_rank);
            cached_tail = shared_tail[responsible_rank];
            const int nrecv = cached_tail - cached_head;
            for (int chunk = warp_id_in_rank; chunk < nrecv; chunk += num_warps_per_rank) {
                const int token_idx_in_buffer =
                        (cached_head + chunk) % num_recv_buffer_tokens;
                const auto* slot = reinterpret_cast<const uint8_t*>(
                        channel_payload.buffer() +
                        token_idx_in_buffer * ints_per_token);
                const auto* src_x = reinterpret_cast<const int4*>(slot);
                int src_token = 0;
                if (lane_id == 0)
                    src_token = ld_nc_global(
                            reinterpret_cast<const int*>(src_x + hidden_int4));
                src_token = __shfl_sync(0xffffffff, src_token, 0);
                float* dst = combined_acc +
                        static_cast<int64_t>(src_token) * hidden_int4 * 8;
                combine_bf16_row<(kNumRanks == 2)>(
                        dst, src_x, hidden_int4, lane_id);
            }
            cached_head += nrecv;
            remain -= nrecv;
            EP_BAR_SYNC_EXPR(responsible_rank, num_threads_per_rank);
            if (warp_id_in_rank == num_warps_per_rank - 1 && lane_id == 0)
                st_relaxed_sys_global(channel_head_idx.buffer(), cached_head);
        }
    }
}

template <int kNumRanks>
__global__ void __launch_bounds__(256, 1)
balance_route_combine_direct_kernel(
        int4* local_acc,
        const int4* transport_y,
        const int* recv_src_meta,
        const int* recv_count,
        void** buffer_ptrs, int rank, int num_channels,
        int hidden_int4, std::int64_t direct_acc_offset) {
    static_assert(kNumRanks == 2, "direct combine currently targets two ranks");
    const int thread_id = static_cast<int>(threadIdx.x);
    const int lane_id = get_lane_id();
    const int responsible_channel = static_cast<int>(blockIdx.x);
    const int num_threads_per_rank = 256 / kNumRanks;
    const int responsible_rank = thread_id / num_threads_per_rank;
    const int warp_id_in_rank =
            (thread_id % num_threads_per_rank) / 32;
    const int num_warps_per_rank = num_threads_per_rank / 32;
    EP_DEVICE_ASSERT(responsible_channel < num_channels);
    EP_DEVICE_ASSERT(responsible_rank < kNumRanks);

    const int num_recv = recv_count != nullptr ? *recv_count : 0;
    for (int row = responsible_channel +
                  warp_id_in_rank * num_channels;
         row < num_recv;
         row += num_channels * num_warps_per_rank) {
        const int src_rank = recv_src_meta[row * 2];
        const int src_token = recv_src_meta[row * 2 + 1];
        const auto* src_x = transport_y +
                static_cast<int64_t>(row) * hidden_int4;
        int4* dst = nullptr;
        if (src_rank == rank && responsible_rank == rank) {
            // The local contribution never crosses IPC.
            dst = local_acc +
                    static_cast<int64_t>(src_token) * hidden_int4;
        } else if (src_rank == responsible_rank) {
            auto* peer_base = reinterpret_cast<std::uint8_t*>(
                    buffer_ptrs[responsible_rank]);
            dst = reinterpret_cast<int4*>(peer_base + direct_acc_offset) +
                    static_cast<int64_t>(src_token) * hidden_int4;
        } else {
            continue;
        }

        combine_bf16_row_direct(dst, src_x, hidden_int4, lane_id);
    }
    // Each lane may have written a different hidden slice into local or
    // peer accumulation memory. MUSA system fences are per issuing thread,
    // so all writers must publish their own stores before peer completion.
    __threadfence_system();
}

}  // namespace

void balance_route_combine(
        void* combined_acc, void* local_acc, const void* transport_y,
        const int* recv_src_meta,
        const int* recv_count, int num_tokens, int hidden_int4,
        void** buffer_ptrs, int rank, int num_ranks, cudaStream_t stream,
        int num_sms, int num_max_send_tokens, int num_recv_buffer_tokens,
        std::int64_t direct_acc_offset) {
    constexpr int kNumThreads = 256;
    EP_HOST_ASSERT(num_sms % 2 == 0);
    EP_HOST_ASSERT(num_ranks == 2 || num_ranks == 4 || num_ranks == 8);
    (void)num_tokens;
    SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);
    if (direct_acc_offset > 0 && num_ranks == 2) {
        SETUP_LAUNCH_CONFIG(num_sms / 2, kNumThreads, stream);
        LAUNCH_KERNEL(&cfg, (balance_route_combine_direct_kernel<2>),
            reinterpret_cast<int4*>(local_acc), reinterpret_cast<const int4*>(transport_y), recv_src_meta,
            recv_count, buffer_ptrs, rank, num_sms / 2, hidden_int4,
            direct_acc_offset);
        return;
    }
#define BALANCE_ROUTE_COMBINE_CASE(ranks) { \
    LAUNCH_KERNEL(&cfg, (balance_route_combine_kernel<ranks>), \
        reinterpret_cast<float*>(combined_acc), \
        reinterpret_cast<float*>(local_acc), \
        reinterpret_cast<const int4*>(transport_y), recv_src_meta, \
        recv_count, hidden_int4, buffer_ptrs, rank, \
        num_max_send_tokens, num_recv_buffer_tokens, direct_acc_offset); \
} break
    SWITCH_RANKS(BALANCE_ROUTE_COMBINE_CASE);
#undef BALANCE_ROUTE_COMBINE_CASE
}

}  // namespace deep_ep::internode
