#pragma once

#include "moonep_runtime.hpp"

#include <torch/types.h>

#include <cstdint>
#include <tuple>

namespace deep_ep::moonep {

// Expert storage is part of every rank's CUDA-IPC allocation. Home capacity
// follows the selected EP topology; replica capacity follows the planner.
inline constexpr std::int64_t kExpertPoolHomeSlots = kLocalExperts;
inline constexpr std::int64_t kExpertPoolReplicaSlots = kReplicaSlots;
inline constexpr std::int64_t kExpertPoolBanks = kExpertBanks;
inline constexpr std::int64_t kExpertPoolSlotsPerBank =
        kExpertPoolHomeSlots + kExpertPoolReplicaSlots;
inline constexpr std::int64_t kExpertPoolSlots =
        kExpertPoolBanks * kExpertPoolSlotsPerBank;
inline constexpr std::int64_t kExpertPoolHidden = kHidden;
inline constexpr std::int64_t kExpertPoolIntermediate = kExpertIntermediate;
inline constexpr std::int64_t kExpertPoolAlignment = 256;

inline constexpr std::int64_t kExpertPoolElementsPerSlot =
        kExpertPoolHidden * kExpertPoolIntermediate;
inline constexpr std::int64_t kExpertPoolWeightShardBytes =
        kExpertPoolSlots * kExpertPoolElementsPerSlot * 2;
inline constexpr std::int64_t kExpertPoolGradShardBytes =
        kExpertPoolSlots * kExpertPoolElementsPerSlot * 4;

inline constexpr std::int64_t kExpertPoolGateWeightOffset = 0;
inline constexpr std::int64_t kExpertPoolUpWeightOffset =
        kExpertPoolGateWeightOffset + kExpertPoolWeightShardBytes;
inline constexpr std::int64_t kExpertPoolDownWeightOffset =
        kExpertPoolUpWeightOffset + kExpertPoolWeightShardBytes;
inline constexpr std::int64_t kExpertPoolGateGradOffset =
        kExpertPoolDownWeightOffset + kExpertPoolWeightShardBytes;
inline constexpr std::int64_t kExpertPoolUpGradOffset =
        kExpertPoolGateGradOffset + kExpertPoolGradShardBytes;
inline constexpr std::int64_t kExpertPoolDownGradOffset =
        kExpertPoolUpGradOffset + kExpertPoolGradShardBytes;
inline constexpr std::int64_t kExpertPoolBytes =
        kExpertPoolDownGradOffset + kExpertPoolGradShardBytes;
#if defined(PROBEEP_MUSA_INFERENCE_ONLY)
inline constexpr std::int64_t kExpertPoolInferenceBytes =
        kExpertPoolDownWeightOffset + kExpertPoolWeightShardBytes;
#else
inline constexpr std::int64_t kExpertPoolInferenceBytes = kExpertPoolBytes;
#endif

#if defined(PROBEEP_MUSA_BUILD)
#if defined(PROBEEP_MUSA_DIRECT_COMBINE)
inline constexpr bool kMusaDirectCombine = kWorldSize == 2;
#else
inline constexpr bool kMusaDirectCombine = false;
#endif
// Two-rank MUSA combine writes remote reductions directly into the peer IPC
// allocation. Keep this region after the expert pool to preserve all existing
// transport and weight offsets.
inline constexpr std::int64_t kMusaCombineAccPoolOffset =
        (kExpertPoolInferenceBytes + 255) / 256 * 256;
inline constexpr std::int64_t kMusaCombineAccOffset =
        kIpcPlanReserveBytes + kMusaCombineAccPoolOffset;
inline constexpr std::int64_t kMusaCombineAccElements =
        static_cast<std::int64_t>(kMaxTokensPerRank) * kHidden;
inline constexpr std::int64_t kMusaCombineAccBytes =
        kMusaCombineAccElements * sizeof(float);
inline constexpr std::int64_t kMusaCombineAccTailBytes =
        kMusaCombineAccOffset + (kMusaDirectCombine ? kMusaCombineAccBytes : 0);
#endif

static_assert(kExpertPoolHomeSlots * kWorldSize == kNumExperts);
static_assert(kExpertPoolBytes % kExpertPoolAlignment == 0);

// The returned views do not own memory.  local_base is the beginning of the
// rank's CUDA-IPC allocation and pool_offset is the byte offset immediately
// after the normal NVL transport extent and IpcPlanReserve.
//
// Every returned tensor is [bank, local+replica, ...]. PP=2 assigns one bank
// to each microbatch, so K1 never overwrites weights still consumed by E0.
using ExpertPoolViews = std::tuple<
        torch::Tensor, torch::Tensor, torch::Tensor,
        torch::Tensor, torch::Tensor, torch::Tensor>;

ExpertPoolViews make_expert_pool_views(
        void* local_base, std::int64_t pool_offset, int device_id);

}  // namespace deep_ep::moonep
