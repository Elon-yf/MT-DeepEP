#pragma once

#include <cstdint>

#include "../moonep_runtime.hpp"

namespace deep_ep::moonep {

#if defined(__CUDACC__) || defined(__MUSACC__)
__device__ __forceinline__ ProbeSample* probe_sample(
        ProbeLocalState* state, int kind, std::uint64_t generation) {
    return &state->samples[kind][generation % kProbeRingSlots];
}

__device__ __forceinline__ void lock_latest_probe(
        ProbeLocalState* state, int kind) {
    while (atomicCAS(&state->latest_lock[kind], 0u, 1u) != 0u)
        __nanosleep(64);
}

__device__ __forceinline__ void unlock_latest_probe(
        ProbeLocalState* state, int kind) {
    __threadfence_system();
    atomicExch(&state->latest_lock[kind], 0u);
}

__device__ __forceinline__ void publish_probe_if_complete(
        ProbeLocalState* state, int kind, std::uint64_t generation) {
    auto* sample = probe_sample(state, kind, generation);
    if (sample->generation != generation ||
        atomicAdd(&sample->valid_mask, 0u) != kProbeComplete)
        return;

    lock_latest_probe(state, kind);
    if (generation > state->latest_generation[kind]) {
        ProbeObservation observation{};
        observation.compute_ns = sample->compute_ns;
        observation.network_ns = sample->network_ns;
        observation.generation = generation;
        observation.valid = kProbeComplete;
        for (int server = 0; server < kNumServers; ++server)
            observation.dispatch_bytes[server] = sample->dispatch_bytes[server];
        observation.network_bytes = sample->network_bytes;
        observation.weight_network_ns = state->weight_network_ns[kind];
        observation.weight_bytes = state->weight_bytes[kind];
        observation.current_weight_network_ns =
                sample->current_weight_network_ns;
        observation.current_weight_bytes = sample->current_weight_bytes;
        observation.planned_compute_routes = sample->planned_compute_routes;
        state->latest_complete[kind] = observation;
        __threadfence_system();
        atomicExch(
                reinterpret_cast<unsigned long long*>(
                        &state->latest_generation[kind]),
                static_cast<unsigned long long>(generation));
    }
    unlock_latest_probe(state, kind);
}

__device__ __forceinline__ void wait_probe_slot_reusable(
        ProbeLocalState* state, int kind, std::uint64_t generation) {
    auto* sample = probe_sample(state, kind, generation);
    const auto previous_generation = static_cast<std::uint64_t>(atomicAdd(
            reinterpret_cast<unsigned long long*>(&sample->generation), 0ull));
    if (previous_generation == 0)
        return;

    while (atomicAdd(&sample->valid_mask, 0u) != kProbeComplete ||
           static_cast<std::uint64_t>(atomicAdd(
                   reinterpret_cast<unsigned long long*>(
                           &state->latest_generation[kind]),
                   0ull)) < previous_generation)
        __nanosleep(64);
}

__device__ __forceinline__ ProbeObservation latest_complete_probe(
        const ProbeLocalState* state, int kind) {
    auto* mutable_state = const_cast<ProbeLocalState*>(state);
    lock_latest_probe(mutable_state, kind);
    const auto observation = state->latest_complete[kind];
    unlock_latest_probe(mutable_state, kind);
    return observation;
}
#endif

void begin_probe_compute(ProbeLocalState* state, int kind,
                         std::uint64_t generation, cudaStream_t stream);
void end_probe_compute(ProbeLocalState* state, int kind,
                       std::uint64_t generation, cudaStream_t stream);
void begin_probe_network(ProbeLocalState* state, int kind,
                         std::uint64_t generation, cudaStream_t stream);
} // namespace deep_ep::moonep
