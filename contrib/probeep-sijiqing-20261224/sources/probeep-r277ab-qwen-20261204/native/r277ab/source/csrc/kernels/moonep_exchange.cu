#include "configs.cuh"
#include "../moonep_runtime.hpp"
#include "exception.cuh"
#include "launch.cuh"
#include "moonep_exchange.cuh"

namespace deep_ep::moonep {

namespace {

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

__global__ void begin_probe_compute_kernel(ProbeLocalState* state, int kind,
                                           std::uint64_t generation) {
    if (threadIdx.x != 0 || generation == 0)
        return;
    wait_probe_slot_reusable(state, kind, generation);
    auto* sample = probe_sample(state, kind, generation);
    atomicExch(&sample->valid_mask, 0u);
    __threadfence_system();
    sample->compute_start_ns = globaltimer_ns();
    sample->network_start_ns = 0;
    sample->compute_ns = 0;
    sample->network_ns = 0;
    for (int server = 0; server < kNumServers; ++server)
        sample->dispatch_bytes[server] = 0;
    sample->network_bytes = 0;
    sample->current_weight_network_ns = 0;
    sample->current_weight_bytes = 0;
    sample->planned_compute_routes = kind == kMoeProbe ?
            state->pending_moe_compute_routes : 0;
    sample->reserved = 0;
    __threadfence_system();
    atomicExch(reinterpret_cast<unsigned long long*>(&sample->generation),
               static_cast<unsigned long long>(generation));
}

__global__ void end_probe_compute_kernel(ProbeLocalState* state, int kind,
                                         std::uint64_t generation) {
    if (threadIdx.x != 0 || generation == 0)
        return;
    auto* sample = probe_sample(state, kind, generation);
    if (sample->generation != generation)
        return;
    const auto elapsed = globaltimer_ns() - sample->compute_start_ns;
    sample->compute_ns = elapsed;
    __threadfence_system();
    atomicOr(&sample->valid_mask, kProbeComputeValid);
    publish_probe_if_complete(state, kind, generation);
}

__global__ void begin_probe_network_kernel(ProbeLocalState* state, int kind,
                                           std::uint64_t generation) {
    if (threadIdx.x != 0 || generation == 0)
        return;
    auto* sample = probe_sample(state, kind, generation);
    while (atomicAdd(
                   reinterpret_cast<unsigned long long*>(&sample->generation),
                   0ull) < generation)
        __nanosleep(64);
    if (sample->generation != generation)
        return;
    sample->network_start_ns = globaltimer_ns();
}

} // namespace

void begin_probe_compute(ProbeLocalState* state, int kind,
                         std::uint64_t generation, cudaStream_t stream) {
    SETUP_LAUNCH_CONFIG(1, 1, stream);
    LAUNCH_KERNEL(&cfg, begin_probe_compute_kernel, state, kind, generation);
}

void end_probe_compute(ProbeLocalState* state, int kind,
                       std::uint64_t generation, cudaStream_t stream) {
    SETUP_LAUNCH_CONFIG(1, 1, stream);
    LAUNCH_KERNEL(&cfg, end_probe_compute_kernel, state, kind, generation);
}

void begin_probe_network(ProbeLocalState* state, int kind,
                         std::uint64_t generation, cudaStream_t stream) {
    SETUP_LAUNCH_CONFIG(1, 1, stream);
    LAUNCH_KERNEL(&cfg, begin_probe_network_kernel, state, kind, generation);
}

} // namespace deep_ep::moonep
