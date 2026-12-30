import os
import subprocess
import setuptools
import importlib

from pathlib import Path

# MUSA builds use the vendor's extension builder, which supplies the MUSA
# compiler flags and architecture selection.
_MUSA_BUILD = os.getenv('PROBEEP_MUSA_BUILD', '0') == '1'
_MUSA_MTSHMEM = _MUSA_BUILD and os.getenv('PROBEEP_MUSA_ENABLE_MTSHMEM', '0') == '1'
if _MUSA_BUILD:
    from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension as CUDAExtension
else:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension


# Wheel specific: the wheels only include the soname of the host library `libnvshmem_host.so.X`
def get_nvshmem_host_lib_name(base_dir):
    path = Path(base_dir).joinpath('lib')
    for file in path.rglob('libnvshmem_host.so.*'):
        return file.name
    raise ModuleNotFoundError('libnvshmem_host.so not found')


if __name__ == '__main__':
    disable_nvshmem = False
    nvshmem_dir = os.getenv('NVSHMEM_DIR', None)
    nvshmem_host_lib = 'libnvshmem_host.so'
    if _MUSA_MTSHMEM:
        # MUSA ships the NVSHMEM-compatible mtshmem headers and prebuilt
        # device archive. Keep this opt-in because the regular MUSA build
        # intentionally excludes the internode/TMA translation units.
        nvshmem_dir = os.getenv('MTSHMEM_DIR', '/usr/local/mtshmem')
        nvshmem_host_lib = 'libnvshmem_host.a'
        disable_nvshmem = False
    elif nvshmem_dir is None:
        try:
            nvshmem_dir = importlib.util.find_spec("nvidia.nvshmem").submodule_search_locations[0]
            nvshmem_host_lib = get_nvshmem_host_lib_name(nvshmem_dir)
            import nvidia.nvshmem as nvshmem
        except (ModuleNotFoundError, AttributeError, IndexError):
            print('Warning: `NVSHMEM_DIR` is not specified, and the NVSHMEM module is not installed. All internode and low-latency features are disabled\n')
            disable_nvshmem = True
    else:
        disable_nvshmem = False

    if not disable_nvshmem:
        assert os.path.exists(nvshmem_dir), f'The specified NVSHMEM directory does not exist: {nvshmem_dir}'

    cxx_flags = ['-O3', '-Wno-deprecated-declarations', '-Wno-unused-variable',
                 '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes']
    if _MUSA_BUILD and os.getenv('PROBEEP_MUSA_PLANNER_ONLY') == '1':
        cxx_flags += ['-ffp-contract=off', '-fno-fast-math']
    nvcc_flags = ['-O3', '-Xcompiler', '-O3']
    balanced_num_servers = int(os.getenv('NUM_NODES', '2'))
    if balanced_num_servers not in (1, 2, 4, 8):
        raise ValueError('NUM_NODES must be one of 1, 2, 4, 8')
    balanced_num_experts = int(os.getenv('NUM_EXPERTS', '256'))
    balanced_topk = int(os.getenv('TOP_K', '8'))
    if balanced_topk != 8 and not (_MUSA_BUILD and os.getenv('PROBEEP_MUSA_PLANNER_ONLY') == '1'):
        raise ValueError('non-default TOP_K is supported only by the standalone MUSA planner')
    if not 0 < balanced_topk <= min(balanced_num_experts, 32):
        raise ValueError('TOP_K must be in 1..min(NUM_EXPERTS, 32)')
    balanced_hidden = int(os.getenv('HIDDEN', '7168'))
    balanced_intermediate = int(os.getenv('FFN_INTERMEDIATE', '2048'))
    balanced_world_size = balanced_num_servers * 8
    if (balanced_num_experts < 32 or balanced_num_experts > 256 or
            balanced_num_experts % 32):
        raise ValueError('NUM_EXPERTS must be 32..256 and divisible by 32')
    if balanced_num_experts % balanced_world_size:
        raise ValueError('NUM_EXPERTS must be divisible by NUM_NODES * 8')
    if balanced_hidden <= 0 or balanced_hidden % 128:
        raise ValueError('HIDDEN must be positive and divisible by 128')
    if balanced_intermediate <= 0:
        raise ValueError('FFN_INTERMEDIATE must be positive')
    balanced_max_tokens = int(os.getenv('MAX_TOKENS_PER_RANK', '4096'))
    if balanced_max_tokens <= 0:
        raise ValueError('MAX_TOKENS_PER_RANK must be positive')
    balanced_flags = [
        f'-DDEEPEP_BALANCED_NUM_SERVERS={balanced_num_servers}',
        f'-DDEEPEP_BALANCED_NUM_EXPERTS={balanced_num_experts}',
        f'-DDEEPEP_BALANCED_TOP_K={balanced_topk}',
        f'-DDEEPEP_BALANCED_HIDDEN={balanced_hidden}',
        f'-DDEEPEP_BALANCED_FFN_INTERMEDIATE={balanced_intermediate}',
        f'-DDEEPEP_BALANCED_MAX_TOKENS_PER_RANK={balanced_max_tokens}',
    ]
    cxx_flags.extend(balanced_flags)
    nvcc_flags.extend(balanced_flags)
    sources = ['csrc/deep_ep.cpp', 'csrc/moonep_binding.cpp',
               'csrc/moonep_expert_pool.cpp',
               'csrc/kernels/runtime.cu', 'csrc/kernels/layout.cu',
               'csrc/kernels/intranode.cu', 'csrc/kernels/moonep_plan.cu',
               'csrc/kernels/moonep_expert_io.cu',
               'csrc/kernels/moonep_transport.cu']
    include_dirs = ['csrc/']
    library_dirs = []
    nvcc_dlink = []
    extra_link_args = []

    # NVSHMEM flags
    if disable_nvshmem:
        cxx_flags.append('-DDISABLE_NVSHMEM')
        nvcc_flags.append('-DDISABLE_NVSHMEM')
    else:
        sources.extend(['csrc/kernels/internode.cu', 'csrc/kernels/internode_ll.cu',
                        'csrc/kernels/moonep_exchange.cu'])
        include_dirs.extend([f'{nvshmem_dir}/include'])
        library_dirs.extend([f'{nvshmem_dir}/lib'])
        if _MUSA_BUILD and _MUSA_MTSHMEM:
            # mtgpu-link does not pull mtshmem's device state objects from a
            # static archive through -l alone. Match the standalone device
            # image path and retain the whole archive for device linking.
            nvcc_dlink.extend([
                '-dlink',
                '--whole-archive',
                f'{nvshmem_dir}/lib/libnvshmem_device.a',
                '--no-whole-archive',
            ])
        else:
            nvcc_dlink.extend(['-dlink', f'-L{nvshmem_dir}/lib', '-lnvshmem_device'])
        extra_link_args.extend([f'-l:{nvshmem_host_lib}', '-l:libnvshmem_device.a', f'-Wl,-rpath,{nvshmem_dir}/lib'])

    if _MUSA_BUILD:
        # MUSAExtension drives mcc and appends --offload-arch itself. CUDA
        # relocatable-device-code and ptxas-only flags are rejected by mcc.
        os.environ['TORCH_CUDA_ARCH_LIST'] = '3.1'
        # mp_31 does not support CUDA's cooperative cluster launch attributes;
        # use the standard stream launch path in launch.cuh.
        cxx_flags.append('-DDISABLE_SM90_FEATURES')
        nvcc_flags.append('-DDISABLE_SM90_FEATURES')
    elif int(os.getenv('DISABLE_SM90_FEATURES', 0)):
        # Prefer A100
        os.environ['TORCH_CUDA_ARCH_LIST'] = os.getenv('TORCH_CUDA_ARCH_LIST', '8.0')

        # Disable some SM90 features: FP8, launch methods, and TMA
        cxx_flags.append('-DDISABLE_SM90_FEATURES')
        nvcc_flags.append('-DDISABLE_SM90_FEATURES')

        # Disable internode and low-latency kernels
        assert disable_nvshmem
    else:
        # Prefer H800 series
        os.environ['TORCH_CUDA_ARCH_LIST'] = os.getenv('TORCH_CUDA_ARCH_LIST', '9.0')

        # CUDA 12 flags
        nvcc_flags.extend(['-rdc=true', '--ptxas-options=--register-usage-level=10'])

    # Disable LD/ST tricks, as some CUDA version does not support `.L1::no_allocate`
    if os.environ['TORCH_CUDA_ARCH_LIST'].strip() != '9.0':
        assert int(os.getenv('DISABLE_AGGRESSIVE_PTX_INSTRS', 1)) == 1
        os.environ['DISABLE_AGGRESSIVE_PTX_INSTRS'] = '1'

    # Disable aggressive PTX instructions
    if int(os.getenv('DISABLE_AGGRESSIVE_PTX_INSTRS', '1')):
        cxx_flags.append('-DDISABLE_AGGRESSIVE_PTX_INSTRS')
        nvcc_flags.append('-DDISABLE_AGGRESSIVE_PTX_INSTRS')

    # MUSA: no NVSHMEM/TMA kernels, vendor compatibility headers, and the
    # CUDA-to-MUSA port shim force-included into every translation unit.
    if _MUSA_BUILD:
        import torchada
        import torch_musa

        torchada_compat = os.path.join(
            os.path.dirname(torchada.__file__), 'csrc/stable_compat')
        torch_musa_compat = os.path.join(
            os.path.dirname(torch_musa.__file__),
            'share/generated_cuda_compatible/include')
        site_packages = os.path.dirname(os.path.dirname(torch_musa.__file__))

        assert disable_nvshmem or _MUSA_MTSHMEM, (
            'MUSA builds must disable NVSHMEM unless the explicit mtshmem '
            'internode candidate is enabled')
        if not _MUSA_MTSHMEM:
            sources.append('csrc/musa_stubs.cpp')
        # The balanced-path observation kernel compiles for MUSA and defines
        # the probe entry points the binding needs. The mtshmem candidate
        # already includes this source through the normal internode list.
        if not _MUSA_MTSHMEM:
            sources.append('csrc/kernels/moonep_exchange.cu')
        # MUSA route-major balanced dispatch (block 1: local-rank scatter).
        sources.append('csrc/kernels/balance_local_scatter.cu')
        # MUSA single-server count exchange (scheme B block 2).
        sources.append('csrc/kernels/balance_local_count.cu')
        # MUSA route-major cross-rank dispatch over intranode IPC buffers.
        sources.append('csrc/kernels/balance_route_dispatch.cu')
        # MUSA route-major reverse IPC combine.
        sources.append('csrc/kernels/balance_route_combine.cu')
        # MUSA compact valid execution rows before grouped MATE GEMM.
        sources.append('csrc/kernels/balance_compact.cu')
        # MUSA builds the slot-to-expert map in one kernel instead of issuing
        # one device slice assignment per expert from Python.
        sources.append('csrc/kernels/balance_layout.cu')
        include_dirs.extend([
            '/work/musa_compat',
            torchada_compat,
            site_packages,
            torch_musa_compat,
            f'{torch_musa_compat}/torch/csrc/api/include',
            '/usr/local/musa/include',
            '/usr/local/mtshmem/include',
        ])
        musa_num_sms = int(os.getenv('PROBEEP_MUSA_NUM_SMS', '24'))
        if musa_num_sms <= 0 or musa_num_sms % 2:
            raise ValueError('PROBEEP_MUSA_NUM_SMS must be a positive even number')
        musa_bridge = ['-DPROBEEP_MUSA_BUILD=1',
                       '-DPROBEEP_MUSA_LOCAL_SYMMETRIC=1',
                       f'-DPROBEEP_MUSA_NUM_SMS={musa_num_sms}',
                       # Hide the extension's symbols: the MUSA port must be
                       # able to live in the same process as the released
                       # `deep_ep_cpp` wheel without the dynamic linker
                       # unifying their pybind types ("Config is already
                       # registered").
                       '-fvisibility=hidden',
                       '-include', '/work/musa_compat/probeep_musa_port.h']
        if os.getenv('PROBEEP_MUSA_INFERENCE_ONLY', '0') == '1':
            # Inference does not touch the FP32 gradient pool. Avoid reserving
            # roughly 50 GiB of dead IPC memory for the two-rank e2e path.
            musa_bridge.append('-DPROBEEP_MUSA_INFERENCE_ONLY=1')
        # The two-rank direct combine path is the validated MUSA default.
        # The kernel remains guarded by kWorldSize == 2, so larger topologies
        # keep the generic path even when this define is present.
        if os.getenv('PROBEEP_MUSA_DIRECT_COMBINE', '1') == '1':
            musa_bridge.append('-DPROBEEP_MUSA_DIRECT_COMBINE=1')
        if os.getenv('PROBEEP_MUSA_COMPACT_EXECUTION', '0') == '1':
            # MATE's contiguous grouped path owns alignment. Removing the
            # planner's per-slot padding lets dispatch write a compact prefix.
            musa_bridge.append('-DPROBEEP_MUSA_COMPACT_EXECUTION=1')
        if os.getenv('PROBEEP_MUSA_SKIP_WEIGHT_TRANSPORT', '0') == '1':
            # Compile-only internode candidate: mcc 5.2 currently crashes in
            # the CFG pass for the fused cross-server Weight state machine.
            # Keep this opt-in and never weaken the default runtime.
            musa_bridge.append('-DPROBEEP_MUSA_SKIP_WEIGHT_TRANSPORT=1')
        ranks_per_server = os.getenv('DEEPEP_RANKS_PER_SERVER')
        if ranks_per_server:
            # Test deployments may shrink the NVLink domain; the default stays 8.
            musa_bridge.append(f'-DDEEPEP_BALANCED_RANKS_PER_SERVER={ranks_per_server}')
        replica_slots = int(os.getenv('PROBEEP_MUSA_REPLICA_SLOTS', '16'))
        if replica_slots <= 0 or replica_slots > 64:
            raise ValueError('PROBEEP_MUSA_REPLICA_SLOTS must be in 1..64')
        musa_bridge.append(f'-DPROBEEP_MUSA_REPLICA_SLOTS={replica_slots}')
        cxx_flags.extend(musa_bridge)
        # Kernel translation units are compiled twice by mcc (host + device).
        # Both passes must spell bf16 the same way, otherwise dtype-templated
        # kernels are registered under two different names and the launch
        # fails with 'invalid device function'. Host-only .cpp units must keep
        # the POD alias, so the flag is limited to the mcc argument list.
        nvcc_flags.extend(musa_bridge)
        nvcc_flags.append('-DPROBEEP_MUSA_KERNEL_TU=1')

        if os.getenv('PROBEEP_MUSA_PLANNER_ONLY', '0') == '1':
            # The official DeepEP wheel remains the sole runtime-class owner.
            sources = ['csrc/planner_only.cpp', 'csrc/kernels/moonep_plan.cu',
                       'csrc/kernels/moonep_transport.cu', 'csrc/kernels/replica_ipc.cu']

        # MUSAExtension recognises '.mu'/'.muh' sources only, so expose the
        # kernel sources under those names. The symlinks live next to the
        # originals, which keeps every relative include working.
        musa_sources = []
        for source in sources:
            # These two translation units still hit a MUSA backend limitation
            # (inline asm in crt/device_functions.hpp). Stub them out first and
            # bring them back once the trigger is identified.
            if source.endswith('.cu'):
                target = os.path.splitext(source)[0] + '.mu'
                if not os.path.exists(target):
                    os.symlink(os.path.basename(source), target)
                musa_sources.append(target)
            else:
                musa_sources.append(source)
        sources[:] = musa_sources

    # Put them together
    extra_compile_args = {
        'cxx': cxx_flags,
        'mcc' if _MUSA_BUILD else 'nvcc': nvcc_flags,
    }
    if len(nvcc_dlink) > 0:
        # torch_musa's MUSAExtension consumes the device-link flags from
        # ``mcc_dlink``; ``nvcc_dlink`` is only recognized by CUDA's builder.
        extra_compile_args['mcc_dlink' if _MUSA_BUILD else 'nvcc_dlink'] = nvcc_dlink

    # Summary
    print(f'Build summary:')
    print(f' > Sources: {sources}')
    print(f' > Includes: {include_dirs}')
    print(f' > Libraries: {library_dirs}')
    print(f' > Compilation flags: {extra_compile_args}')
    print(f' > Link flags: {extra_link_args}')
    print(f' > Arch list: {os.environ["TORCH_CUDA_ARCH_LIST"]}')
    print(f' > NVSHMEM path: {nvshmem_dir}')
    print(f' > Balanced servers: {balanced_num_servers}')
    print(f' > Balanced experts: {balanced_num_experts}')
    print(f' > Balanced hidden: {balanced_hidden}')
    print(f' > Balanced FFN intermediate: {balanced_intermediate}')
    print(f' > Balanced max tokens/rank/MB: {balanced_max_tokens}')
    print()

    # noinspection PyBroadException
    try:
        cmd = ['git', 'rev-parse', '--short', 'HEAD']
        revision = '+' + subprocess.check_output(cmd).decode('ascii').rstrip()
    except Exception as _:
        revision = ''

    setuptools.setup(
        name='deep_ep',
        version='1.2.1' + revision,
        packages=setuptools.find_packages(
            include=['deep_ep', 'probeep_runtime']
        ),
        ext_modules=[
            CUDAExtension(
                # The MUSA port can be built under a different module name so it
                # can coexist with the released wheel in one process (see the
                # option-C integration smoke). Defaults to the upstream name.
                name=os.environ.get('PROBEEP_EXTENSION_NAME', 'deep_ep_cpp'),
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                sources=sources,
                extra_compile_args=extra_compile_args,
                extra_link_args=extra_link_args
            )
        ],
        cmdclass={
            'build_ext': BuildExtension
        }
    )
