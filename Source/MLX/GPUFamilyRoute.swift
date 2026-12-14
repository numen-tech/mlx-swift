// numen-tech fork addition (numen-tech/gemma4-qat#703).

#if MLX_GPU_COUNTERS

    import Cmlx
    import Foundation

    /// The Apple6 (A13 / G12) route of the vendored numen-tech/mlx core.
    ///
    /// A13 GPUs cannot compile `simdgroup_multiply_accumulate`; the fork routes quantized
    /// matmuls, small dense matmuls and attention to MMA-free kernels on those GPUs and throws a
    /// typed error for anything else. A package that admits models on an A13 must require
    /// ``apple6MMAFreeVersion`` `>= 1` first, so a dependency graph whose mlx core lacks the route
    /// keeps refusing instead of reaching the GPU compiler.
    ///
    /// - 1: quantized matmul, dense matmul and full attention of at most 8 rows
    ///   (numen-tech/gemma4-qat#703).
    /// - 2: affine 2/4/8-bit quantized matmul of any row count through the SIMT GEMM
    ///   (`affine_qgemm_simt`), full attention of any query length through `sdpa_vector`, dense
    ///   matmul of up to 64 rows (numen-tech/gemma4-qat#991). A caller feeds prefill chunks wider
    ///   than 8 rows only when the version is `>= 2`.
    /// - 3: the same shapes; unmasked full attention of 65 query rows or more runs on the SIMT
    ///   kernels (`sdpa_simt`) in place of `sdpa_vector`, about 11x faster on an A13 at 2,160
    ///   rows (numen-tech/gemma4-qat#2821). `MLX_APPLE6_SDPA_SIMT=0` puts it back on
    ///   `sdpa_vector`. A caller that runs a vision tower on an A13 requires `>= 3`.
    ///
    /// Constant for a build: the value of `mlx::core::metal::kApple6RouteVersion` the core was
    /// compiled with, read through the Cmlx `mlx_apple6_route_version()` shim (mlx-c is not
    /// involved). Only available in the SwiftPM build (`MLX_GPU_COUNTERS`); other builds read 0.
    public enum GPUFamilyRoute {
        /// The route version the core carries; 0 when it carries none.
        public static var apple6MMAFreeVersion: Int { Int(mlx_apple6_route_version()) }

        /// The version of the NAX switches the core carries
        /// (`mlx::core::metal::kNaxDisableEnvVersion`); 0 when it carries none.
        ///
        /// - 1: ``naxDisableEnvironmentKey`` set to `1` before the first GPU op turns every NAX
        ///   (GPU generation 18 and later) route off, so matmul, quantized matmul, attention and
        ///   gated delta take the kernels earlier generations take (numen-tech/gemma4-qat#1085).
        /// - 2: also ``naxForceEnvironmentKey``, `1` to take NAX from GPU generation 17 and `0` to
        ///   turn it off, and ``traceKernels(_:)`` (numen-tech/gemma4-qat#312).
        ///
        /// Constant for a build.
        public static var naxDisableEnvVersion: Int { Int(mlx_nax_disable_env_version()) }

        /// The version of the split-K quantized matmul's NAX route the core carries
        /// (`mlx::core::metal::kQmmSplitkNaxVersion`); 0 when it carries none.
        ///
        /// - 1: on a GPU with NAX (``isNAXAvailable``), an affine 2/4/8-bit split-K quantized
        ///   matmul of group size 32/64/128 (the verify widths from the qmv batch limit up, where
        ///   few threadgroups cover the output) takes the tensor-unit body for fp16 input, and fp32
        ///   input under `MLX_ENABLE_TF32`. The kernel is the `_nax_true` one either way, but at fp16
        ///   the body runs only on 32-row tiles holding at most 16 rows (M <= 16, or the last tile);
        ///   fuller fp16 tiles keep the SIMD body inside that kernel. ``qmmSplitKNAXDisableEnvironmentKey`` set to `1` turns it
        ///   off (read on every call). A GPU without NAX never compiles the body
        ///   (numen-tech/gemma4-qat#315).
        /// - 2: an fp16 split-K matmul of more than 16 rows falls through to the NAX quantized
        ///   matmul; ``qmmSplitKFallthroughDisableEnvironmentKey`` set to `1` turns it off.
        ///
        /// Constant for a build.
        public static var qmmSplitKNAXVersion: Int { Int(mlx_qmm_splitk_nax_version()) }

        /// The version of the non-resident no-copy array the core carries
        /// (`mlx::core::metal::kNonresidentArrayVersion`); 0 when it carries none.
        ///
        /// - 1: ``MLXArray/init(nonResidentRawPointer:_:dtype:finalizer:)`` wraps caller memory
        ///   without a copy, like ``MLXArray/init(rawPointer:_:dtype:finalizer:)``, but its Metal
        ///   buffer never joins the residency sets, so a raised wired limit
        ///   (``WiredMemoryManager``) never wires it (numen-tech/gemma4-qat#1228).
        ///
        /// Constant for a build.
        public static var nonResidentNoCopyVersion: Int { Int(mlx_nonresident_array_version()) }

        /// The version of the affine qmv_mma route the core carries
        /// (`mlx::core::metal::kQmvMmaVersion`); 0 when it carries none.
        ///
        /// - 1: ``qmvMMAEnvironmentKey`` set to `1` (never cached, off by default) routes an
        ///   affine 4/8-bit transposed quantized matmul of 4-16 rows (3-16 below GPU gen 15) with
        ///   K % 128 == 0 to ml-explore/mlx#4787's `affine_qmv_mma` on a GPU without NAX, for the
        ///   shapes upstream's rule takes (numen-tech/gemma4-qat#1701).
        /// - 2: ``setQmvMMA(_:)`` and ``qmvMMADevice``; the environment is read only by a call that
        ///   passes every shape test.
        /// - 3: the kernel is mlx core v0.32.5's (the same bits at 4 and 8 bits);
        ///   ``qmvMMAEnvironmentKey`` set to `2`, with the flag off, takes upstream's whole rule
        ///   instead (``upstreamRoutesVersion``). The flag and `1` route as at version 2.
        ///
        /// Constant for a build.
        public static var qmvMMAVersion: Int { Int(mlx_qmv_mma_version()) }

        /// The version of the set of upstream routes the core carries off by default
        /// (`mlx::core::metal::kUpstreamRoutesVersion`); 0 when it carries none.
        ///
        /// - 1 (the mlx core v0.32.5 sync, numen-tech/gemma4-qat#1696): ``qmvMMAEnvironmentKey``
        ///   set to `2` (upstream's qmv_mma / qmv_nax rule for affine and fp modes),
        ///   ``qmmNAXStagedEnvironmentKey`` (the staged NAX qmm, the NAX split-K kernel and the
        ///   mid-row NAX qmm) and ``sdpaSplitEnvironmentKey`` (`sdpa_split`). The core reads each
        ///   on every call that passes the route's shape tests. Each one sends a call to another
        ///   kernel than the default route's, so it changes the result's low bits: a host that
        ///   sets one must key what it persists on it.
        /// - 2: ``sdpaNAXFusedEnvironmentKey`` (ml-explore/mlx#4893's two fused attention rules
        ///   on NAX GPUs, off by default: numen-tech/gemma4-qat#2961).
        ///
        /// Constant for a build.
        public static var upstreamRoutesVersion: Int { Int(mlx_upstream_routes_version()) }

        /// Turns the affine qmv_mma route on or off for the process, as ``qmvMMAEnvironmentKey``
        /// set to `1` does, without touching the environment: a host that switches it per model
        /// load calls this, since `setenv`/`unsetenv` may race another thread's dispatch reading
        /// the variable. The route is on while either is. A no-op below ``qmvMMAVersion`` 2.
        public static func setQmvMMA(_ enabled: Bool) {
            guard qmvMMAVersion >= 2 else { return }
            mlx_set_qmv_mma(enabled ? 1 : 0)
        }

        /// Whether this GPU can take the affine qmv_mma route at all: no NAX, not Apple6, not an
        /// Ultra. False below ``qmvMMAVersion`` 2.
        public static var qmvMMADevice: Bool {
            qmvMMAVersion >= 2 && mlx_qmv_mma_device() != 0
        }

        /// The version of the quantized-matmul row-stride route the core carries
        /// (`mlx::core::metal::kQuantizedRowStrideVersion`); 0 when it carries none.
        ///
        /// - 1: under ``setQuantizedRowStride(_:)`` or ``quantizedRowStrideEnvironmentKey`` set
        ///   to `1` (off by default), an affine 4/8-bit `quantizedMM` with an explicit bias reads
        ///   a `w`, `scales` or `biases` whose rows are a row stride apart (a view of some columns
        ///   of a wider array, such as the K or V view of a packed compact K=V KV row) in place,
        ///   through the row-stride twins of its kernels (names ending `_rs`: qmv, qmv_fast,
        ///   qmv_wide, qmv_wide_rr, qmm_t, qmm_t_nax, qvm, qvm_split_k, qmm_n, qmm_n_nax),
        ///   bit-identical to the copy. Off, and below 1, the core copies each such array on every
        ///   call, as it still does for qmv_quad (K of 64 or 128), qmv_mma, the split-K qmm (a
        ///   transposed non-batched product at or above the qmv batch limit), an implied or absent
        ///   bias, other bit widths, a column stride and Apple6 (numen-tech/gemma4-qat#1973).
        ///
        /// Constant for a build.
        public static var quantizedRowStrideVersion: Int {
            Int(mlx_quantized_row_stride_version())
        }

        /// Turns the quantized-matmul row-stride route on or off for the process without
        /// touching the environment (a host that switches it per model load, as
        /// ``setQmvMMA(_:)``). ``quantizedRowStrideEnvironmentKey``, when set, decides alone.
        /// A no-op below ``quantizedRowStrideVersion`` 1.
        public static func setQuantizedRowStride(_ enabled: Bool) {
            guard quantizedRowStrideVersion >= 1 else { return }
            mlx_set_quantized_row_stride(enabled ? 1 : 0)
        }

        /// The version of the eval level order the core carries
        /// (`mlx::core::kEvalLevelOrderVersion`); 0 when it carries none.
        ///
        /// - 1: under ``setEvalLevelOrder(_:)`` or ``evalLevelOrderEnvironmentKey`` set to `1`
        ///   (off by default), an eval encodes its arrays by launch level (the number of kernel
        ///   launches on an array's longest path to the eval's outputs) instead of in the
        ///   breadth-first order of the graph's nodes, so launches that do not depend on each
        ///   other share a barrier epoch even when their chains hold different numbers of
        ///   reshapes, slices and other launch-free nodes. Both are topological orders of one
        ///   graph, so every value keeps its bits; ``GPUCounters/encoderSnapshot()`` counts the
        ///   barriers (numen-tech/gemma4-qat#1999).
        ///
        /// Constant for a build.
        public static var evalLevelOrderVersion: Int {
            Int(mlx_eval_level_order_version())
        }

        /// Turns the eval level order on or off for the process without touching the
        /// environment (a host that switches it per model load, as ``setQmvMMA(_:)``).
        /// ``evalLevelOrderEnvironmentKey``, when set at the first eval, decides alone. A no-op
        /// below ``evalLevelOrderVersion`` 1.
        public static func setEvalLevelOrder(_ enabled: Bool) {
            guard evalLevelOrderVersion >= 1 else { return }
            mlx_set_eval_level_order(enabled ? 1 : 0)
        }

        /// The version of the one-pack gather_qmv route the core carries
        /// (`mlx::core::metal::kQmvGatherP1Version`); 0 when it carries none.
        ///
        /// - 1: under ``setQmvGatherP1(_:)`` or ``qmvGatherP1EnvironmentKey`` set to `1` (off by
        ///   default), an indexed `gatherQuantizedMM` of an mxfp4, nvfp4 or mxfp8 matrix that
        ///   takes the slow vector kernel (an input width off the fast kernel's alignment, a
        ///   multiple of 512 at 4 bits and of 256 at 8 bits, such as a MoE expert stack 1,152
        ///   wide) takes the kernel named
        ///   `<mode>_gather_qmv_p1_…` instead: the same sums in the same order, one pack of the
        ///   row per thread, without the general kernel's guarded loads. The fast kernel's
        ///   shapes, the affine modes and an output width that is not a multiple of 8 keep their
        ///   kernels (numen-tech/gemma4-qat#1999).
        ///
        /// Constant for a build.
        public static var qmvGatherP1Version: Int {
            Int(mlx_qmv_gather_p1_version())
        }

        /// Turns the one-pack gather_qmv route on or off for the process without touching the
        /// environment. ``qmvGatherP1EnvironmentKey``, when set, decides alone. A no-op below
        /// ``qmvGatherP1Version`` 1.
        public static func setQmvGatherP1(_ enabled: Bool) {
            guard qmvGatherP1Version >= 1 else { return }
            mlx_set_qmv_gather_p1(enabled ? 1 : 0)
        }

        /// The version of the eval back-pressure switch the core carries
        /// (`mlx::core::kMaxActiveTasksEnvVersion`); 0 when it carries none.
        ///
        /// - 1: ``maxActiveTasksEnvironmentKey``, read once at the first eval, replaces the 10
        ///   GPU tasks (command buffers) in flight above which an eval commits its open streams
        ///   and blocks until one completes. Unset, nothing changes. The limit bounds the
        ///   temporaries in-flight buffers keep alive; the memory limit still applies above it
        ///   (numen-tech/gemma4-qat#2311).
        ///
        /// Constant for a build.
        public static var maxActiveTasksEnvVersion: Int {
            Int(mlx_max_active_tasks_env_version())
        }

        /// The version of the implied-bias gather kernels the core carries
        /// (`mlx::core::metal::kGatherImpliedBiasVersion`); 0 when it carries none.
        ///
        /// - 1: an indexed `gatherQuantizedMM` keeps a 0-d `biases` factor (the implied bias
        ///   `scales * T(f)`) for a transposed product of one row per matrix on the GPU, with
        ///   unpromoted scales (their dtype is the output's) at 1/2/4/8 bits: the calls a MoE layer
        ///   makes. The affine `gather_qmv`, `gather_qmv_fast`, `gather_qmm_rhs` and
        ///   `gather_qmm_rhs_nax` kernels (names holding `_ib`) form the bias from the factor,
        ///   bit-identical to explicit biases. Every other indexed call (more rows, not
        ///   transposed, promoted scales, 3/5/6 bits, the CPU) materializes the bias as before
        ///   (numen-tech/gemma4-qat#1833). Below 1 every indexed call materializes it: the result
        ///   is the same, but each call rebuilds the whole bias tensor, so a loader that counts on
        ///   never holding a gathered layer's biases requires `>= 1`.
        ///
        /// Constant for a build.
        public static var gatherImpliedBiasVersion: Int {
            Int(mlx_gather_implied_bias_version())
        }

        /// The version of the row-tile switch of the NAX sorted gather the vendored core carries
        /// (`mlx::core::metal::kGatherQmmTile64MinRowsVersion`); 0 when it carries none.
        ///
        /// - 1: ``gatherQmmTile64MinRowsEnvironmentKey`` set to a whole number `n` from 1 to 65536
        ///   makes a sorted `gatherQuantizedMM` on a GPU with NAX take its 64-row tile (kernel
        ///   names with `_bm_64_`) from `n` rows per expert instead of from 64, and the 32-row
        ///   tile (`_bm_32_`) below `n`. The bits do not depend on the tile. Unset, nothing
        ///   changes (numen-tech/gemma4-qat#2434).
        ///
        /// Constant for a build.
        public static var gatherQmmTile64MinRowsVersion: Int {
            Int(mlx_gather_qmm_tile64_min_rows_version())
        }

        /// The version of the head-dim-512 prefill route the core carries
        /// (`mlx::core::metal::kSdpaD512PrefillVersion`); 0 when it carries none.
        ///
        /// - 1: ``setSDPAD512Prefill(_:)`` (off by default) lets a causal head-dim-512 attention of
        ///   9 or more query rows with no array mask, sinks or logsumexp take the fused d512 paths:
        ///   the blocked path (kernel names starting `sdpa_blocked_`) on a GPU without NAX, the NAX
        ///   d512 kernel on a NAX GPU. Off, such a call below 1,024 rows runs unfused, building
        ///   [heads x rows x keys] scores (numen-tech/gemma4-qat#1972).
        /// - 2: the route takes the blocked path on every GPU but Apple6, NAX included, never the
        ///   NAX d512 kernel, from 9 rows up; its output is within an fp16 ulp or two of the
        ///   unfused path's (the GEMM tiles change with the row count), not promised equal.
        ///   Off, every call routes as upstream does.
        ///
        /// Constant for a build.
        public static var sdpaD512PrefillVersion: Int { Int(mlx_sdpa_d512_prefill_version()) }

        /// Turns the head-dim-512 prefill route on or off for the process: a host that switches it
        /// per model load calls this (there is no environment variable). The core reads it when an
        /// attention op is built, so a call keeps the path it was built for. A no-op below
        /// ``sdpaD512PrefillVersion`` 1.
        public static func setSDPAD512Prefill(_ enabled: Bool) {
            guard sdpaD512PrefillVersion >= 1 else { return }
            mlx_set_sdpa_d512_prefill(enabled ? 1 : 0)
        }

        /// Whether the head-dim-512 prefill route is on; false below ``sdpaD512PrefillVersion`` 1.
        public static var sdpaD512Prefill: Bool {
            sdpaD512PrefillVersion >= 1 && mlx_sdpa_d512_prefill() != 0
        }

        /// The bytes the Metal residency sets wire right now: every tracked allocation that fits
        /// the wired limit (0 where residency sets are unavailable). For a test that has to prove
        /// what a raised wired limit covers (numen-tech/gemma4-qat#1228).
        public static var residencyWiredBytes: Int { Int(mlx_residency_wired_bytes()) }

        /// Whether the GPU's Metal residency sets are on (a Metal 3 GPU on macOS 15 / iOS 18 or
        /// later). Where they are not, nothing is tracked and ``residencyWiredBytes`` is always 0,
        /// so a test that judges wiring by it checks this first (numen-tech/gemma4-qat#1228).
        public static var residencySetsAvailable: Bool { mlx_residency_sets_enabled() != 0 }

        /// Whether this process takes the NAX kernels (`mlx::core::metal::is_nax_available()`).
        /// The first read (or the first GPU op that asks) fixes the answer for the process, since
        /// the core reads ``naxDisableEnvironmentKey`` and ``naxForceEnvironmentKey`` then: set
        /// them before it.
        public static var isNAXAvailable: Bool { mlx_nax_available() != 0 }

        /// Runs `body` and returns the name of every Metal kernel looked up meanwhile, cached or
        /// not, in lookup order with repeats (needs ``naxDisableEnvVersion`` `>= 2`). `body` must
        /// `eval` the op it wants traced. Process-wide and not reentrant: nothing else may run MLX
        /// work during the call. For a harness that has to prove which kernel served an op, since
        /// a fallback kernel also gives a plausible answer (numen-tech/gemma4-qat#312).
        public static func traceKernels<R>(_ body: () throws -> R) rethrows -> (
            result: R, kernels: [String]
        ) {
            mlx_kernel_trace_start()
            func stop() -> [String] {
                guard let joined = mlx_kernel_trace_stop() else { return [] }
                defer { free(joined) }
                return String(cString: joined).split(separator: "\n").map(String.init)
            }
            do {
                let result = try body()
                return (result, stop())
            } catch {
                _ = stop()
                throw error
            }
        }

        /// ``traceKernels(_:)`` in two halves, for a harness whose traced work is asynchronous (a
        /// whole chat turn on an actor): from this call until ``stopKernelTrace()``, record every
        /// kernel looked up. Same rules: process-wide, not reentrant, nothing else may run MLX
        /// work in between (numen-tech/gemma4-qat#1651).
        public static func startKernelTrace() { mlx_kernel_trace_start() }

        /// Ends the trace ``startKernelTrace()`` began; the names in lookup order with repeats.
        public static func stopKernelTrace() -> [String] {
            guard let joined = mlx_kernel_trace_stop() else { return [] }
            defer { free(joined) }
            return String(cString: joined).split(separator: "\n").map(String.init)
        }
    }

#else

    public enum GPUFamilyRoute {
        public static var apple6MMAFreeVersion: Int { 0 }
        public static var naxDisableEnvVersion: Int { 0 }
        public static var qmmSplitKNAXVersion: Int { 0 }
        public static var nonResidentNoCopyVersion: Int { 0 }
        public static var qmvMMAVersion: Int { 0 }
        public static var upstreamRoutesVersion: Int { 0 }
        public static var gatherImpliedBiasVersion: Int { 0 }
        public static var gatherQmmTile64MinRowsVersion: Int { 0 }
        public static var sdpaD512PrefillVersion: Int { 0 }
        public static func setSDPAD512Prefill(_ enabled: Bool) {}
        public static var sdpaD512Prefill: Bool { false }
        public static func setQmvMMA(_ enabled: Bool) {}
        public static var qmvMMADevice: Bool { false }
        public static var quantizedRowStrideVersion: Int { 0 }
        public static func setQuantizedRowStride(_ enabled: Bool) {}
        public static var evalLevelOrderVersion: Int { 0 }
        public static func setEvalLevelOrder(_ enabled: Bool) {}
        public static var qmvGatherP1Version: Int { 0 }
        public static func setQmvGatherP1(_ enabled: Bool) {}
        public static var maxActiveTasksEnvVersion: Int { 0 }
        public static var residencyWiredBytes: Int { 0 }
        public static var residencySetsAvailable: Bool { false }
        public static var isNAXAvailable: Bool { false }
        public static func traceKernels<R>(_ body: () throws -> R) rethrows -> (
            result: R, kernels: [String]
        ) {
            (try body(), [])
        }
        public static func startKernelTrace() {}
        public static func stopKernelTrace() -> [String] { [] }
    }

#endif

extension GPUFamilyRoute {
    /// The environment variable the core's NAX kill switch reads (``naxDisableEnvVersion`` >= 1).
    public static let naxDisableEnvironmentKey = "MLX_DISABLE_NAX"
    /// The environment variable that overrides the core's NAX rule (``naxDisableEnvVersion`` >= 2).
    public static let naxForceEnvironmentKey = "MLX_METAL_NAX"
    /// The environment variable that turns the split-K NAX body off (``qmmSplitKNAXVersion`` >= 1).
    public static let qmmSplitKNAXDisableEnvironmentKey = "MLX_DISABLE_QMM_SPLITK_NAX"
    /// The environment variable that turns the split-K fall-through off (``qmmSplitKNAXVersion`` >= 2).
    public static let qmmSplitKFallthroughDisableEnvironmentKey = "MLX_DISABLE_QMM_SPLITK_FALLTHROUGH"
    /// `1` turns on the 64 x 64 affine qmm tiles on a GPU without NAX (kernel names end
    /// `_bm_64_bn_64`); the core reads it on every call. No version constant reports it.
    public static let qmmTile64EnvironmentKey = "MLX_QMM_TILE64"
    /// A whole number `n` from 1 to 65536: the rows per expert from which a sorted
    /// `gatherQuantizedMM` on a GPU with NAX takes its 64-row tile
    /// (``gatherQmmTile64MinRowsVersion`` >= 1). Unset, or any other value, it is 64. The core
    /// reads it on every call. No setter: the environment decides.
    public static let gatherQmmTile64MinRowsEnvironmentKey = "MLX_GATHER_QMM_TILE64_MIN_ROWS"
    /// `1` turns on the affine qmv_mma route on a GPU without NAX (kernel names start
    /// `affine_qmv_mma_`; ``qmvMMAVersion`` >= 1), never cached; a host that switches the route
    /// at run time uses ``setQmvMMA(_:)`` instead. `2`, with the flag off, takes upstream's whole
    /// qmv_mma / qmv_nax rule instead (``upstreamRoutesVersion`` >= 1).
    public static let qmvMMAEnvironmentKey = "MLX_QMV_MMA"
    /// `1` takes upstream's NAX qmm routes of mlx core v0.32.5 (the staged kernel, the NAX
    /// split-K kernel, the mid-row NAX qmm) in place of the fork's; off by default, read on
    /// every call that could take one (``upstreamRoutesVersion`` >= 1).
    public static let qmmNAXStagedEnvironmentKey = "MLX_QMM_NAX_STAGED"
    /// `1` takes upstream's `sdpa_split` kernels for a query of up to 8 tokens whose heads stack
    /// to 33 to 128 rows per KV head; off by default, read on every call that could take them
    /// (``upstreamRoutesVersion`` >= 1).
    public static let sdpaSplitEnvironmentKey = "MLX_SDPA_SPLIT"
    /// `1` takes ml-explore/mlx#4893's two fused attention rules of mlx core v0.32.5 on a NAX GPU
    /// other than generation 19: head dim 256 in half precision, with a causal or an array mask and
    /// batch x heads of at least 8, takes the fused d-split kernel from 512 query rows (was 1,024);
    /// head dim 512 with an array mask, from 1,024 rows and 1,024 query blocks, takes its fused kernel
    /// (was causal only). Off by default, because the first changes a greedy output of Gemma 4 E2B on
    /// the M5 iPad (numen-tech/gemma4-qat#2961); read when an attention op is built
    /// (``upstreamRoutesVersion`` >= 2).
    public static let sdpaNAXFusedEnvironmentKey = "MLX_SDPA_NAX_FUSED"
    /// `1` turns the quantized-matmul row-stride route on and any other value off, whatever
    /// ``setQuantizedRowStride(_:)`` says (``quantizedRowStrideVersion`` >= 1); the core reads it
    /// only for a call that would otherwise copy.
    public static let quantizedRowStrideEnvironmentKey = "MLX_QMM_ROW_STRIDE"
    /// `1` turns the eval level order on and any other value off, whatever
    /// ``setEvalLevelOrder(_:)`` says (``evalLevelOrderVersion`` >= 1); the core reads it once, at
    /// the first eval.
    public static let evalLevelOrderEnvironmentKey = "MLX_EVAL_LEVEL_ORDER"
    /// `1` turns the one-pack gather_qmv route on and any other value off, whatever
    /// ``setQmvGatherP1(_:)`` says (``qmvGatherP1Version`` >= 1); the core reads it on every call
    /// that could take the route.
    public static let qmvGatherP1EnvironmentKey = "MLX_QMV_GATHER_P1"
    /// The number of GPU tasks in flight above which an eval commits and waits
    /// (``maxActiveTasksEnvVersion`` >= 1); the core reads it once, at the first eval, so set it
    /// in the launch environment. Unset: 10.
    public static let maxActiveTasksEnvironmentKey = "MLX_MAX_ACTIVE_TASKS"
}
