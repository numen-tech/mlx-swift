// numen-tech fork addition (numen-tech/gemma4-qat#181).

#if MLX_GPU_COUNTERS

    import Cmlx

    /// Process-wide Metal work counters, summed over every stream.
    ///
    /// - `dispatches`: compute kernel dispatches (`dispatchThreadgroups` / `dispatchThreads`)
    /// - `commits`: command-buffer commits, including the automatic splits MLX makes when a
    ///   buffer exceeds `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER`. A commit is not a
    ///   host wait.
    /// - `syncs`: explicit stream synchronizations (`synchronize()`, e.g.
    ///   `Stream.synchronize()`).
    /// - `waits`: host blocking waits on GPU completion, counted once per wait *call* (not
    ///   blocking time): `eval(_:)` / `item()` on an array still in flight, a CPU stream
    ///   waiting on a GPU event, the `waitUntilCompleted` of every sync, and the scheduler's
    ///   throttle waits: an `eval(_:)` that blocks until an in-flight task completes because
    ///   too many tasks are active or active memory is over the limit. A throttle wait is
    ///   counted only when a GPU task completed during it. MLX skips the event wait when the
    ///   array's event has already signaled, so an `eval(_:)` whose GPU work finished before
    ///   the host checked records none.
    ///
    /// The counters are independent relaxed atomics in the numen-tech/mlx fork's Metal
    /// backend (`mlx::core::metal::counters()`), exposed through the Cmlx `mlx_counters_*`
    /// shim (mlx-c is not involved). ``snapshot()`` is four independent loads and
    /// ``reset()`` four independent stores, with no happens-before relation to the GPU or
    /// to other threads encoding work, so both are only meaningful while no eval is in
    /// flight on any thread:
    ///
    /// - call them only after the `eval(_:)` whose work you are measuring has returned
    ///   (never across an in-flight `asyncEval`), and
    /// - make sure no other thread is encoding MLX work while you measure.
    ///
    /// Measure a region as the difference of two snapshots, or ``reset()`` first. Without
    /// the Metal backend (e.g. Linux) every counter reads 0.
    ///
    /// Only available in the SwiftPM build of this fork (`MLX_GPU_COUNTERS`); the CMake
    /// and Xcode-project builds do not compile the Cmlx shim.
    public enum GPUCounters {

        /// One reading of the four counters.
        public struct Snapshot: Sendable, Equatable {
            public var dispatches: UInt64
            public var commits: UInt64
            public var syncs: UInt64
            public var waits: UInt64

            public init(dispatches: UInt64, commits: UInt64, syncs: UInt64, waits: UInt64) {
                self.dispatches = dispatches
                self.commits = commits
                self.syncs = syncs
                self.waits = waits
            }

            /// The work done between `earlier` and `self` (counters are monotonic
            /// between resets; call this only on snapshots with no reset in between).
            public static func - (later: Snapshot, earlier: Snapshot) -> Snapshot {
                Snapshot(
                    dispatches: later.dispatches - earlier.dispatches,
                    commits: later.commits - earlier.commits,
                    syncs: later.syncs - earlier.syncs,
                    waits: later.waits - earlier.waits)
            }
        }

        /// The current counter values.
        public static func snapshot() -> Snapshot {
            var dispatches: UInt64 = 0
            var commits: UInt64 = 0
            var syncs: UInt64 = 0
            var waits: UInt64 = 0
            mlx_counters_snapshot(&dispatches, &commits, &syncs, &waits)
            return Snapshot(dispatches: dispatches, commits: commits, syncs: syncs, waits: waits)
        }

        /// Zero every counter, ``encoderSnapshot()``'s two included (only while no eval is in
        /// flight).
        public static func reset() {
            mlx_counters_reset()
        }

        /// Two more counters under the same rules as ``snapshot()``: `barriers`, the memory
        /// barriers the compute encoders inserted (one where a dispatch reads or writes what an
        /// earlier dispatch of its encoder wrote or read; the runs between them are what the GPU
        /// may execute concurrently), and `encoders`, the compute encoders begun. Both read 0
        /// below ``GPUFamilyRoute/evalLevelOrderVersion`` 1 and without Metal
        /// (numen-tech/gemma4-qat#1999).
        public static func encoderSnapshot() -> (barriers: UInt64, encoders: UInt64) {
            var barriers: UInt64 = 0
            var encoders: UInt64 = 0
            mlx_counters_encoder_snapshot(&barriers, &encoders)
            return (barriers, encoders)
        }
    }

#endif
