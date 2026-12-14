#ifndef MLX_COUNTERS_H
#define MLX_COUNTERS_H

#include <stddef.h>
#include <stdint.h>

#include "mlx/c/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Process-wide Metal work counters from the numen-tech/mlx fork
 * (`mlx::core::metal::counters()`), summed over every stream since process
 * start or the last `mlx_counters_reset()`:
 *
 * - dispatches: compute kernel dispatches
 * - commits: command-buffer commits (including automatic buffer splits)
 * - syncs: explicit stream synchronizations (`synchronize()`)
 * - waits: host blocking waits on GPU completion, counted per wait call
 *   (event waits from eval()/item() on an in-flight array, the
 *   waitUntilCompleted of every sync, CPU-stream fence spins, and the
 *   scheduler's throttle waits: eval() blocking until an in-flight task
 *   completes because too many tasks are active or active memory is over the
 *   limit, counted only when a GPU task completed during the wait)
 *
 * Each counter is an independent relaxed atomic with no happens-before
 * relation to the GPU or to other encoding threads; a snapshot is four
 * independent loads and a reset four independent stores. Both are only
 * meaningful while no eval is in flight on any thread. Without the Metal
 * backend every counter reads 0. Any out-parameter may be NULL.
 *
 * Not part of mlx-c: this shim lives in mlx-swift's Cmlx target only
 * (numen-tech/gemma4-qat#181).
 */
void mlx_counters_snapshot(
    uint64_t* dispatches,
    uint64_t* commits,
    uint64_t* syncs,
    uint64_t* waits);

/** Zero every counter (only while no eval is in flight). */
void mlx_counters_reset(void);

/**
 * Two more of the same counters, under the same rules: `barriers`, the memory
 * barriers the compute encoders inserted (one where a dispatch reads or writes
 * what an earlier dispatch of its encoder wrote or read, so the runs between
 * them are what the GPU may execute concurrently), and `encoders`, the compute
 * encoders begun. Both read 0 below `mlx_eval_level_order_version() >= 1` and
 * without Metal. Either out-parameter may be NULL. Not part of mlx-c
 * (numen-tech/gemma4-qat#1999).
 */
void mlx_counters_encoder_snapshot(uint64_t* barriers, uint64_t* encoders);

/**
 * The version of the Apple6 (A13) MMA-free route the vendored numen-tech/mlx
 * core carries (`mlx::core::metal::kApple6RouteVersion`, gpu_family.h), 0 if
 * it carries none. Constant per build; a package that opens an A13 allowlist
 * must require >= 1 (numen-tech/gemma4-qat#703). Not part of mlx-c.
 */
int mlx_apple6_route_version(void);

/**
 * The version of the NAX kill switch the vendored numen-tech/mlx core carries
 * (`mlx::core::metal::kNaxDisableEnvVersion`, device.h), 0 if it carries
 * none. 1: `MLX_DISABLE_NAX=1`, set before the first GPU op, turns every NAX
 * (gen >= 18) route off (numen-tech/gemma4-qat#1085). 2: also `MLX_METAL_NAX=1`
 * (NAX from gen 17) and `=0` (off), and the kernel trace below
 * (numen-tech/gemma4-qat#312). Constant per build. Not part of mlx-c.
 */
int mlx_nax_disable_env_version(void);

/**
 * The version of the split-K quantized matmul's NAX route the vendored
 * numen-tech/mlx core carries (`mlx::core::metal::kQmmSplitkNaxVersion`,
 * device.h), 0 if it carries none. 1: on a NAX GPU an affine 2/4/8-bit split-K
 * qmm of group size 32/64/128 takes the tensor-unit body (FP16 input, FP32
 * under `MLX_ENABLE_TF32`), `MLX_DISABLE_QMM_SPLITK_NAX=1` turns it off, and a
 * GPU without NAX never compiles it (numen-tech/gemma4-qat#315). Constant per
 * build. Not part of mlx-c.
 */
int mlx_qmm_splitk_nax_version(void);

/**
 * The version of `mlx::core::metal::nonresident_array` the vendored
 * numen-tech/mlx core carries (`kNonresidentArrayVersion`, device.h), 0 if it
 * carries none. 1: `mlx_array_new_data_managed_payload_nonresident` makes a
 * no-copy array whose Metal buffer never joins the residency sets, so raising
 * the wired limit never wires it (numen-tech/gemma4-qat#1228). Constant per
 * build. Not part of mlx-c.
 */
int mlx_nonresident_array_version(void);

/**
 * The version of the affine qmv_mma route the vendored numen-tech/mlx core
 * carries (`mlx::core::metal::kQmvMmaVersion`, device.h), 0 if it carries
 * none. 1: `MLX_QMV_MMA=1` (never cached, off by default) routes an affine
 * 4/8-bit transposed quantized matmul of 4-16 rows (3-16 below GPU gen 15) to
 * ml-explore/mlx#4787's `affine_qmv_mma` on a GPU without NAX
 * (numen-tech/gemma4-qat#1701). 2: `mlx_set_qmv_mma` and `mlx_qmv_mma_device`.
 * Constant per build. Not part of mlx-c.
 */
int mlx_qmv_mma_version(void);

/**
 * The version of the implied-bias gather kernels the vendored numen-tech/mlx
 * core carries (`mlx::core::metal::kGatherImpliedBiasVersion`, device.h), 0 if
 * it carries none. 1: an indexed `mlx_gather_qmm` keeps a 0-d implied-bias
 * factor for a transposed product of one row per matrix on the GPU (unpromoted
 * scales, 1/2/4/8 bits), and the affine `gather_qmv`, `gather_qmv_fast`,
 * `gather_qmm_rhs` and `gather_qmm_rhs_nax` kernels form the bias from it;
 * every other indexed call materializes the bias, as every call does below 1
 * (numen-tech/gemma4-qat#1833).
 * Constant per build. Not part of mlx-c.
 */
int mlx_gather_implied_bias_version(void);

/**
 * The version of the row-tile switch of the NAX sorted gather the vendored
 * numen-tech/mlx core carries
 * (`mlx::core::metal::kGatherQmmTile64MinRowsVersion`, device.h), 0 if it
 * carries none. 1: `MLX_GATHER_QMM_TILE64_MIN_ROWS=<n>`, a whole number from 1
 * to 65536 read on every call, makes a sorted `mlx_gather_qmm` on a GPU with
 * NAX take its 64-row tile from n rows per expert instead of from 64; the bits
 * do not depend on the tile. Unset, nothing changes
 * (numen-tech/gemma4-qat#2434). Constant per build. Not part of mlx-c.
 */
int mlx_gather_qmm_tile64_min_rows_version(void);

/**
 * The version of the head-dim-512 prefill route the vendored numen-tech/mlx
 * core carries (`mlx::core::metal::kSdpaD512PrefillVersion`, device.h), 0 if
 * it carries none. 1: `mlx_set_sdpa_d512_prefill(1)` (off by default) lets a
 * causal head-dim-512 attention of 9 or more query rows with no array mask,
 * sinks or logsumexp take the fused d512 paths (the blocked path on a GPU
 * without NAX, the NAX d512 kernel on a NAX GPU) instead of the unfused path
 * and its [heads x rows x keys] scores (numen-tech/gemma4-qat#1972). 2: the
 * route takes the blocked path on a NAX GPU too, never the NAX d512 kernel
 * (its output is within an fp16 ulp or two of the unfused path's, not
 * promised equal). Constant per build. Not part of mlx-c.
 */
int mlx_sdpa_d512_prefill_version(void);

/**
 * `mlx::core::metal::set_sdpa_d512_prefill(enabled != 0)`: turns the
 * head-dim-512 prefill route on or off for the process (a host that switches it
 * per model load). Read when an attention op is built. Needs
 * `mlx_sdpa_d512_prefill_version() >= 1`. Not part of mlx-c.
 */
void mlx_set_sdpa_d512_prefill(int enabled);

/**
 * `mlx::core::metal::sdpa_d512_prefill()`: 1 while the head-dim-512 prefill
 * route is on, else 0. Needs `mlx_sdpa_d512_prefill_version() >= 1`. Not part
 * of mlx-c.
 */
int mlx_sdpa_d512_prefill(void);

/**
 * `mlx::core::metal::set_qmv_mma(enabled != 0)`: turns the affine qmv_mma route
 * on or off for the process, as `MLX_QMV_MMA=1` does, without touching the
 * environment (a host that switches it per model load; setenv/unsetenv may race
 * another thread's dispatch). The route is on while either is. Needs
 * `mlx_qmv_mma_version() >= 2`. Not part of mlx-c.
 */
void mlx_set_qmv_mma(int enabled);

/**
 * The version of the set of upstream routes the vendored numen-tech/mlx core
 * carries off by default (`mlx::core::metal::kUpstreamRoutesVersion`,
 * device.h), 0 if it carries none. 1 (the v0.32.5 sync,
 * numen-tech/gemma4-qat#1696): `MLX_QMV_MMA=2` (upstream's whole qmv_mma /
 * qmv_nax rule), `MLX_QMM_NAX_STAGED=1` (the staged NAX qmm, the NAX split-K
 * kernel and the mid-row NAX qmm) and `MLX_SDPA_SPLIT=1` (sdpa_split), each
 * read from the environment on every call that passes the route's shape
 * tests. Each one changes the result's low bits. Constant per build. Not part
 * of mlx-c.
 */
int mlx_upstream_routes_version(void);

/**
 * `mlx::core::metal::qmv_mma_device()`: 1 when this GPU can take the affine
 * qmv_mma route at all (no NAX, not Apple6, not an Ultra), else 0. Needs
 * `mlx_qmv_mma_version() >= 2`. Not part of mlx-c.
 */
int mlx_qmv_mma_device(void);

/**
 * The version of the quantized-matmul row-stride route the vendored
 * numen-tech/mlx core carries (`mlx::core::metal::kQuantizedRowStrideVersion`,
 * device.h), 0 if it carries none. 1: under `mlx_set_quantized_row_stride(1)`
 * or `MLX_QMM_ROW_STRIDE=1` (off by default) an affine 4/8-bit
 * `mlx_quantized_matmul` with an explicit bias reads a w, scales or biases
 * whose rows are a row stride apart (a view of some columns of a wider array)
 * in place, through the "_rs" twins of qmv, qmv_fast, qmv_wide, qmv_wide_rr,
 * qmm_t, qmm_t_nax, qvm, qvm_split_k, qmm_n and qmm_n_nax, instead of copying
 * it; qmv_quad, qmv_mma, the split-K qmm and Apple6 copy as before
 * (numen-tech/gemma4-qat#1973). Constant per build. Not part of mlx-c.
 */
int mlx_quantized_row_stride_version(void);

/**
 * `mlx::core::metal::set_quantized_row_stride(enabled != 0)`: turns the
 * quantized-matmul row-stride route on or off for the process without touching
 * the environment. `MLX_QMM_ROW_STRIDE`, when set, decides alone (`1` on,
 * anything else off). Needs `mlx_quantized_row_stride_version() >= 1`. Not
 * part of mlx-c.
 */
void mlx_set_quantized_row_stride(int enabled);

/**
 * The version of the eval level order the vendored numen-tech/mlx core carries
 * (`mlx::core::kEvalLevelOrderVersion`, transforms.h), 0 if it carries none.
 * 1: under `mlx_set_eval_level_order(1)` or `MLX_EVAL_LEVEL_ORDER=1` (off by
 * default) an eval encodes its arrays by launch level (the number of kernel
 * launches on an array's longest path to the eval's outputs) instead of in the
 * breadth-first order of the graph's nodes, so launches that do not depend on
 * each other share a barrier epoch even when the chains they sit on hold
 * different numbers of reshapes, slices and other launch-free nodes. Every
 * order is a topological order of the same graph, so the values are the same
 * bits (numen-tech/gemma4-qat#1999). Constant per build. Not part of mlx-c.
 */
int mlx_eval_level_order_version(void);

/**
 * `mlx::core::set_eval_level_order(enabled != 0)`: turns the eval level order
 * on or off for the process without touching the environment.
 * `MLX_EVAL_LEVEL_ORDER`, when set at the first eval, decides alone (`1` on,
 * anything else off). Needs `mlx_eval_level_order_version() >= 1`. Not part of
 * mlx-c.
 */
void mlx_set_eval_level_order(int enabled);

/**
 * The version of the one-pack gather_qmv route the vendored numen-tech/mlx core
 * carries (`mlx::core::metal::kQmvGatherP1Version`, device.h), 0 if it carries
 * none. 1: under `mlx_set_qmv_gather_p1(1)` or `MLX_QMV_GATHER_P1=1` (off by
 * default) an indexed `mlx_gather_qmm` of an mxfp4, nvfp4 or mxfp8 matrix that
 * takes the slow vector kernel (`<mode>_gather_qmv_…`: an input width off the
 * fast kernel's alignment, a multiple of 512 at 4 bits and of 256 at 8 bits,
 * such as a MoE expert stack 1,152 wide) takes `<mode>_gather_qmv_p1_…`
 * instead: the same sums in the same order, one pack of the row per thread,
 * without the guarded loads of the general kernel. The fast kernel's shapes,
 * the affine modes and an output width that is not a multiple of 8 are
 * untouched (numen-tech/gemma4-qat#1999). Constant per build. Not part of
 * mlx-c.
 */
int mlx_qmv_gather_p1_version(void);

/**
 * `mlx::core::metal::set_qmv_gather_p1(enabled != 0)`: turns the one-pack
 * gather_qmv route on or off for the process without touching the environment.
 * `MLX_QMV_GATHER_P1`, when set, decides alone (`1` on, anything else off).
 * Needs `mlx_qmv_gather_p1_version() >= 1`. Not part of mlx-c.
 */
void mlx_set_qmv_gather_p1(int enabled);

/**
 * The version of the eval back-pressure switch the vendored numen-tech/mlx
 * core carries (`mlx::core::kMaxActiveTasksEnvVersion`, transforms.h), 0 if it
 * carries none. 1: `MLX_MAX_ACTIVE_TASKS`, read once at the first eval,
 * replaces the 10 GPU tasks (command buffers) in flight above which an eval
 * commits its open streams and blocks until one completes; unset, nothing
 * changes. The limit bounds the temporaries in-flight buffers keep alive, and
 * the memory limit still applies above it (numen-tech/gemma4-qat#2311).
 * Constant per build. Not part of mlx-c.
 */
int mlx_max_active_tasks_env_version(void);

/**
 * `mlx_array_new_data_managed_payload` (mlx-c) through
 * `mlx::core::metal::nonresident_array`: a no-copy array over `data` whose
 * Metal buffer the allocator keeps out of the residency sets. `dtor(payload)`
 * runs once, when the buffer is no longer needed. Where Metal refuses the
 * pointer the core copies, as the plain constructor does. On error the result
 * is an empty array and the mlx-c error handler is called. Not part of mlx-c.
 */
mlx_array mlx_array_new_data_managed_payload_nonresident(
    void* data,
    const int* shape,
    int dim,
    mlx_dtype dtype,
    void* payload,
    void (*dtor)(void*));

/**
 * The bytes the Metal residency sets wire right now
 * (`ResidencySets::wired_size()`): every tracked allocation that fits the
 * wired limit. 0 without Metal, or where residency sets are unavailable. A
 * test reads it to prove what a raised wired limit covers
 * (numen-tech/gemma4-qat#1228). Not part of mlx-c.
 */
size_t mlx_residency_wired_bytes(void);

/**
 * 1 when the GPU's Metal residency sets are on (`ResidencySets::enabled()`: a
 * Metal 3 GPU on macOS 15 / iOS 18 or later), 0 without Metal or where they
 * are unavailable, which is where `mlx_residency_wired_bytes` always reads 0
 * (numen-tech/gemma4-qat#1228). Not part of mlx-c.
 */
int mlx_residency_sets_enabled(void);

/**
 * `mlx::core::metal::is_nax_available()`: whether this process takes the NAX
 * kernels. The first call fixes the answer for the process (it reads
 * `MLX_DISABLE_NAX` and `MLX_METAL_NAX` then), so a caller that sets either
 * must do so before this or any GPU op. Not part of mlx-c.
 */
int mlx_nax_available(void);

/**
 * `mlx::core::metal::kernel_trace_start()`: from now until the next
 * `mlx_kernel_trace_stop()`, record the name of every kernel looked up, cached
 * or not (numen-tech/gemma4-qat#312). Process-wide; one trace at a time. Not
 * part of mlx-c.
 */
void mlx_kernel_trace_start(void);

/**
 * `mlx::core::metal::kernel_trace_stop()`: ends the trace and returns its names,
 * in lookup order, joined by newlines in a malloc'ed NUL-terminated string the
 * caller frees. Without the Metal backend, an empty string. Not part of mlx-c.
 */
char* mlx_kernel_trace_stop(void);

#ifdef __cplusplus
}
#endif

#endif // MLX_COUNTERS_H
