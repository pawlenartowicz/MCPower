//! `run_batch` — orchestrates N sims across a sample-size grid; host-agnostic entry point for all estimators (OLS/GLM/LME).
//!
//! Takes a borrowed `SimulationSpec`, returns an owned `BatchResult`. The PyO3 / extendr layer
//! is responsible for translating the result to numpy / R arrays. Progress + cancellation flow
//! through the `ProgressSink` trait.
//!
//! Dispatch layout (naive per-sim parallel):
//!
//! 1. Validate inputs (`sample_sizes` ordering, target indices in range,
//!    correlation matrix dimensions, scenario self-consistency).
//! 2. Build the `CritValueTable` once.
//! 3. Allocate result tensors `(n_sims × n_sample_sizes × n_targets)`.
//! 4. Collect one `&mut [u8]` slice per sim, then drive `try_for_each_init`
//!    over the sims. Each rayon worker owns a single `SimWorkspace`.
//! 5. Report progress ~50 times per run; cancel if sink returns `false` or
//!    `is_cancelled()` (polled every sim) goes true.
//!
//! TARGET- vs PREDICTOR-indexing (owning explanation — other sites cite this):
//! OLS/GLM fits return `t_sq`/`var_diag` compact at target rank (length =
//! n_targets, ordered like `spec.target_indices`); the LME fit returns them at
//! predictor index (length = p). Consumers of an MLE fit must gather through
//! `spec.target_indices` first; OLS/GLM consumers must not.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::correction::{apply_correction, apply_correction_p};
use crate::critvals::{
    BetweenWithinDf, CritValueTable, TukeyFamily, TukeyTargets, TukeyThresholds,
};
use crate::data_gen::generate_sim_data;
use crate::posthoc::evaluate_posthoc;
use crate::spec::{
    BatchResult, CorrectionMethod, EngineError, EstimatorSpec, OutcomeKind, PosthocBlockShape,
    ProgressSink, ResultShape, SimulationSpec,
};
use crate::workspace::{ReducedCritEntry, SimWorkspace};
use engine_contract::MixedTest;
use glmm::loop_advanced::{OlsScratch, OlsSuffStats, fit_suff_stats_t_sq, ols_contrast_t_sq};

/// Process-wide BOBYQA objective-eval counters — bench diagnostics only
/// (`bin/throughput.rs` reads before/after deltas around a row's warm-up run
/// to report evals/fit). Fed once per LMM/GLMM fit of a counted sim at the
/// fit call sites below (the curvature-hint pilot's fits are skipped); relaxed atomics, one add per multi-millisecond fit, so
/// the hot loop is unaffected and results cannot move.
pub mod optim_diag {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static EVALS: AtomicU64 = AtomicU64::new(0);
    static FITS: AtomicU64 = AtomicU64::new(0);
    static EVALS_CONV: AtomicU64 = AtomicU64::new(0);
    static FITS_CONV: AtomicU64 = AtomicU64::new(0);
    static FITS_PINNED: AtomicU64 = AtomicU64::new(0);

    /// One BOBYQA-backed fit: its objective-eval count, converged flag, and
    /// whether a variance component pinned at the boundary (`boundary_hit == 1`).
    #[inline]
    pub fn record_fit(n_eval: usize, converged: bool, pinned: bool) {
        EVALS.fetch_add(n_eval as u64, Relaxed);
        FITS.fetch_add(1, Relaxed);
        if converged {
            EVALS_CONV.fetch_add(n_eval as u64, Relaxed);
            FITS_CONV.fetch_add(1, Relaxed);
        }
        if pinned {
            FITS_PINNED.fetch_add(1, Relaxed);
        }
    }

    /// `[evals, fits, evals_converged, fits_converged, fits_pinned]` since
    /// process start; callers diff two snapshots — there is deliberately no reset.
    pub fn snapshot() -> [u64; 5] {
        [
            EVALS.load(Relaxed),
            FITS.load(Relaxed),
            EVALS_CONV.load(Relaxed),
            FITS_CONV.load(Relaxed),
            FITS_PINNED.load(Relaxed),
        ]
    }
}

// ---------------------------------------------------------------------------
// Thread pool — single global, set once.
// ---------------------------------------------------------------------------

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

/// Configure the rayon pool used by `run_batch`. Must be called before any
/// `run_batch` invocation; subsequent calls return `EngineError::InvalidSpec`.
pub fn set_n_threads(n: usize) -> Result<(), EngineError> {
    if n == 0 {
        return Err(EngineError::InvalidSpec(
            "set_n_threads: n must be >= 1".into(),
        ));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .map_err(|e| EngineError::InvalidSpec(format!("thread pool build failed: {e}")))?;
    POOL.set(pool).map_err(|_| {
        EngineError::InvalidSpec(
            "thread pool already initialized — set_n_threads must be called before run_batch"
                .into(),
        )
    })
}

/// Returns a reference to the global rayon pool, initializing a default
/// (all-cores) pool on first access.
fn pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .build()
            .expect("default rayon pool")
    })
}

// ---------------------------------------------------------------------------
// run_batch
// ---------------------------------------------------------------------------

/// Run `n_sims` simulations evaluated at every entry of `sample_sizes`,
/// dispatching across rayon's thread pool.
///
/// On `EngineError::Cancelled` the partially-populated `BatchResult` is
/// discarded; the host should treat the run as aborted.
pub fn run_batch(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    n_sims: u32,
    base_seed: u64,
    sink: Option<&dyn ProgressSink>,
) -> Result<BatchResult, EngineError> {
    run_batch_impl(
        spec,
        sample_sizes,
        n_sims,
        base_seed,
        sink,
        /* sequential */ false,
        None,
    )
}

/// Sequential (single-thread) variant of [`run_batch`]. Same inputs, same
/// `BatchResult` output, and — given identical `(spec, base_seed, n_sims)` —
/// bit-equal results to `run_batch`: both walk identical `pcg_mix64(base_seed,
/// sim_id)` per-sim seed paths, only the dispatch differs.
///
/// Exists for hosts that own their own worker pool (WASM Web Workers, Python
/// multiprocessing) and don't want rayon to fight with them, plus for
/// targets that can't link rayon at all. The orchestrator's
/// `single_core_find_power` is built on top of this.
pub fn run_batch_st(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    n_sims: u32,
    base_seed: u64,
    sink: Option<&dyn ProgressSink>,
) -> Result<BatchResult, EngineError> {
    run_batch_impl(
        spec,
        sample_sizes,
        n_sims,
        base_seed,
        sink,
        /* sequential */ true,
        None,
    )
}

/// Single-threaded run that also returns the per-sim squared decision statistic,
/// `(n_sims, n_targets)` row-major (marginals then contrasts; `NaN` where a sim
/// did not converge). Captures sample-size index 0 — debug always passes one
/// sample size. The `BatchResult` is bit-identical to `run_batch_st` on the same
/// `(spec, base_seed, n_sims)`.
pub fn run_batch_st_capture(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    n_sims: u32,
    base_seed: u64,
) -> Result<(BatchResult, Vec<f64>), EngineError> {
    let mut stat = Vec::new();
    let res = run_batch_impl(
        spec,
        sample_sizes,
        n_sims,
        base_seed,
        None,
        true,
        Some(&mut stat),
    )?;
    Ok((res, stat))
}

/// Sim id of the curvature-hint pilot draw. `n_sims` is a `u32`, so every
/// counted sim has an id below this one, and both stream tags
/// (`scenarios::STREAM_TAG_*`) set bits above 32, so no tagged stream of a
/// counted sim lands on it either.
const PILOT_SIM_ID: usize = u32::MAX as usize;

fn run_batch_impl(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    n_sims: u32,
    base_seed: u64,
    sink: Option<&dyn ProgressSink>,
    sequential: bool,
    mut stat_capture: Option<&mut Vec<f64>>, // (n_sims, n_targets) row-major; sequential only
) -> Result<BatchResult, EngineError> {
    let (spec_with_tables, crit, crit_boundary, posthoc_correction_crit_sq) =
        prepare_run(spec, sample_sizes)?;
    let spec = &spec_with_tables;
    let n_predictors_total = n_predictors(spec);
    let n_targets = spec.target_indices.len() + spec.contrast_pairs.len();

    let n_sample_sizes = sample_sizes.len();
    let n_targets_u32 = n_targets as u32;
    let n_sample_sizes_u32 = n_sample_sizes as u32;

    // Posthoc support — Σ C(kᵢ, 2) across blocks, where kᵢ = dummies+1.
    let posthoc_blocks: Vec<PosthocBlockShape> = posthoc_block_shapes(spec);
    let posthoc_n_contrasts: usize = posthoc_blocks.iter().map(|b| b.n_contrasts as usize).sum();
    let posthoc_contrasts: Vec<Vec<f64>> = build_posthoc_contrasts(spec)?;

    // ---------------- 3. Result allocation ----------------
    let n_sims_usize = n_sims as usize;
    let main_cell_count = n_sims_usize * n_sample_sizes * n_targets;
    let posthoc_cell_count = n_sims_usize * n_sample_sizes * posthoc_n_contrasts;
    let converged_count = n_sims_usize * n_sample_sizes;

    let mut uncorrected = vec![0u8; main_cell_count];
    let mut corrected = vec![0u8; main_cell_count];
    let mut posthoc_unc = vec![0u8; posthoc_cell_count];
    let mut posthoc_cor = vec![0u8; posthoc_cell_count];
    let mut converged = vec![0u8; converged_count];
    let mut boundary_hit = vec![0u8; converged_count];
    // Parallel to boundary_hit: per-component pinned bitmask (general lmm path);
    // Brent path writes bit 0 = boundary_hit == 1; OLS/Glm leave 0.
    let mut pinned_components = vec![0u64; converged_count];
    // Parallel to converged: estimated random-intercept variance τ̂² (GLMM branch
    // only). NaN-initialised; only the Glm+cluster path writes it, so every other
    // estimator leaves NaN (mirrors the contract — finite ⇒ a GLMM fit ran).
    let mut tau_squared_hat = vec![f64::NAN; converged_count];
    // Parallel to converged: realized event rate mean(y[..N]) of the rows fitted
    // at each grid point. Written for a Binary outcome whatever the estimator
    // (a property of the data, not of the fit); NaN for every other outcome.
    let mut event_rate = vec![f64::NAN; converged_count];
    // Joint Wald-χ² significance buffers — `(n_sims × n_sample_sizes)`,
    // sim-major.
    let mut joint_unc = vec![0u8; converged_count];
    let mut joint_cor = vec![0u8; converged_count];
    let overall_count = if spec.report_overall {
        n_sims_usize * n_sample_sizes
    } else {
        0
    };
    let mut overall = vec![0u8; overall_count];

    // n_factors used both in the early-exit guard and in the parallel loop.
    let n_factors = spec.factor_n_levels.len();

    if n_sims == 0 {
        return Ok(BatchResult {
            uncorrected,
            corrected,
            posthoc_unc,
            posthoc_cor,
            converged,
            boundary_hit,
            pinned_components,
            joint_unc,
            joint_cor,
            overall,
            factor_excluded: vec![],
            tau_squared_hat: vec![f64::NAN; n_sims_usize * n_sample_sizes],
            event_rate: vec![f64::NAN; n_sims_usize * n_sample_sizes],
            shape: ResultShape {
                n_sims: 0,
                n_sample_sizes: n_sample_sizes_u32,
                n_targets: n_targets_u32,
                posthoc_blocks: posthoc_blocks.clone(),
                n_factors: n_factors as u32,
                n_variance_components: if spec.estimator == EstimatorSpec::Mle
                    || (spec.estimator == EstimatorSpec::Glm && spec.cluster.is_some())
                {
                    spec.cluster
                        .as_ref()
                        .map_or(0, |c| c.n_variance_components()) as u32
                } else {
                    0
                },
            },
        });
    }

    // ---------------- 4. Parallel sim loop ----------------
    // factor_excluded: (n_sims × n_sample_sizes × n_factors), sim-major.
    // Empty when the spec has no factors — mirrors the posthoc/overall gate pattern.
    // (n_factors declared above the n_sims == 0 guard, so it's in scope here.)
    let factor_excl_stride = n_sample_sizes * n_factors;
    let mut factor_excluded = vec![0u8; n_sims_usize * n_sample_sizes * n_factors];

    let progress_counter = AtomicU64::new(0);
    let cancelled = std::sync::atomic::AtomicBool::new(false);

    let main_row = n_targets;
    // Debug stat capture buffer: (n_sims, n_targets) row-major, NaN-initialised.
    // Populated only on the sequential path (sample-size index 0 per sim).
    if let Some(cap) = stat_capture.as_deref_mut() {
        cap.clear();
        cap.resize(n_sims as usize * main_row, f64::NAN);
    }
    let posthoc_row = posthoc_n_contrasts;
    let sim_main_stride = n_sample_sizes * main_row;
    let sim_posthoc_stride = n_sample_sizes * posthoc_row;
    let sim_converged_stride = n_sample_sizes;

    let cancelled_ref = &cancelled;
    let counter_ref = &progress_counter;

    // Report ~50 times per run, regardless of n_sims.
    let progress_step = (n_sims as u64 / 50).max(1);

    let new_workspace = || new_sim_workspace(spec, sample_sizes);

    // ---------------- 4a. Curvature-hint pilot ----------------
    // Host-supplied hints replace the pilot. A part glmm rejects is no hint
    // for its grid point, the same as a pilot that did not converge.
    let hints = match &spec.curvature_hints {
        Some(parts) => {
            if !parts.is_empty() && parts.len() != sample_sizes.len() {
                return Err(EngineError::InvalidSpec(format!(
                    "curvature_hints has {} entries but the grid has {} points",
                    parts.len(),
                    sample_sizes.len()
                )));
            }
            parts
                .iter()
                .map(|p| {
                    p.as_ref().and_then(|p| {
                        glmm::loop_advanced::CurvatureHint::from_parts(
                            p.dim,
                            &p.inv_hessian,
                            p.units,
                        )
                    })
                })
                .collect()
        }
        None => pilot_hints(
            spec,
            sample_sizes,
            base_seed,
            &crit,
            crit_boundary.as_ref(),
            cancelled_ref,
        )?,
    };
    let hints = &hints[..];

    // One mutable slice per sim, collected serially. Posthoc is Option so the
    // no-contrasts case (empty backing Vec) still yields n_sims iterations
    // rather than truncating the zipped parallel iterator to length 0.
    //
    // Main buffers: when sim_main_stride == 0 (n_targets == 0), the backing
    // Vec is empty and chunks_exact_mut(0) would panic. Mirror the posthoc
    // empty-buffer pattern: produce n_sims empty &mut [] slices instead.
    let unc_per_sim: Vec<&mut [u8]> = if sim_main_stride == 0 {
        (0..n_sims_usize).map(|_| &mut [][..]).collect()
    } else {
        uncorrected.chunks_exact_mut(sim_main_stride).collect()
    };
    let cor_per_sim: Vec<&mut [u8]> = if sim_main_stride == 0 {
        (0..n_sims_usize).map(|_| &mut [][..]).collect()
    } else {
        corrected.chunks_exact_mut(sim_main_stride).collect()
    };
    let conv_per_sim: Vec<&mut [u8]> = converged.chunks_exact_mut(sim_converged_stride).collect();
    let bh_per_sim: Vec<&mut [u8]> = boundary_hit
        .chunks_exact_mut(sim_converged_stride)
        .collect();
    let pc_per_sim: Vec<&mut [u64]> = pinned_components
        .chunks_exact_mut(sim_converged_stride)
        .collect();
    // τ̂² and event-rate rows travel as one pair so the zip below stays one level.
    let tau_per_sim: Vec<(&mut [f64], &mut [f64])> = tau_squared_hat
        .chunks_exact_mut(sim_converged_stride)
        .zip(event_rate.chunks_exact_mut(sim_converged_stride))
        .collect();
    let joint_unc_per_sim: Vec<&mut [u8]> =
        joint_unc.chunks_exact_mut(sim_converged_stride).collect();
    let joint_cor_per_sim: Vec<&mut [u8]> =
        joint_cor.chunks_exact_mut(sim_converged_stride).collect();
    let post_unc_per_sim: Vec<Option<&mut [u8]>> = if posthoc_n_contrasts == 0 {
        (0..n_sims_usize).map(|_| None).collect()
    } else {
        posthoc_unc
            .chunks_exact_mut(sim_posthoc_stride)
            .map(Some)
            .collect()
    };
    let post_cor_per_sim: Vec<Option<&mut [u8]>> = if posthoc_n_contrasts == 0 {
        (0..n_sims_usize).map(|_| None).collect()
    } else {
        posthoc_cor
            .chunks_exact_mut(sim_posthoc_stride)
            .map(Some)
            .collect()
    };
    let overall_per_sim: Vec<Option<&mut [u8]>> = if spec.report_overall {
        overall
            .chunks_exact_mut(sim_converged_stride)
            .map(Some)
            .collect()
    } else {
        (0..n_sims_usize).map(|_| None).collect()
    };
    // factor_excluded per-sim slices: empty-stride guard mirrors the unc_per_sim pattern
    // (chunks_exact_mut(0) panics; n_factors == 0 → produce n_sims empty &mut [] slices).
    let fx_per_sim: Vec<&mut [u8]> = if factor_excl_stride == 0 {
        (0..n_sims_usize).map(|_| &mut [][..]).collect()
    } else {
        factor_excluded
            .chunks_exact_mut(factor_excl_stride)
            .collect()
    };

    // The per-sim body (`run_one_sim`) is family-agnostic at the call site.
    // Dispatch differs only in `for` vs `try_for_each_init`; the body, the
    // cancellation check, and the progress reporting are identical between
    // sequential and parallel paths.
    let result: Result<(), EngineError> = if sequential {
        // Sequential dispatch — one workspace, no rayon. Used by `run_batch_st`
        // and the WASM-friendly orchestrator entry `single_core_find_power`.
        let mut ws = new_workspace();
        let zipped = unc_per_sim
            .into_iter()
            .zip(cor_per_sim)
            .zip(conv_per_sim)
            .zip(bh_per_sim)
            .zip(pc_per_sim)
            .zip(tau_per_sim)
            .zip(post_unc_per_sim)
            .zip(post_cor_per_sim)
            .zip(joint_unc_per_sim)
            .zip(joint_cor_per_sim)
            .zip(overall_per_sim)
            .zip(fx_per_sim)
            .enumerate();
        let mut step_result: Result<(), EngineError> = Ok(());
        for (
            sim_id,
            (
                (
                    (
                        (
                            (
                                ((((((unc, cor), conv), bh), pc), (tau, er)), post_unc_slice),
                                post_cor_slice,
                            ),
                            joint_unc_slice,
                        ),
                        joint_cor_slice,
                    ),
                    overall_slice,
                ),
                fx,
            ),
        ) in zipped
        {
            let stat_row = stat_capture
                .as_deref_mut()
                .map(|v| &mut v[sim_id * main_row..(sim_id + 1) * main_row]);
            if let Err(e) = run_one_sim(
                &mut ws,
                sim_id,
                spec,
                sample_sizes,
                base_seed,
                &crit,
                crit_boundary.as_ref(),
                &posthoc_contrasts,
                &posthoc_blocks,
                &posthoc_correction_crit_sq,
                n_predictors_total,
                main_row,
                posthoc_row,
                n_factors,
                unc,
                cor,
                conv,
                bh,
                pc,
                tau,
                er,
                joint_unc_slice,
                joint_cor_slice,
                post_unc_slice,
                post_cor_slice,
                overall_slice,
                fx,
                cancelled_ref,
                stat_row,
                hints,
            ) {
                step_result = Err(e);
                break;
            }
            if let Err(e) = report_progress(
                counter_ref,
                cancelled_ref,
                progress_step,
                n_sims as u64,
                sink,
            ) {
                step_result = Err(e);
                break;
            }
        }
        step_result
    } else {
        pool().install(|| {
            unc_per_sim
                .into_par_iter()
                .zip(cor_per_sim)
                .zip(conv_per_sim)
                .zip(bh_per_sim)
                .zip(pc_per_sim)
                .zip(tau_per_sim)
                .zip(post_unc_per_sim)
                .zip(post_cor_per_sim)
                .zip(joint_unc_per_sim)
                .zip(joint_cor_per_sim)
                .zip(overall_per_sim)
                .zip(fx_per_sim)
                .enumerate()
                .try_for_each_init(
                    new_workspace,
                    |ws,
                     (
                        sim_id,
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (((((unc, cor), conv), bh), pc), (tau, er)),
                                                mut post_unc_slice,
                                            ),
                                            mut post_cor_slice,
                                        ),
                                        joint_unc_slice,
                                    ),
                                    joint_cor_slice,
                                ),
                                mut overall_slice,
                            ),
                            fx,
                        ),
                    )| {
                        run_one_sim(
                            ws,
                            sim_id,
                            spec,
                            sample_sizes,
                            base_seed,
                            &crit,
                            crit_boundary.as_ref(),
                            &posthoc_contrasts,
                            &posthoc_blocks,
                            &posthoc_correction_crit_sq,
                            n_predictors_total,
                            main_row,
                            posthoc_row,
                            n_factors,
                            unc,
                            cor,
                            conv,
                            bh,
                            pc,
                            tau,
                            er,
                            joint_unc_slice,
                            joint_cor_slice,
                            post_unc_slice.as_deref_mut(),
                            post_cor_slice.as_deref_mut(),
                            overall_slice.as_deref_mut(),
                            fx,
                            cancelled_ref,
                            None, // stat capture is sequential-only
                            hints,
                        )?;
                        report_progress(
                            counter_ref,
                            cancelled_ref,
                            progress_step,
                            n_sims as u64,
                            sink,
                        )?;
                        Ok(())
                    },
                )
        })
    };
    result?;

    Ok(BatchResult {
        uncorrected,
        corrected,
        posthoc_unc,
        posthoc_cor,
        converged,
        boundary_hit,
        pinned_components,
        joint_unc,
        joint_cor,
        overall,
        factor_excluded,
        tau_squared_hat,
        event_rate,
        shape: ResultShape {
            n_sims,
            n_sample_sizes: n_sample_sizes_u32,
            n_targets: n_targets_u32,
            posthoc_blocks,
            n_factors: n_factors as u32,
            n_variance_components: if spec.estimator == EstimatorSpec::Mle
                || (spec.estimator == EstimatorSpec::Glm && spec.cluster.is_some())
            {
                spec.cluster
                    .as_ref()
                    .map_or(0, |c| c.n_variance_components()) as u32
            } else {
                0
            },
        },
    })
}

/// Validates a run and prepares what every sim of it reads: the spec with its
/// lookup tables filled, and the crit tables (live, collapsed twin, posthoc
/// correction). Shared by `run_batch_impl` and `curvature_hints`, so the
/// debug path's pilot runs on exactly the batch's inputs.
#[allow(clippy::type_complexity)]
fn prepare_run(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
) -> Result<
    (
        SimulationSpec,
        CritValueTable,
        Option<CritValueTable>,
        Vec<Vec<f64>>,
    ),
    EngineError,
> {
    // ---------------- 1. Validation ----------------
    // The mixed arms' grid-sequential θ̂ warm-start carries the previous grid
    // point's θ̂ forward, which is only meaningful walking ascending N. Nothing
    // else in the batch depends on the order, so this pins the carry's premise.
    debug_assert!(
        sample_sizes.windows(2).all(|w| w[0] <= w[1]),
        "sample_sizes must be ascending — the mixed θ̂ warm-start carry assumes it"
    );
    // exhaustiveness guard: adding a new EstimatorSpec variant forces a compile error here.
    match spec.estimator {
        EstimatorSpec::Ols | EstimatorSpec::Glm | EstimatorSpec::Mle => {}
    }
    // Mle requires a ClusterSpec.
    if spec.estimator == EstimatorSpec::Mle && spec.cluster.is_none() {
        return Err(EngineError::InvalidSpec(
            "estimator Mle requires ClusterSpec".into(),
        ));
    }
    // cluster=Some is valid with Ols (generate-clustered/solve-OLS) and with
    // Glm — data_gen keys cluster draws on cluster.is_some() — so no family
    // guard rejects a clustered Ols/Glm spec here.

    // Posthoc is Ols-only (preserves both old Logit and LME posthoc gates).
    if !spec.posthoc.is_empty() && spec.estimator != EstimatorSpec::Ols {
        return Err(EngineError::InvalidSpec(
            "posthoc tests are only supported for estimator=Ols".into(),
        ));
    }
    // Contrasts are tested on OLS and on the unclustered GLM. The mixed arms
    // (Mle, and Glm with a cluster) fill only the marginal slots.
    let glm_unclustered = spec.estimator == EstimatorSpec::Glm && spec.cluster.is_none();
    if !spec.contrast_pairs.is_empty() && spec.estimator != EstimatorSpec::Ols && !glm_unclustered {
        return Err(EngineError::InvalidSpec(
            "contrasts are only supported for linear and unclustered binary or count models".into(),
        ));
    }
    if sample_sizes.is_empty() {
        return Err(EngineError::InvalidSpec(
            "sample_sizes must be non-empty".into(),
        ));
    }
    for w in sample_sizes.windows(2) {
        if w[1] <= w[0] {
            return Err(EngineError::InvalidSpec(format!(
                "sample_sizes must be strictly increasing; got {} then {}",
                w[0], w[1]
            )));
        }
    }
    if sample_sizes[0] == 0 {
        return Err(EngineError::InvalidSpec(
            "sample_sizes[0] must be > 0".into(),
        ));
    }
    // The per-cluster random-effect draw buffers are sized once, from the
    // largest sample size, by flooring `max_n / cluster_size` — but the
    // row→cluster map sends a remainder row to one further cluster, whose draw
    // would then sit past the end of those buffers. So the grid must END on a
    // complete cluster (an intermediate point may carry a partial trailing one:
    // its draws are already allocated).
    if let Some(cluster) = spec.cluster.as_ref() {
        if let crate::spec::ClusterSizing::FixedSize { cluster_size } = cluster.sizing {
            let size = cluster_size.max(1);
            let max_n = *sample_sizes.last().expect("sample_sizes is non-empty");
            if max_n % size != 0 {
                return Err(EngineError::InvalidSpec(format!(
                    "largest sample_size {max_n} is not a multiple of cluster_size {size}; \
                     a FixedSize design must end on a complete cluster"
                )));
            }
        }
    }

    let n_non_factor = spec.n_non_factor as usize;
    let n_factor_dummies = spec.n_factor_dummies as usize;
    let n_predictors_total = n_predictors(spec);
    if spec.correlation.len() != n_non_factor * n_non_factor {
        return Err(EngineError::InvalidSpec(format!(
            "correlation length {} does not match n_non_factor² = {}",
            spec.correlation.len(),
            n_non_factor * n_non_factor
        )));
    }
    if spec.var_types.len() != n_non_factor {
        return Err(EngineError::InvalidSpec(format!(
            "var_types length {} does not match n_non_factor {}",
            spec.var_types.len(),
            n_non_factor
        )));
    }
    if spec.effect_sizes.len() != n_predictors_total {
        return Err(EngineError::InvalidSpec(format!(
            "effect_sizes length {} does not match n_predictors {} (1 intercept + {} non_factor + {} factor dummies)",
            spec.effect_sizes.len(),
            n_predictors_total,
            n_non_factor,
            n_factor_dummies
        )));
    }
    // Factor proportions must sum across factor_n_levels.
    let mut expected_props = 0usize;
    for &lv in &spec.factor_n_levels {
        if lv < 2 {
            return Err(EngineError::InvalidSpec(format!(
                "factor_n_levels entries must be >= 2; got {lv}"
            )));
        }
        expected_props = expected_props.saturating_add(lv as usize);
    }
    if spec.factor_proportions.len() != expected_props {
        return Err(EngineError::InvalidSpec(format!(
            "factor_proportions length {} does not match Σfactor_n_levels {}",
            spec.factor_proportions.len(),
            expected_props
        )));
    }
    for &ti in &spec.target_indices {
        if (ti as usize) >= n_predictors_total {
            return Err(EngineError::InvalidSpec(format!(
                "target_indices entry {ti} out of range (n_predictors = {n_predictors_total})"
            )));
        }
    }
    for &(p, n) in &spec.contrast_pairs {
        if (p as usize) >= n_predictors_total {
            return Err(EngineError::InvalidSpec(format!(
                "contrast_pairs positive {p} out of range (n_predictors = {n_predictors_total})"
            )));
        }
        if (n as usize) >= n_predictors_total {
            return Err(EngineError::InvalidSpec(format!(
                "contrast_pairs negative {n} out of range (n_predictors = {n_predictors_total})"
            )));
        }
    }

    // PSD validation of correlation: a trial Cholesky of an owned copy.
    if n_non_factor > 0 {
        let mut tmp = faer::Mat::<f64>::zeros(n_non_factor, n_non_factor);
        for j in 0..n_non_factor {
            for i in 0..n_non_factor {
                tmp[(i, j)] = spec.correlation[j * n_non_factor + i];
            }
        }
        crate::correlation::factor_only(tmp.as_mut())
            .map_err(|_| EngineError::CorrelationNotPSD)?;
    }

    // Build the t(3) lookup table once per run. Cheap (RESOLUTION = 2048 f64s)
    // and required only by DIST_HIGH_KURTOSIS, but always-on so a scenario
    // perturbation that swaps to DIST_HIGH_KURTOSIS still has the table.
    // Mirrored by introspect::capture_sim0_data — change together.
    let mut spec_with_tables = spec.clone();
    spec_with_tables.t3_table = Some(crate::marginals::T3PpfTable::build_default());
    spec_with_tables.het_coeffs = spec_with_tables.compute_het_coeffs();
    let spec = &spec_with_tables;

    // ---------------- 2. CritValueTable ----------------
    // One authority for every df-dependent threshold: the same builder also
    // produces the reduced-model tables for sparse-exclusion rounds (see
    // `reduced_crit_entry`), so reduced thresholds cannot drift from these.
    //
    // Built at the FITTED width, not the generation width. A `test_formula` is
    // spec-constant, so when it drops columns every sim decides against a
    // reduced table and this one is never read for a threshold — sizing it at
    // the full design would let its df guards (`N − P`, and the between-within
    // `g − p_between`) refuse a run over numbers no fit ever uses. Without a
    // `test_formula` the keep-set is every column, so this is the full design.
    let entry_flags = vec![0u8; spec.factor_n_levels.len()];
    let mut entry_kept_cols: Vec<u32> = Vec::new();
    let mut entry_col_remap = vec![-1i32; n_predictors_total];
    let p_entry = build_exclusion_remap(
        spec,
        &entry_flags,
        &mut entry_kept_cols,
        &mut entry_col_remap,
    );
    let p_between_entry = crate::critvals::between_column_count(spec, Some(&entry_kept_cols));
    // Planned before the tables, which read it off the spec, as are the
    // sparse-exclusion rebuilds and the per-draw Satterthwaite decisions.
    let tukey_thresholds =
        plan_tukey_thresholds(spec, sample_sizes, p_entry as u32, p_between_entry)?;
    spec_with_tables.tukey_thresholds = tukey_thresholds;
    let spec = &spec_with_tables;
    let (crit, crit_boundary, posthoc_correction_crit_sq) =
        build_crit_tables(spec, sample_sizes, p_entry as u32, p_between_entry)?;
    Ok((
        spec_with_tables,
        crit,
        crit_boundary,
        posthoc_correction_crit_sq,
    ))
}

/// Intercept + continuous + factor dummies + interactions: the full-design width.
fn n_predictors(spec: &SimulationSpec) -> usize {
    1 + spec.n_non_factor as usize + spec.n_factor_dummies as usize + spec.interactions.len()
}

/// One sim workspace, as the pilot and both dispatch paths build it.
fn new_sim_workspace(spec: &SimulationSpec, sample_sizes: &[u32]) -> SimWorkspace {
    let n_predictors_total = n_predictors(spec);
    let n_targets = spec.target_indices.len() + spec.contrast_pairs.len();
    let mut ws = SimWorkspace::new(
        *sample_sizes.last().expect("sample_sizes is non-empty") as usize,
        n_predictors_total,
        spec.n_non_factor as usize,
        spec.factor_n_levels.len(),
        spec.cluster.as_ref(),
    );
    // The OLS branch reuses lme_joint_rhs as t² scratch over ALL test
    // targets (marginals + contrasts), which can exceed P when a factor's
    // full pairwise contrast set is requested — grow it up front so the
    // hot loop stays allocation-free. LME consumers only take [..P] views,
    // so the extra tail is inert there.
    ws.lme_joint_rhs
        .resize(n_predictors_total.max(n_targets), 0.0);
    // The GLM arm writes marginals + contrasts through this scratch, likewise.
    ws.compact_t_sq_scratch
        .resize(n_predictors_total.max(n_targets), 0.0);
    // One `fit_on` workspace + ids per grid point; `None` for OLS /
    // unclustered GLM. Bound before the assignment so the `&ws.*` id borrows
    // end before `ws.mixed*` is written.
    let mixed_built = crate::mixed_workspace::build_mixed_workspaces(
        spec,
        sample_sizes,
        n_predictors_total,
        &ws.cluster_ids,
        &ws.extra_grouping_ids,
    );
    if let Some((mixed, mixed_ids, mixed_opts)) = mixed_built {
        ws.mixed = mixed;
        ws.mixed_ids = mixed_ids;
        ws.mixed_opts = mixed_opts;
    }
    ws
}

/// The curvature-hint pilot.
///
/// One extra draw on a reserved sim id, fitted on the calling thread before
/// the sims are dispatched. Each grid point's hot-path mixed workspace then
/// yields a frozen curvature hint (glmm `curvature_hint`) that every sim's
/// fit at that grid point starts its gradient search from. The hints are a
/// function of (spec, sample_sizes, base_seed) alone, so results do not
/// depend on the thread count. A grid point has no hint where the pilot did
/// not converge, where it fitted a reduced model (the hot-path workspace
/// was not the one fitted), or where glmm's search takes none (the BOBYQA
/// routes). Empty, with no pilot run, for OLS / unclustered GLM and for the
/// shapes below, which never read a hint. The gradient-route conditions
/// mirror glmm's `gradient_route_plan` (GLMM) and `lmm_outer_optimizer` +
/// `group_regression_shape` (LMM) — recheck them on every glmm bump.
fn pilot_hints(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    base_seed: u64,
    crit: &CritValueTable,
    crit_boundary: Option<&CritValueTable>,
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<Vec<Option<glmm::loop_advanced::CurvatureHint>>, EngineError> {
    let n_predictors_total = n_predictors(spec);
    let run_pilot = spec
        .cluster
        .as_ref()
        .is_some_and(|cluster| match spec.estimator {
            EstimatorSpec::Ols => false,
            // A GLMM with a random slope does not gain from the hint (26.1 → 26.4
            // evaluations per fit from a truth start, 32.0 → 32.9 from a blind one).
            // Without slopes, the Laplace gradient route needs a second grouping
            // (n_θ ≥ 2); the AGQ one takes the single-intercept shape.
            EstimatorSpec::Glm => {
                cluster.slopes.is_empty()
                    && cluster.extra_groupings.iter().all(|g| g.slopes.is_empty())
                    && (spec.nagq > 1 || !cluster.extra_groupings.is_empty())
            }
            // An LMM under a `test_formula` only ever fits the reduced model.
            // The LMM gradient route needs primary random slopes and no other
            // grouping, and the fit reads the hint only from a truth or carried
            // start, which a single grid point without `truth_start` never has.
            EstimatorSpec::Mle => {
                !cluster.slopes.is_empty()
                    && cluster.extra_groupings.is_empty()
                    && (sample_sizes.len() > 1 || spec.scenario.truth_start)
                    && (spec.fit_columns.is_empty() || spec.fit_columns.len() >= n_predictors_total)
            }
        });
    if !run_pilot {
        return Ok(Vec::new());
    }
    let n_sample_sizes = sample_sizes.len();
    let n_targets = spec.target_indices.len() + spec.contrast_pairs.len();
    let n_factors = spec.factor_n_levels.len();
    let sim_main_stride = n_sample_sizes * n_targets;
    let mut ws = new_sim_workspace(spec, sample_sizes);
    let mut conv = vec![0u8; n_sample_sizes];
    let mut fx = vec![0u8; n_sample_sizes * n_factors];
    run_one_sim(
        &mut ws,
        PILOT_SIM_ID,
        spec,
        sample_sizes,
        base_seed,
        crit,
        crit_boundary,
        // Posthoc is Ols-only (`prepare_run` rejects it elsewhere) and the pilot
        // fits only mixed models, so it has no posthoc contrasts.
        &[],
        &[],
        &[],
        n_predictors_total,
        n_targets,
        0,
        n_factors,
        &mut vec![0u8; sim_main_stride],
        &mut vec![0u8; sim_main_stride],
        &mut conv,
        &mut vec![0u8; n_sample_sizes],
        &mut vec![0u64; n_sample_sizes],
        &mut vec![f64::NAN; n_sample_sizes],
        &mut vec![f64::NAN; n_sample_sizes],
        &mut vec![0u8; n_sample_sizes],
        &mut vec![0u8; n_sample_sizes],
        None,
        None,
        spec.report_overall
            .then(|| vec![0u8; n_sample_sizes])
            .as_deref_mut(),
        &mut fx,
        cancelled,
        None,
        &[],
    )?;
    Ok((0..n_sample_sizes)
        .map(|k| {
            let full_fit = fx[k * n_factors..(k + 1) * n_factors]
                .iter()
                .all(|&c| c == 0);
            if conv[k] == 1 && full_fit {
                glmm::loop_advanced::curvature_hint(&mut ws.mixed[k])
            } else {
                None
            }
        })
        .collect())
}

/// The curvature hints `run_batch` / `run_batch_st` fit with for `(spec,
/// sample_sizes, base_seed)`: one per grid point, or empty where no pilot
/// runs. Lets the debug path fit provided data the way the hot loop does.
pub(crate) fn curvature_hints(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    base_seed: u64,
) -> Result<Vec<Option<glmm::loop_advanced::CurvatureHint>>, EngineError> {
    let (spec, crit, crit_boundary, _) = prepare_run(spec, sample_sizes)?;
    pilot_hints(
        &spec,
        sample_sizes,
        base_seed,
        &crit,
        crit_boundary.as_ref(),
        &std::sync::atomic::AtomicBool::new(false),
    )
}

/// The curvature hints `run_batch` / `run_batch_st` would compute for
/// `(spec, sample_sizes, base_seed)`, as plain numbers: one per grid point, or
/// empty where no pilot runs. A host computes them once and puts them in
/// `spec.curvature_hints` of every single-core part, so all parts fit with
/// the same hints. Ignores any hints already on `spec`.
///
/// # Errors
/// Same failure set as `run_batch` before its sim loop.
pub fn curvature_hint_parts(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    base_seed: u64,
) -> Result<Vec<Option<engine_contract::CurvatureHintParts>>, EngineError> {
    Ok(curvature_hints(spec, sample_sizes, base_seed)?
        .into_iter()
        .map(|h| {
            h.map(|h| engine_contract::CurvatureHintParts {
                dim: h.dim(),
                inv_hessian: h.inv_hessian().to_vec(),
                units: h.units(),
            })
        })
        .collect())
}

/// A contrast pair `(p, n)` on the fitted columns through `col_remap`
/// (full-model column → reduced column, `-1` = dropped); `None` when either
/// side was dropped.
fn remap_pair(col_remap: &[i32], p: u32, n: u32) -> Option<(u32, u32)> {
    let (rp, rn) = (col_remap[p as usize], col_remap[n as usize]);
    (rp >= 0 && rn >= 0).then_some((rp as u32, rn as u32))
}

/// Each named contrast's Wald z² on a GLM fit, in `pairs` order, through the
/// fit's column remap (`None` = the full model). A pair with either side
/// dropped is NaN (not significant), as on OLS. `scratch` is length ≥ the
/// fit's p and must not be borrowed by `fit`. Empty `pairs` allocates nothing.
fn glm_contrasts_t_sq(
    fit: &glmm::loop_advanced::GlmFitView<'_>,
    pairs: &[(u32, u32)],
    col_remap: Option<&[i32]>,
    scratch: &mut [f64],
) -> Vec<f64> {
    pairs
        .iter()
        .map(|&(p, n)| {
            col_remap
                .map_or(Some((p, n)), |r| remap_pair(r, p, n))
                .map_or(f64::NAN, |(p, n)| {
                    glmm::loop_advanced::glm_contrast_t_sq(fit, p, n, scratch)
                })
        })
        .collect()
}

/// A mixed-model fit glmm refuses (a random-effect pattern too large for its
/// sparse factorization). The refusal depends on the design's size at N, not
/// on the draw, so every draw at that N would fail the same way: the run stops
/// instead of reporting a power made only of failed fits.
pub(crate) fn mixed_fit_error(n: usize, e: glmm::FitError) -> EngineError {
    EngineError::InvalidSpec(format!("the mixed model cannot be fitted at N = {n}: {e}"))
}

/// Per-sim body shared by `run_batch` (parallel) and `run_batch_st` (serial).
///
/// Cancellation is checked at entry. Progress reporting happens in the caller
/// via `report_progress` after this returns so the rayon and serial paths
/// share the exact same checkpoint cadence.
///
/// Mirror site: `introspect::fit_provided_data` tracks the three estimator
/// arms here arm-for-arm (same kernels, same injected bytes) — change them
/// together.
///
/// `introspect::fit_provided_data` deliberately does NOT mirror the sparse-factor
/// exclusion branch — debug fits provided bytes as-is so the L3 same-bytes
/// contract holds.
#[expect(
    clippy::too_many_arguments,
    reason = "per-sim body threads the full sim state explicitly so the rayon and serial paths share one checkpoint cadence"
)]
fn run_one_sim(
    ws: &mut SimWorkspace,
    sim_id: usize,
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    base_seed: u64,
    crit: &CritValueTable,
    crit_boundary: Option<&CritValueTable>,
    posthoc_contrasts: &[Vec<f64>],
    posthoc_blocks: &[PosthocBlockShape],
    posthoc_correction_crit_sq: &[Vec<f64>],
    n_predictors_total: usize,
    main_row: usize,
    posthoc_row: usize,
    n_factors: usize,
    unc: &mut [u8],
    cor: &mut [u8],
    conv: &mut [u8],
    bh: &mut [u8],
    pc: &mut [u64],
    tau_hat: &mut [f64], // per-N τ̂² row; NaN except where the GLMM branch writes it
    event_rate: &mut [f64], // per-N mean(y[..N]) row; written for a Binary outcome only
    joint_unc_slice: &mut [u8],
    joint_cor_slice: &mut [u8],
    mut post_unc_slice: Option<&mut [u8]>,
    mut post_cor_slice: Option<&mut [u8]>,
    mut overall_slice: Option<&mut [u8]>,
    fx: &mut [u8], // (n_sample_sizes × n_factors) exclusion codes for this sim
    cancelled_ref: &std::sync::atomic::AtomicBool,
    mut stat_sink: Option<&mut [f64]>, // nt-wide row for sample-size index 0, or None
    hints: &[Option<glmm::loop_advanced::CurvatureHint>], // per grid point; empty = none
) -> Result<(), EngineError> {
    if cancelled_ref.load(Ordering::Relaxed) {
        return Err(EngineError::Cancelled);
    }
    generate_sim_data(spec, sim_id as u64, base_seed, ws)?;

    // Single f32→f64 ingress widen (data_gen stays f32). Exact value-preserving
    // cast; the kernels (now f64) read x_full_f64/y_full_f64 instead of x_full.
    // Per-column contiguous slices so the cast autovectorizes (vcvtps2pd) — the
    // bounds-checked `(i, j)` form does not, and this widen is a per-sim pass
    // over the whole design, so it shows up in the OLS/LME throughput.
    {
        let n_w = ws.x_full.nrows().min(ws.x_full_f64.nrows());
        let p_w = ws.x_full.ncols().min(ws.x_full_f64.ncols());
        for j in 0..p_w {
            let src = ws.x_full.col(j).try_as_col_major().unwrap().as_slice();
            let dst = ws
                .x_full_f64
                .col_mut(j)
                .try_as_col_major_mut()
                .unwrap()
                .as_slice_mut();
            for (d, &s) in dst[..n_w].iter_mut().zip(&src[..n_w]) {
                *d = s as f64;
            }
        }
        for (d, &s) in ws.y_full_f64[..n_w].iter_mut().zip(&ws.y_full[..n_w]) {
            *d = s as f64;
        }
    }

    // Realized event rate per grid point: the fits read the prefix y[..N], so
    // one running sum over the ascending grid gives every point's mean.
    if spec.outcome_kind == OutcomeKind::Binary {
        let mut sum = 0.0f64;
        let mut last = 0usize;
        for (slot, &n) in event_rate.iter_mut().zip(sample_sizes) {
            let n = n as usize;
            sum += ws.y_full_f64[last..n].iter().sum::<f64>();
            last = n;
            *slot = sum / n as f64;
        }
    }

    // Sparse-factor exclusion state — reset per sim, grown with the grid.
    // factor_prefix_counts is in factor_proportions layout (Σ factor_n_levels
    // entries); factor_excluded_flags is one flag per factor.
    ws.factor_prefix_counts.clear();
    ws.factor_prefix_counts
        .resize(spec.factor_proportions.len(), 0);
    ws.factor_excluded_flags.clear();
    ws.factor_excluded_flags.resize(n_factors, 0);

    // `test_formula` reduced fit: a non-empty `fit_columns` that drops at least
    // one kernel column means the fitted (test) design is a strict subset of the
    // generation design, so the reduced-fit path must run even when no factor is
    // sparse-excluded. Spec-level — constant across the N-grid. Each arm ORs this
    // into its `needs_reduced_fit` trigger; the factor-only `any_excluded` still
    // drives `update_factor_exclusions` and the GLM separation fallback.
    let test_reduces = !spec.fit_columns.is_empty() && spec.fit_columns.len() < n_predictors_total;

    match spec.estimator {
        EstimatorSpec::Ols => {
            // Reset the suff-stats accumulator at the top of every
            // sim, then grow it monotonically through the sample-size
            // grid. `sample_sizes` is validated strictly increasing
            // above, so the segment slice math below is safe.
            ws.reset_suff_stats();
            let mut last_n_added: usize = 0;

            for (n_idx, &n) in sample_sizes.iter().enumerate() {
                let n_usize = n as usize;

                // Grow the accumulator from last_n_added..n_usize.
                if n_usize > last_n_added {
                    let x_seg = ws
                        .x_full_f64
                        .as_ref()
                        .subrows(last_n_added, n_usize - last_n_added);
                    let y_seg = &ws.y_full_f64[last_n_added..n_usize];
                    let mut suff = OlsSuffStats {
                        xtx: ws.suff_xtx.as_mut(),
                        xty: &mut ws.suff_xty,
                        yty: &mut ws.suff_yty,
                        sum_y: &mut ws.suff_sum_y,
                        n_rows: &mut ws.suff_n_rows,
                        panel_x: &mut ws.panel_x,
                        panel_y: &mut ws.panel_y,
                    };
                    suff.add_rows(x_seg, y_seg);
                    // Update exclusion counts for the new rows
                    // (from = last_n_added before the update).
                    // min_count == 0 ⇒ feature disabled — skip the O(rows) scan;
                    // flags stay zero from the per-sim reset.
                    if n_factors > 0 && spec.factor_min_level_count > 0 {
                        let from = last_n_added;
                        update_factor_exclusions(
                            ws.x_full.as_ref(),
                            &spec.factor_n_levels,
                            1 + spec.n_non_factor as usize,
                            from,
                            n_usize,
                            spec.factor_min_level_count,
                            &mut ws.factor_prefix_counts,
                            &mut ws.factor_excluded_flags,
                        );
                    }
                    last_n_added = n_usize;
                }

                // Inline split-borrow of `ws`. A `&mut self`
                // helper would borrow the whole struct and conflict
                // with the shared `x_full`/`y_full` reads above;
                // direct field accesses let NLL prove the storage
                // is disjoint.
                let any_excluded = ws.factor_excluded_flags.iter().any(|&c| c != 0);
                let needs_reduced_fit = any_excluded || test_reduces;

                // Exclusion scratch — round-scope locals, not workspace fields (cold path,
                // consistent with keep_dummy/reduced_contrasts). Declarations are zero-alloc;
                // real allocation happens only inside the excluded branch. Step 6.2's
                // scatter-back and the contrast/posthoc remaps read them after the fit.
                // The unused_assignments suppression covers the initial zero-alloc values
                // for excl_xtx and excl_xty: they are assigned real data in the excluded
                // branch before being passed to fit_suff_stats_t_sq; on the hot path (!needs_reduced_fit)
                // the declarations are never touched, hence the lint.
                #[allow(unused_assignments)]
                let mut excl_kept_cols: Vec<u32> = Vec::new();
                let mut excl_col_remap: Vec<i32> = Vec::new();
                let mut excl_targets: Vec<u32> = Vec::new();
                let mut excl_target_slots: Vec<usize> = Vec::new();
                #[allow(unused_assignments)]
                let mut excl_xtx = faer::Mat::<f64>::zeros(0, 0);
                #[allow(unused_assignments)]
                let mut excl_xty: Vec<f64> = Vec::new();
                // p_red: reduced predictor count (= n_predictors_total on the hot path).
                // Hoisted out of the fit branch so the overall-F block can read it (step 6.4).
                let p_red: usize;

                let scratch = OlsScratch {
                    fit_betas: &mut ws.fit_betas,
                    fit_var_diag: &mut ws.fit_var_diag,
                    fit_t_sq: &mut ws.fit_t_sq,
                    fit_u_scratch: &mut ws.fit_u_scratch,
                    fit_factor: ws.fit_factor.as_mut(),
                    fit_rhs: ws.fit_rhs.as_mut(),
                };
                let fit = if !needs_reduced_fit {
                    p_red = n_predictors_total;
                    fit_suff_stats_t_sq(
                        ws.suff_xtx.as_ref(),
                        &ws.suff_xty,
                        ws.suff_yty,
                        ws.suff_sum_y,
                        ws.suff_n_rows,
                        &spec.target_indices,
                        ws.suff_xtx_work.as_mut(),
                        scratch,
                    )
                } else {
                    // --- reduced model: gather kept rows/cols of the suff stats ---
                    excl_col_remap.resize(n_predictors_total, -1);
                    p_red = build_exclusion_remap(
                        spec,
                        &ws.factor_excluded_flags,
                        &mut excl_kept_cols,
                        &mut excl_col_remap,
                    );
                    excl_xtx = faer::Mat::<f64>::zeros(p_red, p_red);
                    excl_xty = vec![0.0; p_red];
                    // Lower-triangle gather: excl_xtx[(ri, rj)] = suff_xtx[(ci, cj)], ri ≥ rj.
                    // Validity: kept_cols is built ascending, so ri ≥ rj ⇒ ci ≥ cj — every
                    // read stays in suff_xtx's meaningful lower triangle (add_rows only
                    // writes i ≥ j). Do not reorder kept_cols.
                    for rj in 0..p_red {
                        let cj = excl_kept_cols[rj] as usize;
                        excl_xty[rj] = ws.suff_xty[cj];
                        for ri in rj..p_red {
                            let ci = excl_kept_cols[ri] as usize;
                            excl_xtx[(ri, rj)] = ws.suff_xtx[(ci, cj)];
                        }
                    }
                    // Remap marginal targets; dropped targets keep NaN t² (slot list drives scatter-back).
                    for (slot, &ti) in spec.target_indices.iter().enumerate() {
                        let r = excl_col_remap[ti as usize];
                        if r >= 0 {
                            excl_targets.push(r as u32);
                            excl_target_slots.push(slot);
                        }
                    }
                    fit_suff_stats_t_sq(
                        excl_xtx.as_ref(),
                        &excl_xty,
                        ws.suff_yty,
                        ws.suff_sum_y,
                        ws.suff_n_rows,
                        &excl_targets,
                        // The p_red×p_red top-left submatrix view satisfies the exact-size
                        // requirement (fit_suff_stats_t_sq asserts its xtx_work is p×p).
                        ws.suff_xtx_work.as_mut().submatrix_mut(0, 0, p_red, p_red),
                        scratch,
                    )
                };

                conv[n_idx] = u8::from(fit.converged);
                bh[n_idx] = 0; // OLS: never a boundary condition

                // Every df-dependent threshold for this round, from one source.
                // Hot path: the precomputed full-model table at n_idx. Excluded
                // round: a reduced-model single-N table built by the same
                // constructor (build_crit_tables at p_red columns — marginal t²,
                // correction row, post-hoc crits, and overall F all at the
                // reduced df), memoized per (N, p_red) in the workspace.
                // Disjoint-field borrow of ws (cache vs the fit_* fields held
                // by `fit`) — same split-borrow pattern as the scratch above.
                let (crit_src, crit_idx, posthoc_corr_row): (&CritValueTable, usize, &[f64]) =
                    if !needs_reduced_fit {
                        (crit, n_idx, &posthoc_correction_crit_sq[n_idx])
                    } else {
                        let e = reduced_crit_entry(
                            &mut ws.reduced_crit_cache,
                            n,
                            p_red as u32,
                            reduced_p_between(spec, &excl_kept_cols)?,
                            spec,
                        )?;
                        (&e.crit, 0, &e.posthoc_corr_row)
                    };

                let row_start = n_idx * main_row;
                let row_end = row_start + main_row;
                let unc_slice = &mut unc[row_start..row_end];
                unc_slice.fill(0);
                // Per-target under the between-within denominator df; one repeated
                // value everywhere else. Mirrors the LME and GLMM marginal reads —
                // change together.
                let t_crit_unc = &crit_src.t_crit_sq_uncorrected[crit_idx];

                // Build combined t² array: marginals followed
                // by contrast pairs. Use lme_joint_rhs as a
                // scratch buffer (length P ≥ n_targets; not
                // consumed by the OLS path).
                let n_marginals = spec.target_indices.len();
                let n_contrasts = spec.contrast_pairs.len();
                debug_assert!(
                    ws.lme_joint_rhs.len() >= n_marginals + n_contrasts,
                    "lme_joint_rhs (len={}) must be >= n_marginals({}) + \
                                         n_contrasts({}) — workspace must be sized to P ≥ \
                                         total number of OLS test targets",
                    ws.lme_joint_rhs.len(),
                    n_marginals,
                    n_contrasts,
                );
                // NaN-initialise every slot so dropped-target positions carry NaN
                // (never significant) rather than stale values from the previous n_idx.
                let all_t_sq = &mut ws.lme_joint_rhs[..n_marginals + n_contrasts];
                all_t_sq.fill(f64::NAN);
                if fit.converged {
                    if !needs_reduced_fit {
                        // Hot path: copy marginal t² values directly.
                        all_t_sq[..n_marginals].copy_from_slice(fit.t_sq);
                    } else {
                        // fit.t_sq is compact over the remapped (kept) targets.
                        for (k, &slot) in excl_target_slots.iter().enumerate() {
                            all_t_sq[slot] = fit.t_sq[k];
                        }
                    }
                    // Contrasts: remap both columns; either side dropped → NaN (non-significant).
                    // lme_u_scratch is not borrowed by fit (fit only borrows fit_betas,
                    // fit_var_diag, fit_t_sq, fit_factor, fit_rhs, fit_u_scratch — but
                    // lme_u_scratch is separate), so field-disjoint access is sound under NLL.
                    for (ci, &(p_col, n_col)) in spec.contrast_pairs.iter().enumerate() {
                        all_t_sq[n_marginals + ci] = if !needs_reduced_fit {
                            ols_contrast_t_sq(&fit, p_col, n_col, &mut ws.lme_u_scratch)
                        } else {
                            let (rp, rn) = (
                                excl_col_remap[p_col as usize],
                                excl_col_remap[n_col as usize],
                            );
                            if rp >= 0 && rn >= 0 {
                                ols_contrast_t_sq(&fit, rp as u32, rn as u32, &mut ws.lme_u_scratch)
                            } else {
                                f64::NAN
                            }
                        };
                    }
                    // Write uncorrected significance.
                    for (j, &t_sq) in all_t_sq.iter().enumerate() {
                        if !t_sq.is_nan() && t_sq > t_crit_unc[j] {
                            unc_slice[j] = 1;
                        }
                    }
                }
                // Debug stat capture (sample-size index 0 only).
                // `all_t_sq` is the marginals+contrasts squared-
                // statistic slice (NaN where not converged or where the
                // target's factor was sparse-excluded) — the
                // same array `unc` is derived from.
                if n_idx == 0 {
                    if let Some(row) = stat_sink.as_deref_mut() {
                        row.copy_from_slice(all_t_sq);
                    }
                }
                let cor_slice = &mut cor[row_start..row_end];
                if fit.converged {
                    apply_correction(
                        spec.correction_method,
                        all_t_sq,
                        &crit_src.correction_t_crit_sq[crit_idx],
                        cor_slice,
                    );
                } else {
                    cor_slice.fill(0);
                }
                if let Some(ref mut overall) = overall_slice.as_deref_mut() {
                    // crit_src already carries the reduced-df F crit on excluded
                    // rounds: F(p_red − 1, N − p_red), built by build_crit_tables —
                    // the precomputed full-P crit would be anti-conservative there.
                    let crit_overall = crit_src.overall_crit[crit_idx];
                    let mut sig: u8 = 0;
                    if fit.converged {
                        // Under exclusion, the regression has p_red predictors, not
                        // n_predictors_total — use p_red as the numerator df (step 6.4).
                        let dfn = (p_red as i64 - 1) as f64;
                        let dfd = fit.df_resid as f64;
                        if dfn >= 1.0
                            && fit.sst > 1e-10
                            && fit.rss > 0.0
                            && fit.rss.is_finite()
                            && fit.sst.is_finite()
                        {
                            let f = ((fit.sst - fit.rss) / dfn) / (fit.rss / dfd);
                            if f.is_finite() && f > crit_overall {
                                sig = 1;
                            }
                        }
                    }
                    overall[n_idx] = sig;
                }
                if let (Some(post_unc), Some(post_cor)) =
                    (post_unc_slice.as_deref_mut(), post_cor_slice.as_deref_mut())
                {
                    let post_row_start = n_idx * posthoc_row;
                    let post_row_end = post_row_start + posthoc_row;
                    if !needs_reduced_fit {
                        evaluate_posthoc(
                            &fit,
                            posthoc_contrasts,
                            posthoc_blocks,
                            crit_src.posthoc_t_crit_sq[crit_idx],
                            spec.correction_method,
                            posthoc_corr_row,
                            &mut ws.posthoc_t_sq_scratch,
                            // `lme_u_scratch` is the OLS-contrast
                            // forward-solve scratch (length P, not
                            // borrowed by `fit`); reused here.
                            &mut ws.lme_u_scratch,
                            &mut post_unc[post_row_start..post_row_end],
                            &mut post_cor[post_row_start..post_row_end],
                        );
                    } else {
                        // Under exclusion, remap each contrast vector to the reduced
                        // predictor set. If any nonzero component maps to a dropped column,
                        // zero the whole contrast — a zero contrast produces t²≈0/NaN
                        // (se_sq guard at posthoc.rs:97) and is never significant.
                        // Cold-path allocation acceptable here (excluded rounds are rare).
                        let reduced_contrasts: Vec<Vec<f64>> = posthoc_contrasts
                            .iter()
                            .map(|c| {
                                let mut rc = vec![0.0; p_red];
                                let mut dropped = false;
                                for (col, &v) in c.iter().enumerate() {
                                    if v != 0.0 {
                                        match excl_col_remap[col] {
                                            r if r >= 0 => rc[r as usize] = v,
                                            _ => {
                                                dropped = true;
                                            }
                                        }
                                    }
                                }
                                if dropped {
                                    rc.fill(0.0); // zero contrast → se_sq≈0 → not significant
                                }
                                rc
                            })
                            .collect();
                        // crit_src carries the reduced-df post-hoc crits here
                        // (uncorrected and per-contrast correction row alike).
                        evaluate_posthoc(
                            &fit,
                            &reduced_contrasts,
                            posthoc_blocks,
                            crit_src.posthoc_t_crit_sq[crit_idx],
                            spec.correction_method,
                            posthoc_corr_row,
                            &mut ws.posthoc_t_sq_scratch,
                            &mut ws.lme_u_scratch,
                            &mut post_unc[post_row_start..post_row_end],
                            &mut post_cor[post_row_start..post_row_end],
                        );
                    }
                }
                // Write exclusion flags after the fit (uniform position
                // across all three arms so a future code-2 GLM upgrade
                // can append after the fit in a consistent spot).
                if n_factors > 0 {
                    let fx_row = &mut fx[n_idx * n_factors..(n_idx + 1) * n_factors];
                    fx_row.copy_from_slice(&ws.factor_excluded_flags);
                }
            }
        }
        EstimatorSpec::Mle => {
            // No cross-N reuse: cluster_ids depend on N because
            // cluster_size = N/n_clusters changes, so each grid point has its own
            // `fit_on` workspace (`ws.mixed[n_idx]`). Posthoc is rejected at batch
            // entry above. Both the general and the (former scalar-intercept)
            // degenerate LMM now route through one `fit_on` — the retired scalar
            // Brent path is gone (Brent → BOBYQA; a deliberate numeric move on the
            // scalar-intercept case, handled in a later verification task).
            let cluster = spec.cluster.as_ref().expect("Mle requires ClusterSpec");
            let satterthwaite =
                crate::critvals::mixed_test(spec)? == Some(MixedTest::Satterthwaite);
            // Grid-sequential warm-start: no carry into the first grid point of this
            // sim. Reset per sim so nothing crosses sims (work-stolen order is
            // non-deterministic — the carry is safe only walked in ascending N by the
            // single worker owning this sim; see batch.rs:149).
            ws.has_prev = false;
            for (n_idx, &n) in sample_sizes.iter().enumerate() {
                let n_usize = n as usize;
                let p = n_predictors_total;

                // Update exclusion flags BEFORE the fit — mirrors the GLM arm's
                // placement and gating. MLE rebuilds per (sim, N), so recount from
                // 0..n_usize on every grid point; the flags always reflect the exact
                // N rows used. min_count == 0 ⇒ feature disabled — flags stay zero
                // from the per-sim reset.
                if n_factors > 0 && spec.factor_min_level_count > 0 {
                    ws.factor_prefix_counts.fill(0);
                    update_factor_exclusions(
                        ws.x_full.as_ref(),
                        &spec.factor_n_levels,
                        1 + spec.n_non_factor as usize,
                        0,
                        n_usize,
                        spec.factor_min_level_count,
                        &mut ws.factor_prefix_counts,
                        &mut ws.factor_excluded_flags,
                    );
                }

                let any_excluded = ws.factor_excluded_flags.iter().any(|&c| c != 0);
                let needs_reduced_fit = any_excluded || test_reduces;

                // Reduced-model scratch — round-scope locals, cold path (mirrors the
                // GLM arm). Zero-alloc until an excluded / test_formula round fires.
                let mut excl_kept_cols: Vec<u32> = Vec::new();
                let mut excl_col_remap: Vec<i32> = Vec::new();
                let mut excl_targets: Vec<u32> = Vec::new();
                // excl_target_slots: maps position in excl_targets back to position
                // in spec.target_indices (for scatter-back gather).
                let mut excl_target_slots: Vec<usize> = Vec::new();
                // Cold-path one-shot reduced-spec workspace; must outlive the `view`
                // borrow taken from it below. Stays `None` on the hot path (the
                // `None` init is overwritten before read on the cold path only).
                #[allow(unused_assignments)]
                let mut red_ws: Option<glmm::loop_advanced::FitWorkspace> = None;

                // p_red: reduced predictor count — n_predictors_total on the hot path.
                let p_red: usize;
                if !needs_reduced_fit {
                    p_red = p;
                } else {
                    // Cold path: build the exclusion remap (mirrors the GLM arm).
                    excl_col_remap.resize(p, -1);
                    p_red = build_exclusion_remap(
                        spec,
                        &ws.factor_excluded_flags,
                        &mut excl_kept_cols,
                        &mut excl_col_remap,
                    );
                    // Remap targets; dropped targets carry NaN in the gather below.
                    for (slot, &ti) in spec.target_indices.iter().enumerate() {
                        let r = excl_col_remap[ti as usize];
                        if r >= 0 {
                            excl_targets.push(r as u32);
                            excl_target_slots.push(slot);
                        }
                    }
                }

                let (targets_fit, view): (
                    &[u32],
                    Result<glmm::loop_advanced::FitView, glmm::FitError>,
                ) = if !needs_reduced_fit {
                    // `fit_on` takes row-major x[i·p + j]; `x_full_f64` is
                    // column-major faer, so materialize this draw's design into
                    // the row-major scratch first (a per-draw n×p copy — a
                    // settled decision).
                    for i in 0..n_usize {
                        for j in 0..p {
                            ws.x_rowmajor[i * p + j] = ws.x_full_f64[(i, j)];
                        }
                    }
                    // Truth start under the scenario's `truth_start` assumption:
                    // seed the optimizer at the DGP-truth [β | θ] (well-behaved
                    // estimation) or start blind. NOT a speed knob — the MLE is
                    // start-sensitive, so warm vs cold can converge to different
                    // optima; that is the assumption's whole point. LMM ignores
                    // the β start (start-independent in β); it threads only θ.
                    // MIRRORS introspect::fit_provided_data's general arm — hot
                    // loop and debug path must derive the same hint; change
                    // together. (introspect fits one dataset, no grid, so
                    // `has_prev` is never set there — the mirror holds for the
                    // first-point/cold/truth start only.)
                    //
                    // Grid-sequential warm start: after the first converged grid
                    // point, override θ with the carried θ̂ (same population θ, so
                    // θ̂(N_{k-1}) is near-optimal for N_k). The fit threads the FULL
                    // θ̂ vech as its start: the diagonal Cholesky entries are clamped
                    // to THETA_TRUTH_FLOOR = 0.01 (glmm's lmm/mod.rs), the
                    // off-diagonal entries pass through verbatim, so a negative
                    // correlation start is kept (the floor is diagonal-only).
                    // β stays as this site builds it (LMM ignores it anyway).
                    let theta = if ws.has_prev {
                        ws.theta_carry.clone()
                    } else {
                        crate::mixed_workspace::truth_theta(cluster)
                    };
                    let start = (ws.has_prev || spec.scenario.truth_start)
                        .then(|| glmm::StartValues::new(spec.effect_sizes.clone(), theta));
                    // The curvature hint describes the deviance near its
                    // optimum, so only a fit that starts near it (truth or
                    // carried θ̂) reads it. From the blind start it costs a
                    // slope LMM evaluations at a single N (17 → 18–19 per
                    // fit) where a truth start saves them (10.7 → 8.4).
                    let hint = start
                        .as_ref()
                        .and_then(|_| hints.get(n_idx).and_then(Option::as_ref));
                    // `Data` only borrows the two slices (no copy); the
                    // workspace fits the rows of the ids it was built with.
                    let data = glmm::Data::new(
                        &ws.x_rowmajor[..n_usize * p],
                        &ws.y_full_f64[..n_usize],
                        n_usize,
                        p,
                    );
                    let view = glmm::loop_advanced::fit_on_hinted(
                        &mut ws.mixed[n_idx],
                        &data,
                        start.as_ref(),
                        hint,
                        &ws.mixed_opts,
                    );
                    (&spec.target_indices[..], view)
                } else {
                    // Cold path: build a one-shot reduced-spec `FitWorkspace` and
                    // `fit_on` it — a per-fit allocation, same cost profile as the
                    // retired reduced fit. The reduced design keeps every row
                    // (only columns shrink), so the RE level ids are unchanged:
                    // reuse this grid point's raw (declaration-order) ids, which
                    // `build_workspace` sizes and reorders for the reduced spec.
                    let ids = &ws.mixed_ids[n_idx];
                    // Reduced row-major design (n × p_red) — copy the kept columns.
                    let mut red_x = vec![0.0f64; n_usize * p_red];
                    for i in 0..n_usize {
                        for (rj, &cj) in excl_kept_cols.iter().enumerate() {
                            red_x[i * p_red + rj] = ws.x_full_f64[(i, cj as usize)];
                        }
                    }
                    // The full random-effect structure, each slope remapped to
                    // its position among the kept columns (the contract keeps
                    // every slope variable in the test design, and exclusion
                    // never drops a continuous column).
                    let (slopes, extra_slopes) =
                        crate::mixed_workspace::slope_cols_in(spec, &excl_kept_cols);
                    let model = crate::mixed_workspace::cluster_to_model_spec(
                        cluster,
                        glmm::Family::Gaussian,
                        &slopes,
                        &extra_slopes,
                    );
                    // Its OWN FitOptions: SEs for the reduced target set
                    // (differs from the hot workspace's frozen opts). wald_se is
                    // inert for a Gaussian LMM; mirror the batch opts anyway.
                    let opts_red = crate::mixed_workspace::fit_options(spec, excl_targets.clone());
                    // Same RE structure as the full fit, so the same θ truth
                    // start. β is ignored by the LMM arm.
                    let theta = crate::mixed_workspace::truth_theta(cluster);
                    let beta: Vec<f64> = excl_kept_cols
                        .iter()
                        .map(|&cj| spec.effect_sizes[cj as usize])
                        .collect();
                    let start = spec
                        .scenario
                        .truth_start
                        .then(|| glmm::StartValues::new(beta, theta));
                    red_ws = Some(glmm::loop_advanced::build_workspace(
                        &model, ids, n_usize, p_red, &opts_red,
                    ));
                    let data = glmm::Data::new(&red_x, &ws.y_full_f64[..n_usize], n_usize, p_red);
                    let view = glmm::loop_advanced::fit_on(
                        red_ws.as_mut().expect("just set"),
                        &data,
                        start.as_ref(),
                        &opts_red,
                    );
                    (&excl_targets[..], view)
                };
                let view = view.map_err(|e| mixed_fit_error(n_usize, e))?;
                let diag = view.diagnostics();
                if sim_id != PILOT_SIM_ID {
                    optim_diag::record_fit(view.n_eval(), diag.converged, diag.boundary_hit == 1);
                }

                let converged = diag.converged;
                let joint_t_sq = view.joint_t_sq();

                // Target t² in target-rank order, NaN when not converged or at a
                // dropped target. `view.t_sq()` is PREDICTOR-indexed
                // (module-header invariant): length p on the hot fit, p_red on the
                // reduced one, which `targets_fit` indexes.
                let n_t = spec.target_indices.len();
                let reduced_slots = needs_reduced_fit.then_some(&excl_target_slots[..]);
                if converged {
                    gather_targets(
                        view.t_sq(),
                        targets_fit,
                        reduced_slots,
                        &mut ws.compact_t_sq_scratch[..n_t],
                    );
                } else {
                    ws.compact_t_sq_scratch[..n_t].fill(f64::NAN);
                }

                // Grid-sequential warm-start update — HOT path only (the reduced/
                // exclusion cold fit has a different fixed design, so its θ̂ does
                // not seed the next point's full fit). A diverged θ̂ is noise —
                // keep the last good carry. A Sparse-routed `Prebuilt` view exposes
                // no θ̂ (`view.theta()` is `&[]`); skip so the carry keeps its last
                // good value rather than being cleared to empty.
                if !needs_reduced_fit && converged {
                    let th = view.theta();
                    if !th.is_empty() {
                        ws.theta_carry.clear();
                        ws.theta_carry.extend_from_slice(th);
                        ws.has_prev = true;
                    }
                }

                // Satterthwaite df of this draw's targets, when the run's test is
                // `MixedTest::Satterthwaite` (`critvals::mixed_test`).
                // glmm's pass needs the view dropped and leaves the kernel's factor
                // and σ̂² off θ̂, so every read off the fit happens above. A draw
                // whose pass fails, or that gets a non-finite or non-positive df on
                // a kept target (no t distribution there), keeps the asymptotic
                // table below. A df in (0, 1) is used unclamped, as lmerTest does.
                drop(view);
                let satt_ok = satterthwaite && converged && {
                    let fit_ws = match red_ws.as_mut() {
                        Some(w) => w,
                        None => &mut ws.mixed[n_idx],
                    };
                    let df = &mut ws.satt_df[..p_red];
                    glmm::loop_advanced::satterthwaite(fit_ws, df).is_ok()
                        && targets_fit.iter().all(|&c| {
                            let d = df[c as usize];
                            d.is_finite() && d > 0.0
                        })
                };
                if satt_ok {
                    gather_targets(
                        &ws.satt_df[..p_red],
                        targets_fit,
                        reduced_slots,
                        &mut ws.satt_target_df[..n_t],
                    );
                    for j in 0..n_t {
                        ws.satt_p[j] = crate::critvals::t_tail_sq(
                            ws.compact_t_sq_scratch[j],
                            ws.satt_target_df[j],
                        );
                    }
                }

                // Every df-dependent threshold for this round, from one source —
                // mirrors the OLS arm's `crit_src` split, change together. The
                // reduced round only needs its own table when a df actually backs
                // the thresholds, i.e. under the between-within reference: the
                // asymptotic mixed crit is Wald-z and df-free, so the full table is
                // exact there and stays bit-identical. Disjoint-field borrow of ws
                // (the cache vs the scratch buffers read below).
                //
                // A collapsed fit (every variance component pinned at zero) is
                // decided against the collapsed twin of whichever table applies —
                // see `fit_collapsed` / `build_crit_tables`. Mirrors the GLMM arm,
                // change together. The cold reduced fit keeps the full random-effect
                // structure, so the spec's component count is the fitted one.
                let collapsed = converged
                    && fit_collapsed(cluster.n_variance_components(), diag.pinned_components);
                let (crit_src, crit_idx): (&CritValueTable, usize) =
                    if needs_reduced_fit && crit.has_df() {
                        let e = reduced_crit_entry(
                            &mut ws.reduced_crit_cache,
                            n,
                            p_red as u32,
                            reduced_p_between(spec, &excl_kept_cols)?,
                            spec,
                        )?;
                        let t = match (&e.crit_boundary, collapsed) {
                            (Some(b), true) => b,
                            _ => &e.crit,
                        };
                        (t, 0)
                    } else {
                        let t = match (crit_boundary, collapsed) {
                            (Some(b), true) => b,
                            _ => crit,
                        };
                        (t, n_idx)
                    };

                conv[n_idx] = u8::from(converged);
                bh[n_idx] = diag.boundary_hit;
                // Per-component boundary bitmask straight off the fit (BOBYQA on
                // both the general and the former scalar-intercept path now).
                pc[n_idx] = diag.pinned_components;
                // LME overall_crit is INFINITY (hardwired — critvals.rs §Mle),
                // so overall is always 0. No df adjustment needed.
                //
                // Parked: the OLS-F / GLM-LRT "overall" omnibus is not defined
                // for a mixed-effects fit, so every host suppresses it for LME
                // (and clustered GLMM) — `report_overall` is never set, hence
                // `overall_slice` is normally `None` and this write is dead. The
                // branch stays as the wiring point for a future joint-Wald
                // omnibus: replace the ∞ crit (critvals.rs §Mle) and this `0`.
                // The asymptotic joint Wald-χ² that LME *does* compute is the
                // `joint_unc`/`joint_cor` channel just below, reached via
                // per-marginal routing — not this omnibus slot.
                if let Some(ref mut overall) = overall_slice.as_deref_mut() {
                    overall[n_idx] = 0;
                }

                // Joint Wald-χ² significance. Per-N crit value lives at
                // `crit.joint_t_crit_sq[n_idx]`. The LME joint Wald-χ² test lies
                // outside the family-wise correction set, so `joint_cor == joint_unc`
                // for LME designs. Under exclusion the joint test runs over the
                // reduced target set (excluded targets are untestable by definition).
                let k_red = targets_fit.len(); // spec.target_indices.len() hot, excl_targets.len() cold
                let alpha = spec.crit_values.alpha;
                // A `Solver::Sparse`-routed design (extra-grouping random slopes)
                // yields a `Prebuilt` FitView whose `joint_t_sq` is NaN — a
                // deliberate degradation: do NOT reconstruct the joint Wald. NaN
                // fails both comparisons below, so it falls through to a
                // non-significant joint decision.
                let joint_sig = if satt_ok {
                    // Upper F tail of joint_t²/k at (k, df_min), df_min the smallest
                    // Satterthwaite df among the kept targets (`f64::min` skips the
                    // NaN at dropped slots): a Satterthwaite F df would need glmm's
                    // `contrast_f`, which the loop tier does not expose. Mirrors the
                    // between-within joint, which takes the smallest df of the set.
                    let df_min = ws.satt_target_df[..n_t]
                        .iter()
                        .fold(f64::INFINITY, |a, &d| a.min(d));
                    k_red > 0
                        && joint_t_sq.is_finite()
                        && crate::critvals::f_tail(joint_t_sq / k_red as f64, k_red as f64, df_min)
                            <= alpha
                } else {
                    let joint_crit = if !needs_reduced_fit {
                        crit_src.joint_t_crit_sq[crit_idx]
                    } else if k_red == 0 {
                        f64::INFINITY // no testable targets ⇒ joint never significant
                    } else if crit_src.has_df() {
                        // A df on an Mle build means the between-within reference is
                        // active: the joint statistic goes against k · F(k, df_joint)
                        // with df_joint the smallest df among the targets that survived
                        // exclusion, read off the REDUCED table. Mirrors the joint arm of
                        // `CritValueTable::build_with_tukey_k` and the GLMM joint site
                        // below — change together.
                        let dfs = &crit_src.df_per_target[crit_idx];
                        let df_joint = excl_target_slots
                            .iter()
                            .map(|&s| dfs[s])
                            .fold(f64::INFINITY, f64::min);
                        k_red as f64 * crate::critvals::f_ppf(1.0 - alpha, k_red as f64, df_joint)
                    } else {
                        // Reduced target set: χ² df must match k_red. This is the one
                        // reduced-df crit NOT served by the (N, p_red) cache the OLS/GLM
                        // arms use: k_red is a TARGET count, not a column count, so the
                        // cache key cannot express it. Explicit recompute stays.
                        crate::critvals::chi2_ppf(1.0 - alpha, k_red as f64)
                    };
                    converged && joint_t_sq.is_finite() && joint_t_sq > joint_crit
                };
                joint_unc_slice[n_idx] = u8::from(joint_sig);
                joint_cor_slice[n_idx] = u8::from(joint_sig);

                let row_start = n_idx * main_row;
                let row_end = row_start + main_row;
                let unc_slice = &mut unc[row_start..row_end];
                unc_slice.fill(0);
                let all_t_sq = &ws.compact_t_sq_scratch[..n_t];
                if satt_ok {
                    for (u, &pj) in unc_slice.iter_mut().zip(&ws.satt_p[..n_t]) {
                        *u = u8::from(pj <= alpha);
                    }
                } else if converged {
                    // Per-target under the between-within denominator df; one
                    // repeated value everywhere else. Mirrors the OLS and GLMM
                    // marginal reads — change together. Dropped slots are NaN
                    // (never significant).
                    let t_crit_unc = &crit_src.t_crit_sq_uncorrected[crit_idx];
                    for (j, &tj) in all_t_sq.iter().enumerate() {
                        if !tj.is_nan() && tj > t_crit_unc[j] {
                            unc_slice[j] = 1;
                        }
                    }
                }
                // Debug stat capture (sample-size index 0 only).
                // MLE has no contrasts: the per-target row is the
                // compact t_sq marginals, NaN when not converged or excluded.
                if n_idx == 0 {
                    if let Some(row) = stat_sink.as_deref_mut() {
                        row.fill(f64::NAN);
                        row[..n_t].copy_from_slice(all_t_sq);
                    }
                }
                let cor_slice = &mut cor[row_start..row_end];
                if satt_ok {
                    // Each target at its own df: Holm and BH become R's
                    // `p.adjust` on the p-values (the between-within table instead
                    // refers every rank to the smallest df of the set); Tukey is
                    // the studentized-range test at the target's df, against the
                    // run's threshold curve so no quantile search runs per draw.
                    if spec.correction_method == CorrectionMethod::TukeyHsd {
                        cor_slice.fill(0);
                        for (j, &ti) in spec.target_indices.iter().enumerate() {
                            let k = tukey_k_for_kernel_col(
                                ti,
                                spec.n_non_factor,
                                &spec.factor_n_levels,
                            );
                            cor_slice[j] = u8::from(spec.tukey_thresholds.draw_significant(
                                alpha,
                                k,
                                all_t_sq[j],
                                ws.satt_target_df[j],
                            ));
                        }
                    } else {
                        apply_correction_p(
                            spec.correction_method,
                            &ws.satt_p[..n_t],
                            alpha,
                            cor_slice,
                        );
                    }
                } else if converged {
                    apply_correction(
                        spec.correction_method,
                        all_t_sq,
                        &crit_src.correction_t_crit_sq[crit_idx],
                        cor_slice,
                    );
                } else {
                    cor_slice.fill(0);
                }
                // Posthoc skipped — rejected at batch entry for LME.
                // Write exclusion flags after the fit (flags were set BEFORE the fit;
                // fx_row write is after so the codes captured are the final per-N codes).
                if n_factors > 0 {
                    let fx_row = &mut fx[n_idx * n_factors..(n_idx + 1) * n_factors];
                    fx_row.copy_from_slice(&ws.factor_excluded_flags);
                }
            }
        }
        EstimatorSpec::Glm => {
            // No cross-N reuse for IRLS: the working response
            // z = η + (y−p)/W changes per iteration, so each
            // (sim, N) pair is refit from the spec-derived truth start
            // β₀ = spec.effect_sizes (the DGP applies them directly to the
            // linear predictor on the logit scale).
            // No per-sim accumulator → no Logit-side reset needed.
            // Posthoc is rejected at batch entry above.
            // Grid-sequential warm-start: reset the θ̂ carry per sim (mixed GLMM
            // sub-path only; the plain-logistic path never touches it). Ascending-N
            // walk by the single owning worker keeps the carry deterministic.
            ws.has_prev = false;
            for (n_idx, &n) in sample_sizes.iter().enumerate() {
                let n_usize = n as usize;
                let x_slice = ws.x_full_f64.as_ref().subrows(0, n_usize);
                let y_slice = &ws.y_full_f64[..n_usize];

                // GLMM branch (Glm + cluster): a clustered binary design routes
                // through the Laplace GLMM kernel instead of the plain IRLS path.
                // No factor exclusion is in scope for clustered specs, so this
                // mirrors the LME *general* arm's writeback exactly (z²-vs-crit +
                // multiplicity correction + joint Wald) and `continue`s past the
                // plain-logistic attempt loop below.
                if let Some(cluster) = &spec.cluster {
                    // `test_formula` reduced fit (Phase 2): fit only the FIXED
                    // columns in `spec.fit_columns`. `ws.mixed[n_idx]` was sized to
                    // p_red in `build_mixed_workspaces` (its `p` matches the reduced
                    // fit), so the reduced X / β-start / targets below match its
                    // β-dimension. Z is rebuilt internally by `fit_on` from the ids.
                    // `fit_targets` maps full→reduced positions in `target_indices`
                    // order, so the output slots are untouched. When `test_reduces`
                    // is false the buffers are empty and the full spec slices feed
                    // the fit, byte-for-byte the prior behaviour.
                    let p_fit = if test_reduces {
                        spec.fit_columns.len()
                    } else {
                        n_predictors_total
                    };
                    let (reduced_beta, reduced_targets): (Vec<f64>, Vec<u32>) = if test_reduces {
                        let beta = spec
                            .fit_columns
                            .iter()
                            .map(|&fc| spec.effect_sizes[fc as usize])
                            .collect();
                        let targets = spec
                            .target_indices
                            .iter()
                            .map(|&t| {
                                spec.fit_columns
                                    .iter()
                                    .position(|&c| c == t)
                                    .expect("a test target is always in the test design")
                                    as u32
                            })
                            .collect();
                        (beta, targets)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let fit_targets: &[u32] = if test_reduces {
                        &reduced_targets
                    } else {
                        &spec.target_indices
                    };
                    let fit_beta: &[f64] = if test_reduces {
                        &reduced_beta
                    } else {
                        &spec.effect_sizes
                    };
                    // `fit_on` takes row-major x[i·p + j]; `x_full_f64` is
                    // column-major faer, so materialize this draw's (possibly
                    // reduced) design into a row-major buffer first. The reduced
                    // path uses a local buffer; the full path the shared scratch.
                    let reduced_x: Vec<f64>;
                    let x_fit: &[f64] = if test_reduces {
                        let mut xr = vec![0.0f64; n_usize * p_fit];
                        for i in 0..n_usize {
                            for (rc, &fc) in spec.fit_columns.iter().enumerate() {
                                xr[i * p_fit + rc] = ws.x_full_f64[(i, fc as usize)];
                            }
                        }
                        reduced_x = xr;
                        &reduced_x
                    } else {
                        for i in 0..n_usize {
                            for j in 0..p_fit {
                                ws.x_rowmajor[i * p_fit + j] = ws.x_full_f64[(i, j)];
                            }
                        }
                        &ws.x_rowmajor[..n_usize * p_fit]
                    };

                    // Truth-start under the scenario's `truth_start` assumption: seed
                    // the optimizer at the DGP-truth [β | θ] (well-behaved estimation)
                    // or start blind. The GLMM RE covariance is built from the same
                    // tau_squared/variance/corr the generator used, and GLMM families
                    // fix dispersion at 1, so `truth_theta` seeds θ the same way as the
                    // LME arms. NOT a speed knob — the MLE is start-sensitive; warm vs
                    // cold can settle in different optima. Mirrors
                    // introspect::fit_provided_data's clustered-GLMM arm — change
                    // together.
                    // β warm start is unconditional (mirrors the retired `fit_glmm`,
                    // which took β separately from the θ-only start). With
                    // `truth_start` off, θ is left empty: glmm reads an empty θ as no
                    // θ start and runs its blind path (diagonals THETA0, off-diagonals
                    // 0). An explicit all-THETA0 θ would put +0.707 correlation on
                    // every random-slope pair, never match that blind point, and pay
                    // the start guard's two extra Laplace solves.
                    // Grid-sequential warm start: after the first converged grid
                    // point of this sim, seed θ from the carried θ̂ (same population
                    // θ). Safe on both the full and test_formula-reduced GLMM fits —
                    // the reduced fit keeps every random effect (its slopes remapped
                    // to their reduced columns), so n_theta is invariant across a
                    // sim's grid, and test_reduces is spec-constant so no point
                    // mixes shapes.
                    // The fit threads the FULL θ̂ vech as its start: diagonals are
                    // clamped to THETA_TRUTH_FLOOR = 0.01 (glmm's glmm/mod.rs),
                    // off-diagonals pass through verbatim (the floor is diagonal-only).
                    let start_theta = if ws.has_prev {
                        ws.theta_carry.clone()
                    } else if spec.scenario.truth_start {
                        crate::mixed_workspace::truth_theta(cluster)
                    } else {
                        Vec::new()
                    };
                    let start = Some(glmm::StartValues::new(fit_beta.to_vec(), start_theta));

                    // Non-reduced uses the frozen batch opts (SEs for
                    // spec.target_indices); the reduced fit needs the reduced target
                    // set, so it presents its own opts. `fit_on` freezes only the
                    // NUMBER of SE columns (with nagq, the REML criterion and the
                    // parallelism setting), and the remapped set has the same length; the
                    // rest matches because both come from `fit_options(spec, ..)`.
                    let opts_red;
                    let opts_ref: &glmm::FitOptions = if test_reduces {
                        opts_red =
                            crate::mixed_workspace::fit_options(spec, reduced_targets.clone());
                        &opts_red
                    } else {
                        &ws.mixed_opts
                    };

                    // Unlike the LMM arm, every start reads the curvature hint,
                    // the blind one included: there it cuts the evaluations per
                    // fit by about a third (single N, 480 rows, 500 sims: crossed
                    // 18.8 → 11.3, nested 20.9 → 14.3, crossed + nested 25.3 →
                    // 17.6, AGQ intercept 12.3 → 7.9), with identical power and
                    // convergence.
                    // `Data` only borrows the two slices (no copy); the
                    // workspace fits the rows of the ids it was built with.
                    let data = glmm::Data::new(x_fit, y_slice, n_usize, p_fit);
                    let view = glmm::loop_advanced::fit_on_hinted(
                        &mut ws.mixed[n_idx],
                        &data,
                        start.as_ref(),
                        hints.get(n_idx).and_then(Option::as_ref),
                        opts_ref,
                    )
                    .map_err(|e| mixed_fit_error(n_usize, e))?;

                    let diag = view.diagnostics();
                    if sim_id != PILOT_SIM_ID {
                        optim_diag::record_fit(
                            view.n_eval(),
                            diag.converged,
                            diag.boundary_hit == 1,
                        );
                    }
                    // A fit whose endpoint admits no fixed-effect covariance comes
                    // back converged with `se_unavailable` and every t² NaN: no
                    // usable test, so it counts as not converged (the GLM arm's
                    // rule). This arm has no factor exclusion, so there is no
                    // fallback refit to send it to.
                    let converged = diag.converged && !diag.se_unavailable;
                    let joint_t_sq = view.joint_t_sq();
                    // Predictor-indexed, fitted width (p_red under test_formula, else
                    // full p). A `Solver::Sparse`-routed GLMM (extra-grouping random
                    // slopes) returns a `Prebuilt` FitView whose `t_sq`/`var_diag` are
                    // Wald reconstructions off β̂/se and whose `joint_t_sq` degrades to
                    // NaN — a deliberate degradation handled at the joint decision below.
                    let t_sq = view.t_sq();

                    // Grid-sequential warm-start update: keep only a converged θ̂. The
                    // Sparse `Prebuilt` route exposes no θ̂ (`view.theta()` is `&[]`) —
                    // skip so the carry keeps its last good value rather than emptying.
                    // A search that converged without SEs still carries: its θ̂ is
                    // the optimum, only the covariance read off it afterwards failed.
                    if diag.converged {
                        let th = view.theta();
                        if !th.is_empty() {
                            ws.theta_carry.clear();
                            ws.theta_carry.extend_from_slice(th);
                            ws.has_prev = true;
                        }
                    }

                    // Every df-dependent threshold for this round, from one source —
                    // mirrors the OLS and LME arms' `crit_src` split, change together.
                    // `test_formula` is the only reduction a clustered spec allows, and
                    // only the between-within reference makes the thresholds depend on
                    // the fitted column set; the asymptotic mixed crit is df-free, so
                    // the full table stays exact and bit-identical there.
                    //
                    // Collapsed fit ⇒ the collapsed twin, as in the LME arm — for a
                    // GLMM that twin is the asymptotic (Wald z) table. The reduced
                    // GLMM fit keeps every random effect (slopes remapped to their
                    // reduced columns), so the spec's component count is the fitted
                    // one.
                    let collapsed = converged
                        && fit_collapsed(cluster.n_variance_components(), diag.pinned_components);
                    let (crit_src, crit_idx): (&CritValueTable, usize) =
                        if test_reduces && crit.has_df() {
                            let e = reduced_crit_entry(
                                &mut ws.reduced_crit_cache,
                                n,
                                p_fit as u32,
                                reduced_p_between(spec, &spec.fit_columns)?,
                                spec,
                            )?;
                            let t = match (&e.crit_boundary, collapsed) {
                                (Some(b), true) => b,
                                _ => &e.crit,
                            };
                            (t, 0)
                        } else {
                            let t = match (crit_boundary, collapsed) {
                                (Some(b), true) => b,
                                _ => crit,
                            };
                            (t, n_idx)
                        };

                    conv[n_idx] = u8::from(converged);
                    bh[n_idx] = diag.boundary_hit;
                    pc[n_idx] = diag.pinned_components;
                    // Random-intercept variance D̂[0][0] (the dense GLMM read); the
                    // Sparse `Prebuilt` route reports `Fit.dispersion` here instead.
                    tau_hat[n_idx] = view.dispersion();
                    // Overall: GLMM emits 0 (mirrors the LME arm — no per-sim LRT
                    // is computed for a mixed fit).
                    if let Some(ref mut overall) = overall_slice.as_deref_mut() {
                        overall[n_idx] = 0;
                    }

                    // Joint Wald significance — identical rule to the LME arm
                    // (outside the FW-correction set, so joint_cor == joint_unc).
                    // The asymptotic χ² crit is computed here rather than read from
                    // the table, which populates joint_t_crit_sq only for Mle (NaN
                    // for Glm) — same formula the LME cold path uses, k = #targets
                    // (no exclusion). Under the between-within reference the table
                    // does carry the clustered-GLMM value, so read it instead.
                    // Mirrors the LME joint site above — change together.
                    let k = spec.target_indices.len();
                    let joint_crit = if k == 0 {
                        f64::INFINITY
                    } else if crit_src.joint_t_crit_sq[crit_idx].is_finite() {
                        crit_src.joint_t_crit_sq[crit_idx]
                    } else {
                        crate::critvals::chi2_ppf(1.0 - spec.crit_values.alpha, k as f64)
                    };
                    // A NaN `joint_t_sq` (the Sparse `Prebuilt` degradation) fails the
                    // `> joint_crit` comparison (NaN compares false), so it falls
                    // through to a non-significant joint decision — do NOT reconstruct
                    // the joint Wald.
                    let joint_sig = converged && joint_t_sq.is_finite() && joint_t_sq > joint_crit;
                    joint_unc_slice[n_idx] = u8::from(joint_sig);
                    joint_cor_slice[n_idx] = u8::from(joint_sig);

                    // Per-target uncorrected significance — PREDICTOR-indexed gather.
                    // `t_sq` has the FITTED width (p_red under test_formula, else full
                    // p); `fit_targets[j]` is target j's position in that fitted design
                    // (identity when not reducing). Output slot j stays in
                    // `spec.target_indices` order. No factor exclusion in clustered
                    // specs, so the only reduction is test_formula's.
                    let row_start = n_idx * main_row;
                    let row_end = row_start + main_row;
                    let unc_slice = &mut unc[row_start..row_end];
                    unc_slice.fill(0);
                    // Per-target under the between-within denominator df; one
                    // repeated value everywhere else. Mirrors the OLS and LME
                    // marginal reads — change together.
                    let t_crit_unc = &crit_src.t_crit_sq_uncorrected[crit_idx];
                    if converged {
                        for (j, &ti) in fit_targets.iter().enumerate() {
                            let v = t_sq[ti as usize];
                            if !v.is_nan() && v > t_crit_unc[j] {
                                unc_slice[j] = 1;
                            }
                        }
                    }
                    // Debug stat capture (sample-size index 0 only) — compact t_sq
                    // marginals, NaN when not converged (mirrors the LME arm).
                    if n_idx == 0 {
                        if let Some(row) = stat_sink.as_deref_mut() {
                            row.fill(f64::NAN);
                            if converged {
                                for (j, &ti) in fit_targets.iter().enumerate() {
                                    row[j] = t_sq[ti as usize];
                                }
                            }
                        }
                    }
                    // Corrected significance — full-width t² buffer fed to
                    // apply_correction (mirrors the LME/GLM arms' all_t_sq pattern).
                    let cor_slice = &mut cor[row_start..row_end];
                    if converged {
                        let n_t = fit_targets.len();
                        let all_t_sq = &mut ws.compact_t_sq_scratch[..n_t];
                        for (k, &ti) in fit_targets.iter().enumerate() {
                            all_t_sq[k] = t_sq[ti as usize];
                        }
                        apply_correction(
                            spec.correction_method,
                            all_t_sq,
                            &crit_src.correction_t_crit_sq[crit_idx],
                            cor_slice,
                        );
                    } else {
                        cor_slice.fill(0);
                    }
                    // Posthoc skipped — rejected at batch entry for Glm+cluster.
                    // No factor exclusion in clustered specs, so no fx write.
                    continue;
                }

                // Update exclusion flags BEFORE the fit so the attempt loop
                // sees the correct per-(sim, N) sparse-exclusion codes (0/1).
                // min_count == 0 ⇒ feature disabled — flags stay zero from the
                // per-sim reset; the separation fallback shares the same
                // min_count > 0 gate, so no stale code-2 can arise.
                if n_factors > 0 && spec.factor_min_level_count > 0 {
                    // GLM rebuilds per (sim, N); recount from 0..n_usize.
                    // update_factor_exclusions always writes 0 or 1 to every
                    // flag, clearing any code-2 left by the separation fallback
                    // at the previous n_idx.
                    ws.factor_prefix_counts.fill(0);
                    update_factor_exclusions(
                        ws.x_full.as_ref(),
                        &spec.factor_n_levels,
                        1 + spec.n_non_factor as usize,
                        0,
                        n_usize,
                        spec.factor_min_level_count,
                        &mut ws.factor_prefix_counts,
                        &mut ws.factor_excluded_flags,
                    );
                }

                // Exclusion scratch — round-scope locals (cold path, mirrors
                // the OLS arm). Zero-alloc until an excluded round actually fires.
                // The remap is recomputed per attempt; the separation fallback
                // flips a flag between attempts.
                let mut excl_kept_cols: Vec<u32> = Vec::new();
                let mut excl_col_remap: Vec<i32> = Vec::new();
                let mut excl_targets: Vec<u32> = Vec::new();
                let mut excl_target_slots: Vec<usize> = Vec::new();
                let mut excl_x = faer::Mat::<f64>::zeros(0, 0); // sized on first use (f32 data plane)
                let mut excl_beta_start: Vec<f64> = Vec::new();

                // Attempt 0: sparse-reduced (or full) model.
                // Attempt 1: separation fallback — drop the included factor with
                // the smallest min level count, refit once. Still failing →
                // non-converged as today.
                // The fallback only fires when min_count > 0 (feature enabled);
                // min_count == 0 keeps exactly today's single-attempt behaviour.
                // All three break arms must set every field below — they are coupled sites.
                let mut fit_final_converged = false;
                let mut fit_final_t_sq_buf: Vec<f64> = Vec::new(); // compact over targets_fit
                let mut fit_final_target_slots: Vec<usize> = Vec::new(); // slots back to [0..n_targets)
                let mut fit_final_deviance = f64::NAN;
                let mut fit_final_deviance_null = f64::NAN;
                let mut fit_final_p_red: usize = n_predictors_total; // reduced count for overall crit
                let mut fit_final_contrast_t_sq: Vec<f64> = Vec::new(); // in contrast_pairs order

                for attempt in 0..2u8 {
                    let any_excluded = ws.factor_excluded_flags.iter().any(|&c| c != 0);
                    let needs_reduced_fit = any_excluded || test_reduces;
                    let (p_red, targets_fit): (usize, &[u32]) = if !needs_reduced_fit {
                        excl_target_slots.clear();
                        // Full-model path: target slots are identity (slot j ↔ index j).
                        for j in 0..spec.target_indices.len() {
                            excl_target_slots.push(j);
                        }
                        (n_predictors_total, &spec.target_indices)
                    } else {
                        excl_col_remap.resize(n_predictors_total, -1);
                        let p_red = build_exclusion_remap(
                            spec,
                            &ws.factor_excluded_flags,
                            &mut excl_kept_cols,
                            &mut excl_col_remap,
                        );
                        excl_x = faer::Mat::<f64>::zeros(n_usize, p_red);
                        for (rj, &cj) in excl_kept_cols.iter().enumerate() {
                            for i in 0..n_usize {
                                excl_x[(i, rj)] = ws.x_full_f64[(i, cj as usize)];
                            }
                        }
                        // Truth start for the reduced model: gather the kept
                        // columns' true effects (mirrors the hot path's
                        // spec.effect_sizes). Recomputed per attempt, so the
                        // separation fallback gets it too.
                        excl_beta_start.clear();
                        excl_beta_start.extend(
                            excl_kept_cols
                                .iter()
                                .map(|&cj| spec.effect_sizes[cj as usize]),
                        );
                        // Remap targets; dropped targets carry NaN in the
                        // scatter-back (excl_target_slots drives the scatter).
                        excl_targets.clear();
                        excl_target_slots.clear();
                        for (slot, &ti) in spec.target_indices.iter().enumerate() {
                            let r = excl_col_remap[ti as usize];
                            if r >= 0 {
                                excl_targets.push(r as u32);
                                excl_target_slots.push(slot);
                            }
                        }
                        (p_red, &excl_targets)
                    };

                    let x_fit: faer::MatRef<f64> = if !needs_reduced_fit {
                        x_slice
                    } else {
                        excl_x.as_ref()
                    };
                    // Truth start (spec-derived; see the glm.rs module header):
                    // full model takes effect_sizes as-is, the sparse-reduced
                    // model the per-attempt gather above. The separation-
                    // fallback refit (attempt 1) stays COLD: the fallback fires
                    // precisely when the dropped effect is extreme, so the
                    // gathered start sits in a saturated region far from the
                    // reduced-model fixpoint, so the refit starts cold rather
                    // than from it.
                    let beta_start: Option<&[f64]> = if attempt > 0 {
                        None
                    } else if !needs_reduced_fit {
                        Some(&spec.effect_sizes)
                    } else {
                        Some(&excl_beta_start)
                    };
                    let t_red = targets_fit.len();

                    let scratch = glmm::loop_advanced::GlmScratch {
                        irls_eta: &mut ws.irls_eta[..n_usize],
                        irls_p: &mut ws.irls_p[..n_usize],
                        irls_w: &mut ws.irls_w[..n_usize],
                        irls_z: &mut ws.irls_z[..n_usize],
                        irls_betas: &mut ws.irls_betas[..p_red],
                        irls_betas_new: &mut ws.irls_betas_new[..p_red],
                        irls_var_diag: &mut ws.irls_var_diag[..t_red],
                        irls_t_sq: &mut ws.irls_t_sq[..t_red],
                        irls_u_scratch: &mut ws.irls_u_scratch[..p_red],
                        irls_broken: &mut ws.irls_broken[..p_red],
                        irls_xtwx: ws.irls_xtwx.as_mut().submatrix_mut(0, 0, p_red, p_red),
                        irls_xtwz: &mut ws.irls_xtwz[..p_red],
                        irls_l: ws.irls_l.as_mut().submatrix_mut(0, 0, p_red, p_red),
                        irls_wx: &mut ws.irls_wx[..n_usize * p_red],
                    };
                    let fit = glmm::loop_advanced::glm_irls_fit(
                        // Unclustered GLM family: Binary→logit/probit, Count→Poisson
                        // log (mirrors the GLMM site — see mixed_workspace::glmm_family).
                        crate::mixed_workspace::glmm_family(spec.outcome_kind, spec.link),
                        f64::NAN, // nb_theta: ignored outside NB family (glm.rs doc comment)
                        x_fit,
                        y_slice,
                        targets_fit,
                        beta_start,
                        None, // prior_w: MCPower has no prior-observation-weights feature
                        None, // offset: no offset feature — byte-identical to the offset-free fit
                        scratch,
                    );
                    // A fit whose last solve could not separate a column comes
                    // back converged with `se_unavailable` and every t² NaN: no
                    // usable test, so it counts as not converged, which also
                    // sends it to the separation fallback below.
                    let fit_converged = fit.converged && !fit.se_unavailable;

                    if fit_converged || attempt == 1 {
                        // Final attempt: record results and break.
                        fit_final_converged = fit_converged;
                        fit_final_t_sq_buf = fit.t_sq.to_vec();
                        fit_final_target_slots = excl_target_slots.clone();
                        fit_final_deviance = fit.deviance;
                        fit_final_deviance_null = fit.deviance_null;
                        fit_final_p_red = p_red;
                        fit_final_contrast_t_sq = glm_contrasts_t_sq(
                            &fit,
                            &spec.contrast_pairs,
                            needs_reduced_fit.then_some(&excl_col_remap[..]),
                            &mut ws.lme_u_scratch,
                        );
                        break;
                    }

                    // Separation fallback (attempt 0 non-converged, min_count > 0):
                    // drop the included factor with the smallest min level count, refit once.
                    // If min_count == 0 the loop runs only attempt 0 (we break above when
                    // attempt == 1 is the second go); but the fallback gate below also
                    // ensures we only enter the separation path when the feature is enabled.
                    if spec.factor_min_level_count == 0 {
                        // Feature disabled — treat as final (non-converged).
                        fit_final_converged = fit_converged;
                        fit_final_t_sq_buf = fit.t_sq.to_vec();
                        fit_final_target_slots = excl_target_slots.clone();
                        fit_final_deviance = fit.deviance;
                        fit_final_deviance_null = fit.deviance_null;
                        fit_final_p_red = p_red;
                        fit_final_contrast_t_sq = glm_contrasts_t_sq(
                            &fit,
                            &spec.contrast_pairs,
                            needs_reduced_fit.then_some(&excl_col_remap[..]),
                            &mut ws.lme_u_scratch,
                        );
                        break;
                    }
                    match included_factor_with_smallest_min_count(
                        &ws.factor_prefix_counts,
                        &spec.factor_n_levels,
                        &ws.factor_excluded_flags,
                    ) {
                        Some(f) => {
                            ws.factor_excluded_flags[f] = 2;
                            // loop continues to attempt 1
                        }
                        None => {
                            // No factor to drop — record non-converged, done.
                            fit_final_converged = fit_converged;
                            fit_final_t_sq_buf = fit.t_sq.to_vec();
                            fit_final_target_slots = excl_target_slots.clone();
                            fit_final_deviance = fit.deviance;
                            fit_final_deviance_null = fit.deviance_null;
                            fit_final_p_red = p_red;
                            fit_final_contrast_t_sq = glm_contrasts_t_sq(
                                &fit,
                                &spec.contrast_pairs,
                                needs_reduced_fit.then_some(&excl_col_remap[..]),
                                &mut ws.lme_u_scratch,
                            );
                            break;
                        }
                    }
                }

                // Post-fit writes — happen exactly once, using fit_final_*.
                // flags now carry post-fallback codes (0/1 = sparse, 2 = separation).
                conv[n_idx] = u8::from(fit_final_converged);
                bh[n_idx] = 0; // Logit: never a boundary condition

                let row_start = n_idx * main_row;
                let row_end = row_start + main_row;
                let unc_slice = &mut unc[row_start..row_end];
                unc_slice.fill(0);
                let t_crit_unc = &crit.t_crit_sq_uncorrected[n_idx];
                let n_marginals = spec.target_indices.len();
                let n_targets = n_marginals + spec.contrast_pairs.len();

                // Build full-width t² buffer (marginals then contrasts) with NaN at
                // dropped target slots, for both unc significance and
                // apply_correction. compact_t_sq_scratch (sized to n_targets in
                // `new_sim_workspace`) is the designated scratch for this pattern
                // (mirrors the MLE gather path).
                let all_t_sq = &mut ws.compact_t_sq_scratch[..n_targets];
                all_t_sq.fill(f64::NAN);
                if fit_final_converged {
                    let any_excluded = ws.factor_excluded_flags.iter().any(|&c| c != 0);
                    let needs_reduced_fit = any_excluded || test_reduces;
                    all_t_sq[n_marginals..].copy_from_slice(&fit_final_contrast_t_sq);
                    if !needs_reduced_fit {
                        // Hot path: copy marginal t² values directly.
                        all_t_sq[..n_marginals].copy_from_slice(&fit_final_t_sq_buf);
                    } else {
                        // fit_final_t_sq_buf is compact over kept targets;
                        // scatter back through excl_target_slots.
                        for (k, &slot) in fit_final_target_slots.iter().enumerate() {
                            all_t_sq[slot] = fit_final_t_sq_buf[k];
                        }
                    }
                    for (j, &t_sq) in all_t_sq.iter().enumerate() {
                        if !t_sq.is_nan() && t_sq > t_crit_unc[j] {
                            unc_slice[j] = 1;
                        }
                    }
                }
                // Debug stat capture (sample-size index 0 only). `all_t_sq` is the
                // per-target row (marginals then contrasts), NaN where not
                // converged or where a target's factor was excluded.
                if n_idx == 0 {
                    if let Some(row) = stat_sink.as_deref_mut() {
                        row.copy_from_slice(all_t_sq);
                    }
                }
                let cor_slice = &mut cor[row_start..row_end];
                if fit_final_converged {
                    apply_correction(
                        spec.correction_method,
                        all_t_sq,
                        &crit.correction_t_crit_sq[n_idx],
                        cor_slice,
                    );
                } else {
                    cor_slice.fill(0);
                }
                // This deviance LRT is the legitimate omnibus for an *unclustered*
                // GLM. A clustered logistic (GLMM) reaches this same code path
                // (estimator == Glm + cluster), but its deviance is cluster-naive,
                // so the LRT would be anti-conservative — hosts suppress
                // `report_overall` for clustered fits, leaving `overall_slice`
                // `None` here. Parked for a future cluster-aware joint Wald.
                if let Some(ref mut overall) = overall_slice.as_deref_mut() {
                    let any_excluded = ws.factor_excluded_flags.iter().any(|&c| c != 0);
                    let needs_reduced_fit = any_excluded || test_reduces;
                    // Under exclusion the LRT has fit_final_p_red−1 df, not the
                    // full-P precomputed df — read the reduced-model crit from
                    // the shared (N, p_red) cache (same build_crit_tables path
                    // as the full table; intercept-only maps to INFINITY there).
                    // GLM marginal/correction crits stay on the full table:
                    // Wald-z is df-free, so they are exact under exclusion.
                    let crit_overall = if !needs_reduced_fit {
                        crit.overall_crit[n_idx]
                    } else {
                        reduced_crit_entry(
                            &mut ws.reduced_crit_cache,
                            n,
                            fit_final_p_red as u32,
                            reduced_p_between(spec, &excl_kept_cols)?,
                            spec,
                        )?
                        .crit
                        .overall_crit[0]
                    };
                    let mut sig: u8 = 0;
                    if fit_final_converged
                        && fit_final_deviance.is_finite()
                        && fit_final_deviance_null.is_finite()
                    {
                        let lrt = fit_final_deviance_null - fit_final_deviance;
                        if lrt.is_finite() && lrt > crit_overall {
                            sig = 1;
                        }
                    }
                    overall[n_idx] = sig;
                }
                // Posthoc skipped — rejected at batch entry for Logit.
                // Write exclusion flags after the fit loop, capturing
                // post-fallback codes (code 2 from separation set above).
                if n_factors > 0 {
                    let fx_row = &mut fx[n_idx * n_factors..(n_idx + 1) * n_factors];
                    fx_row.copy_from_slice(&ws.factor_excluded_flags);
                }
            }
        }
    }

    // Silence unused-variable lints for the two `Option<&mut [u8]>` params
    // that only the OLS family branch reads via `as_deref_mut()`. The Logit
    // and LME branches deliberately ignore them.
    let _ = post_unc_slice;
    let _ = post_cor_slice;
    Ok(())
}

/// Progress + cancellation reporter shared by the rayon and sequential
/// dispatch paths. Returns `Err(EngineError::Cancelled)` when the sink
/// returns `false` so the caller can stop iterating.
fn report_progress(
    counter_ref: &AtomicU64,
    cancelled_ref: &std::sync::atomic::AtomicBool,
    progress_step: u64,
    n_sims: u64,
    sink: Option<&dyn ProgressSink>,
) -> Result<(), EngineError> {
    // Per-sim cancellation poll (cheap atomic load). Separate from the ~50×/run
    // `report` checkpoint below so cancel latency is bounded to ~one sim even
    // when checkpoints are many slow fits apart — see `ProgressSink::is_cancelled`.
    if let Some(s) = sink {
        if s.is_cancelled() {
            cancelled_ref.store(true, Ordering::Relaxed);
            return Err(EngineError::Cancelled);
        }
    }
    let prev = counter_ref.fetch_add(1, Ordering::Relaxed);
    let now = prev + 1;
    let should_report = now % progress_step == 0 || now == n_sims;
    if should_report {
        if let Some(s) = sink {
            if !s.report(now, n_sims) {
                cancelled_ref.store(true, Ordering::Relaxed);
                return Err(EngineError::Cancelled);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build all C(k,2) pairwise contrasts for each posthoc block in `spec.posthoc`,
/// concatenating block results in block order. Returns empty Vec when `spec.posthoc`
/// is empty.
///
/// Canonical contrast order per block: `for a in 0..k { for b in (a+1)..k { L[b] − L[a] } }`,
/// where L[0] = zero vector (reference), L[i>0] = unit vector at `target_indices[i-1]`.
fn build_posthoc_contrasts(spec: &SimulationSpec) -> Result<Vec<Vec<f64>>, EngineError> {
    if spec.posthoc.is_empty() {
        return Ok(Vec::new());
    }
    let p =
        1 + spec.n_non_factor as usize + spec.n_factor_dummies as usize + spec.interactions.len();
    let mut out = Vec::new();
    for block in &spec.posthoc {
        let dummies = &block.target_indices;
        let k = dummies.len() + 1; // number of levels (1 reference + dummies)
        // Range-check all dummy indices.
        for &ti in dummies {
            if (ti as usize) >= p {
                return Err(EngineError::InvalidSpec(format!(
                    "posthoc target index {ti} out of range (n_predictors = {p})"
                )));
            }
        }
        // Emit C(k,2) contrasts in canonical order.
        for a in 0..k {
            for b in (a + 1)..k {
                // vec(L[b]) − vec(L[a]), where L[0]=zero, L[i>0]=unit at dummies[i-1].
                let mut c = vec![0.0_f64; p];
                if b > 0 {
                    c[dummies[b - 1] as usize] = 1.0;
                }
                if a > 0 {
                    c[dummies[a - 1] as usize] -= 1.0;
                }
                out.push(c);
            }
        }
    }
    Ok(out)
}

/// Studentized-range `k` for a Tukey-HSD target sitting at kernel column `col`.
///
/// Kernel column layout is `[intercept=0, continuous=1..=n_non_factor, factor
/// dummies…]`. Factor `f` (with `L_f` levels) owns `L_f − 1` consecutive dummy
/// columns; `factor_n_levels` lists `L_f` in that same layout order. Returns the
/// owning factor's `L` as `f64` when `col` lands in a factor's dummy block, else
/// `f64::NAN` (intercept or continuous predictor — not a Tukey-eligible target).
/// `TukeyThresholds` maps `k < 2` / NaN to NaN, so a misdirected target fails.
fn tukey_k_for_kernel_col(col: u32, n_non_factor: u32, factor_n_levels: &[i32]) -> f64 {
    let dummy_base = 1 + n_non_factor;
    if col < dummy_base {
        // intercept or a continuous predictor — no factor.
        return f64::NAN;
    }
    let mut cursor = dummy_base;
    for &nl in factor_n_levels {
        let l = nl.max(0) as u32;
        let width = l.saturating_sub(1); // dummy columns for this factor
        if col < cursor + width {
            return l as f64;
        }
        cursor += width;
    }
    // Past the last factor's dummies — shouldn't happen for a validated spec.
    f64::NAN
}

/// Per-target Tukey `k` (the level count `L` of the factor each target belongs
/// to) for `CritValueTable::build_with_tukey_k`; empty unless the spec uses
/// `TukeyHsd`. Target order matches the per-N correction row: marginals first
/// (in `target_indices` order), then contrasts (in `contrast_pairs` order).
/// Shared by the hot-path tables, the debug-mode tables in introspect.rs, and
/// the orchestrator's aggregation, which flags a NaN `k` (a target outside
/// every factor) as having no Tukey-corrected power.
pub fn tukey_k_per_target(spec: &SimulationSpec) -> Vec<f64> {
    if spec.correction_method != CorrectionMethod::TukeyHsd {
        return Vec::new();
    }
    let mut k = Vec::with_capacity(spec.target_indices.len() + spec.contrast_pairs.len());
    for &col in &spec.target_indices {
        k.push(tukey_k_for_kernel_col(
            col,
            spec.n_non_factor,
            &spec.factor_n_levels,
        ));
    }
    for &(pos, _neg) in &spec.contrast_pairs {
        // A contrast tests β_pos − β_neg. Tukey HSD compares means within a
        // single factor; the positive side identifies that factor. If pos
        // and neg live in different factors (or one is non-factor), `k` is
        // taken from pos's factor — a same-factor pairwise contrast (the only
        // sensible Tukey target) has both sides in the same block, so `k` is
        // that factor's `L` either way.
        k.push(tukey_k_for_kernel_col(
            pos,
            spec.n_non_factor,
            &spec.factor_n_levels,
        ));
    }
    k
}

/// Build per-sample-size correction thresholds for one posthoc block.
///
/// `factor_n_levels_for_posthoc`: one entry = this block's k (the factor's level
/// count). Under `TukeyHsd`, each contrast in the block gets `tukey_k = k`; for
/// all other correction methods the `factor_n_levels_for_posthoc` slice is unused
/// (the regular `CritValueTable::build` path handles it).
///
/// `estimator` is plumbed through for consistency — posthoc is only supported
/// for Ols, so the Glm/Mle arms are effectively dead, but the symmetric signature
/// preserves layout uniformity.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one independent table input"
)]
fn build_posthoc_correction_crit_with_levels(
    crit: &crate::spec::CritValues,
    sample_sizes: &[u32],
    n_predictors: u32,
    n_contrasts: u32,
    correction_method: CorrectionMethod,
    estimator: EstimatorSpec,
    factor_n_levels_for_posthoc: &[i32],
    tukey_thresholds: &TukeyThresholds,
) -> Result<Vec<Vec<f64>>, EngineError> {
    if n_contrasts == 0 {
        return Ok(sample_sizes.iter().map(|_| Vec::new()).collect());
    }
    let post_alpha = crit.posthoc_alpha.unwrap_or(crit.alpha);
    let post_crit = crate::spec::CritValues {
        alpha: post_alpha,
        posthoc_alpha: Some(post_alpha),
    };
    let table = if correction_method == CorrectionMethod::TukeyHsd {
        // Build one Tukey-k entry per contrast: all contrasts in this block
        // belong to the same factor with k = factor_n_levels_for_posthoc[0].
        let k = factor_n_levels_for_posthoc.first().copied().unwrap_or(0) as f64;
        let tukey_k_per_contrast: Vec<f64> = vec![k; n_contrasts as usize];
        CritValueTable::build_with_tukey_k(
            &post_crit,
            sample_sizes,
            n_predictors,
            n_contrasts,
            correction_method,
            estimator,
            Some(TukeyTargets {
                k_per_target: &tukey_k_per_contrast,
                thresholds: tukey_thresholds,
            }),
            // Post-hoc contrasts are OLS-only, so no between-within split here.
            None,
        )?
    } else {
        CritValueTable::build(
            &post_crit,
            sample_sizes,
            n_predictors,
            n_contrasts,
            correction_method,
            estimator,
        )?
    };
    Ok(table.correction_t_crit_sq)
}

/// Posthoc block shapes — one entry per `spec.posthoc` block, in request order.
/// kᵢ = the block's level count (dummies + 1); contrasts = C(kᵢ, 2).
fn posthoc_block_shapes(spec: &SimulationSpec) -> Vec<PosthocBlockShape> {
    spec.posthoc
        .iter()
        .map(|p| {
            let k = (p.target_indices.len() + 1) as u32;
            PosthocBlockShape {
                n_levels: k,
                n_contrasts: k * (k - 1) / 2,
            }
        })
        .collect()
}

/// Plan the run's Tukey HSD thresholds ([`TukeyThresholds::plan`]) from its
/// own inputs: one family per target at the main α (every df its row takes in
/// the live table and the collapsed twin, across the grid) and one per post-hoc
/// block at the post-hoc α (residual df `N − P`). The plan reads nothing else,
/// so results never depend on earlier runs. Default (exact everywhere) unless
/// the spec uses `TukeyHsd`.
fn plan_tukey_thresholds(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    n_predictors: u32,
    p_between: u32,
) -> Result<TukeyThresholds, EngineError> {
    if spec.correction_method != CorrectionMethod::TukeyHsd {
        return Ok(TukeyThresholds::default());
    }
    let ks = tukey_k_per_target(spec);
    let bw = BetweenWithinDf::resolve(spec, sample_sizes, p_between)?;
    let mut rows =
        crate::critvals::target_df_rows(sample_sizes, n_predictors, ks.len(), bw.as_ref())?;
    if let Some(b) = &bw {
        rows.extend(crate::critvals::target_df_rows(
            sample_sizes,
            n_predictors,
            ks.len(),
            b.collapsed(spec.estimator).as_ref(),
        )?);
    }
    let alpha = spec.crit_values.alpha;
    let mut families: Vec<TukeyFamily> = ks
        .iter()
        .enumerate()
        .map(|(i, &k)| TukeyFamily {
            alpha,
            k,
            dfs: rows.iter().map(|r| r[i]).collect(),
        })
        .collect();
    let residual_dfs = crate::critvals::target_df_rows(sample_sizes, n_predictors, 1, None)?;
    for block in posthoc_block_shapes(spec) {
        families.push(TukeyFamily {
            alpha: spec.crit_values.posthoc_alpha.unwrap_or(alpha),
            k: block.n_levels as f64,
            dfs: residual_dfs.iter().map(|r| r[0]).collect(),
        });
    }
    let n_max = sample_sizes.iter().copied().max().unwrap_or(0);
    Ok(TukeyThresholds::plan(
        &families,
        n_max as f64 - 1.0,
        crate::critvals::mixed_test(spec)? == Some(MixedTest::Satterthwaite),
    ))
}

/// Build every df-dependent critical-value table for a model with
/// `n_predictors` fitted columns: the main `CritValueTable` plus the per-N
/// post-hoc correction rows (flat across post-hoc blocks; empty inner vecs
/// when the spec has no post-hoc).
///
/// Single authority for the df rules. Called once per batch with the full
/// predictor count (the hot-path tables) and per sparse-exclusion round with
/// the reduced count `p_red` via `reduced_crit_entry` — both paths share this
/// code, so reduced-model thresholds cannot drift from full-model ones.
/// `n_targets` is always the planned target count (marginals + contrasts):
/// the correction-rank alphas follow the *planned* family size even when some
/// targets are untestable in a given round; only the df transform follows
/// `n_predictors`.
///
/// `p_between` is how many of those `n_predictors` columns are constant within
/// cluster — the second df input of the between-within denominator degrees of
/// freedom, and the reason a reduced rebuild needs more than a column count:
/// dropping a cluster-level dummy and dropping a within-cluster one move
/// different halves of the split.
#[allow(clippy::type_complexity)]
fn build_crit_tables(
    spec: &SimulationSpec,
    sample_sizes: &[u32],
    n_predictors: u32,
    p_between: u32,
) -> Result<(CritValueTable, Option<CritValueTable>, Vec<Vec<f64>>), EngineError> {
    let n_targets = spec.target_indices.len() + spec.contrast_pairs.len();
    let tukey_k_per_target = tukey_k_per_target(spec);
    let tukey = Some(TukeyTargets {
        k_per_target: &tukey_k_per_target,
        thresholds: &spec.tukey_thresholds,
    });
    let bw = BetweenWithinDf::resolve(spec, sample_sizes, p_between)?;
    let crit = CritValueTable::build_with_tukey_k(
        &spec.crit_values,
        sample_sizes,
        n_predictors,
        n_targets as u32,
        spec.correction_method,
        spec.estimator,
        tukey,
        bw.as_ref(),
    )?;
    // The collapsed-fit twin: same inputs, but the reference a fit whose
    // variance components all pinned at zero is decided against (see
    // `BetweenWithinDf::collapsed`). Built only under the between-within
    // reference; the asymptotic table is df-free, so nothing to swap there.
    let crit_boundary = match bw.as_ref() {
        None => None,
        Some(b) => Some(CritValueTable::build_with_tukey_k(
            &spec.crit_values,
            sample_sizes,
            n_predictors,
            n_targets as u32,
            spec.correction_method,
            spec.estimator,
            tukey,
            b.collapsed(spec.estimator).as_ref(),
        )?),
    };

    // Build correction crit per block, concatenating into one flat-per-n_idx Vec.
    let posthoc_blocks = posthoc_block_shapes(spec);
    let posthoc_n_contrasts: usize = posthoc_blocks.iter().map(|b| b.n_contrasts as usize).sum();
    let posthoc_correction_crit_sq: Vec<Vec<f64>> = {
        if posthoc_n_contrasts == 0 {
            sample_sizes.iter().map(|_| Vec::new()).collect()
        } else {
            // Start with empty vecs per sample-size slot.
            let mut result: Vec<Vec<f64>> = (0..sample_sizes.len()).map(|_| Vec::new()).collect();
            for block in &posthoc_blocks {
                let block_crit = build_posthoc_correction_crit_with_levels(
                    &spec.crit_values,
                    sample_sizes,
                    n_predictors,
                    block.n_contrasts,
                    spec.correction_method,
                    spec.estimator,
                    &[block.n_levels as i32],
                    &spec.tukey_thresholds,
                )?;
                for (n_idx, slot) in result.iter_mut().enumerate() {
                    slot.extend_from_slice(&block_crit[n_idx]);
                }
            }
            result
        }
    };
    Ok((crit, crit_boundary, posthoc_correction_crit_sq))
}

/// Gather a mixed fit's PREDICTOR-indexed per-coefficient values (`t²`, df)
/// into target-rank order: `targets_fit[k]` is target `k`'s fitted column, and
/// `reduced_slots[k]` its slot when a reduced fit dropped some targets (`None`
/// on the hot fit, where slot = `k`). Dropped slots are NaN.
fn gather_targets(
    src: &[f64],
    targets_fit: &[u32],
    reduced_slots: Option<&[usize]>,
    dst: &mut [f64],
) {
    dst.fill(f64::NAN);
    for (k, &col) in targets_fit.iter().enumerate() {
        let slot = reduced_slots.map_or(k, |s| s[k]);
        dst[slot] = src[col as usize];
    }
}

/// Whether a mixed fit collapsed to its single-level model: every diagonal
/// variance component pinned at zero (`pinned` is the fit's bitmask, bit `k`
/// = diagonal variance component `k`, order `[intercept, slope_0, …, extra_1, …]`). Such a fit is
/// decided against the collapsed crit table (`build_crit_tables`). False for
/// a partial pin (an intercept variance alive with a slope variance at zero
/// is still a mixed model). `n_components` counts the diagonal components of
/// the model that was FITTED (`ClusterSpec::n_variance_components()`; reduced
/// fits keep the full random-effect structure).
pub(crate) fn fit_collapsed(n_components: usize, pinned: u64) -> bool {
    let k = n_components;
    if k == 0 || k >= 64 {
        return false;
    }
    let all = (1u64 << k) - 1;
    pinned & all == all
}

// ---------------------------------------------------------------------------
// Exclusion helpers
// ---------------------------------------------------------------------------

/// `p_between` for a reduced round's kept columns, or `0` when the run's test
/// is not between-within: the table then depends on `p_red` alone, so the
/// cache key needs no scan and the reduced rounds of any other test pay
/// nothing.
fn reduced_p_between(spec: &SimulationSpec, kept: &[u32]) -> Result<u32, EngineError> {
    Ok(
        if crate::critvals::mixed_test(spec)? == Some(MixedTest::BetweenWithin) {
            crate::critvals::between_column_count(spec, Some(kept))
        } else {
            0
        },
    )
}

/// Look up (or build and memoize) the reduced-model crit entry for a
/// sparse-exclusion round. Key is `(n, p_red, p_between_red)`: a threshold
/// depends on the kept column count and, once the between-within denominator df
/// is in play, on how many of those kept columns are cluster-level — never on
/// which particular factors were dropped (see `SimWorkspace::reduced_crit_cache`).
/// Built by `build_crit_tables` — the same constructor as the hot-path tables.
fn reduced_crit_entry<'a>(
    cache: &'a mut Vec<ReducedCritEntry>,
    n: u32,
    p_red: u32,
    p_between_red: u32,
    spec: &SimulationSpec,
) -> Result<&'a ReducedCritEntry, EngineError> {
    if let Some(i) = cache
        .iter()
        .position(|e| e.n == n && e.p_red == p_red && e.p_between_red == p_between_red)
    {
        return Ok(&cache[i]);
    }
    let (crit, crit_boundary, mut posthoc_corr) =
        build_crit_tables(spec, &[n], p_red, p_between_red)?;
    // Single-N build → exactly one per-N row (empty when no posthoc blocks).
    let posthoc_corr_row = posthoc_corr.pop().unwrap_or_default();
    cache.push(ReducedCritEntry {
        n,
        p_red,
        p_between_red,
        crit,
        crit_boundary,
        posthoc_corr_row,
    });
    Ok(cache.last().expect("entry just pushed"))
}

/// Grow the per-level prefix counts with rows [from..to), reading each
/// factor's level back from its dummy block in `x` (every generation arm
/// writes dummies as exact 0.0/1.0 and transforms touch only continuous
/// columns, so `== 1.0` recovery is exact). Then write sparse-exclusion
/// codes: flags[f] = 1 where any level of factor f sits below min_count.
/// Code 2 (separation) is assigned later by the GLM fallback; this function
/// only writes 0/1.
///
/// Calling convention: OLS passes `from = previous prefix end` (incremental,
/// cumulative counts); GLM/MLE reset `prefix_counts` to zero and call with
/// `from = 0` each grid point because they rebuild their fits from scratch per N.
#[allow(clippy::too_many_arguments)]
fn update_factor_exclusions(
    x: faer::MatRef<f32>,
    factor_n_levels: &[i32],
    dummy_base: usize, // first dummy column: 1 + n_non_factor
    from: usize,
    to: usize,
    min_count: u32,
    prefix_counts: &mut [u32],
    flags: &mut [u8],
) {
    let n_factors = factor_n_levels.len();
    // 1. Count the new rows: level = 1 + position of the 1.0 in the factor's
    //    dummy block, or 0 (reference) when the block is all zeros.
    let mut prop_off = 0usize;
    let mut col = dummy_base;
    #[allow(clippy::needless_range_loop)]
    for f in 0..n_factors {
        let l = factor_n_levels[f].max(0) as usize;
        let width = l.saturating_sub(1);
        for i in from..to {
            let mut lvl = 0usize;
            for d in 0..width {
                // Dummies are written exact 0.0f32/1.0f32 in data_gen — exact in f32.
                if x[(i, col + d)] == 1.0f32 {
                    lvl = d + 1;
                    break;
                }
            }
            prefix_counts[prop_off + lvl] += 1;
        }
        prop_off += l;
        col += width;
    }
    // 2. Refresh flags (reset; min_count == 0 disables the feature).
    let mut prop_off = 0usize;
    for f in 0..n_factors {
        let l = factor_n_levels[f].max(0) as usize;
        let min_c = prefix_counts[prop_off..prop_off + l]
            .iter()
            .copied()
            .min()
            .unwrap_or(0);
        flags[f] = u8::from(min_count > 0 && min_c < min_count);
        prop_off += l;
    }
}

/// Build kept-column list + full→reduced remap from the exclusion flags.
/// Kernel layout: [0=intercept | 1..=n_nf continuous | dummies | interactions].
/// An interaction column is dropped iff any of its component columns is a
/// dropped dummy. Returns p_red (number of kept columns).
pub(crate) fn build_exclusion_remap(
    spec: &SimulationSpec,
    flags: &[u8],
    kept_cols: &mut Vec<u32>,
    col_remap: &mut [i32],
) -> usize {
    let n_nf = spec.n_non_factor as usize;
    let dummy_base = 1 + n_nf;
    let n_fd = spec.n_factor_dummies as usize;
    col_remap.fill(-1);
    kept_cols.clear();
    // Per-dummy-column keep mask, derived from the owning factor's flag.
    let mut col = dummy_base;
    let mut keep_dummy = vec![true; n_fd]; // cold path; allocation acceptable
    for (f, &nl) in spec.factor_n_levels.iter().enumerate() {
        let width = (nl.max(0) as usize).saturating_sub(1);
        if flags[f] != 0 {
            for d in 0..width {
                keep_dummy[col + d - dummy_base] = false;
            }
        }
        col += width;
    }
    // Test-design (`test_formula`) keep-set: a column survives only if the
    // fitted design retains it. Empty `fit_columns` ⇒ no reduction (every
    // column passes), so the function is byte-identical to its factor-only
    // self. Composes with factor exclusion by intersection:
    // keep(col) = in_test_design(col) ∧ not_factor_excluded(col).
    let in_test =
        |col: usize| spec.fit_columns.is_empty() || spec.fit_columns.contains(&(col as u32));
    // Intercept + continuous: kept unless the test design drops them.
    #[allow(clippy::needless_range_loop)]
    for c in 0..dummy_base {
        if in_test(c) {
            col_remap[c] = kept_cols.len() as i32;
            kept_cols.push(c as u32);
        }
    }
    #[allow(clippy::needless_range_loop)]
    for d in 0..n_fd {
        let col = dummy_base + d;
        if keep_dummy[d] && in_test(col) {
            col_remap[col] = kept_cols.len() as i32;
            kept_cols.push(col as u32);
        }
    }
    // Interactions: appended after the dummies, one column per inner vec.
    let inter_base = dummy_base + n_fd;
    for (j, comp) in spec.interactions.iter().enumerate() {
        let col = inter_base + j;
        let dropped = comp.iter().any(|&c| {
            let cu = c as usize;
            cu >= dummy_base && cu < inter_base && !keep_dummy[cu - dummy_base]
        });
        if !dropped && in_test(col) {
            col_remap[col] = kept_cols.len() as i32;
            kept_cols.push(col as u32);
        }
    }
    kept_cols.len()
}

/// Pick the included factor (flag == 0) whose minimum per-level count is
/// smallest, as the candidate to drop when GLM IRLS fails to converge (the
/// separation fallback). Returns `Some(factor_index)` or `None` when every
/// factor is already flagged (no candidate available) or there are no factors.
///
/// `prefix_counts` is in `factor_proportions` layout (Σ `factor_n_levels[f]`
/// entries per factor, packed contiguously), matching the layout written by
/// `update_factor_exclusions`. `flags` is one entry per factor.
fn included_factor_with_smallest_min_count(
    prefix_counts: &[u32],
    factor_n_levels: &[i32],
    flags: &[u8],
) -> Option<usize> {
    let mut best: Option<(usize, u32)> = None; // (factor_index, min_count)
    let mut prop_off = 0usize;
    for (f, &nl) in factor_n_levels.iter().enumerate() {
        let l = nl.max(0) as usize;
        if flags[f] == 0 {
            // Factor is currently included — find its minimum per-level count.
            let min_c = prefix_counts[prop_off..prop_off + l]
                .iter()
                .copied()
                .min()
                .unwrap_or(0);
            match best {
                None => best = Some((f, min_c)),
                Some((_, prev_min)) if min_c < prev_min => best = Some((f, min_c)),
                _ => {}
            }
        }
        prop_off += l;
    }
    best.map(|(f, _)| f)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{
        CorrectionMethod, CritValues, DfMethod, Distribution, EstimatorSpec, OutcomeKind,
        ResidualDist, ScenarioPerturbations, SimulationSpec,
    };

    fn minimal_spec() -> SimulationSpec {
        // 1 intercept + 1 continuous predictor; 1 target.
        crate::test_support::base_spec()
    }

    /// EP-1 invariant: the uncorrected/corrected significance buffers are sized
    /// `n_sims × n_sample_sizes × (target_indices.len() + contrast_pairs.len())`,
    /// NOT by `target_indices.len()` alone. Consumers that assume the shorter size
    /// have caused a hot-loop panic, a plot OOB, and a silent WASM merge drop.
    /// This test is the first in the suite to exercise a run with BOTH non-empty
    /// `target_indices` (len 2) AND non-empty `contrast_pairs` (len 1), so that
    /// any regression to the wrong stride fires immediately.
    #[test]
    fn run_batch_buffer_sized_by_marginals_plus_contrasts() {
        // two_factor_spec: n_non_factor=1, n_factor_dummies=3 (factor0 → col 2;
        // factor1 → cols 3 & 4), one interaction at col 5.
        // target_indices=[1, 2]: 2 marginal targets (x1 and factor0 dummy).
        // contrast_pairs=[(3, 4)]: pairwise contrast between the two factor1
        // dummies — distinct from both marginals, so n_targets = 2 + 1 = 3.
        let mut spec = two_factor_spec();
        spec.contrast_pairs = vec![(3, 4)];

        let n_sims: u32 = 50;
        let sample_sizes = [100u32, 200];
        let n_sample_sizes = sample_sizes.len(); // 2

        let n_marginals = spec.target_indices.len(); // 2
        let n_contrasts = spec.contrast_pairs.len(); // 1
        let expected = n_sims as usize * n_sample_sizes * (n_marginals + n_contrasts); // 50*2*3 = 300

        let result = run_batch(&spec, &sample_sizes, n_sims, 42, None).unwrap();

        assert_eq!(
            result.uncorrected.len(),
            expected,
            "uncorrected buffer must be n_sims*n_sample_sizes*(marginals+contrasts)"
        );
        assert_eq!(
            result.corrected.len(),
            expected,
            "corrected buffer must be n_sims*n_sample_sizes*(marginals+contrasts)"
        );
        assert_eq!(result.shape.n_targets, (n_marginals + n_contrasts) as u32);
        // Per-(sim, N) buffers are not multiplied by the target stride.
        assert_eq!(result.converged.len(), n_sims as usize * n_sample_sizes);
        // No posthoc block requested ⇒ the posthoc buffers stay empty.
        assert!(result.posthoc_unc.is_empty());
        assert!(result.posthoc_cor.is_empty());
    }

    /// Native determinism (Property D): `run_batch` (multi-core, rayon) and
    /// `run_batch_st` (single-core) return BIT-IDENTICAL `BatchResult`s for the
    /// same `(spec, base_seed, n_sims)`, independent of thread count. Holds
    /// because every per-sim stream keys purely on the global `sim_id` via
    /// `pcg_mix64(base_seed, sim_id)` (never on a per-thread offset), and every
    /// `BatchResult` field is an integer significance/convergence tensor whose
    /// chunk merge is a concatenation in canonical `sim_id` order — there is no
    /// floating-point reduction whose associativity could depend on the rayon
    /// split, so MT and ST cannot diverge.
    ///
    /// `two_factor_spec` is the fixture on purpose: two marginal targets + a
    /// factor block + an interaction populate `uncorrected`/`corrected`/
    /// `converged`/`boundary_hit`/`factor_excluded` together, and `n_sims = 2000`
    /// over a two-point n-grid forces several rayon chunks so a
    /// thread-split-dependent merge bug would actually surface here.
    ///
    /// Forward guard: if a future change lands a non-integer (f64) field in
    /// `BatchResult`, this gate stays valid only if that field sums in canonical
    /// `sim_id` order. A rayon-order f64 reduction would make MT/ST diverge in
    /// the low bits and regress this test — that is the signal, not noise to
    /// loosen.
    #[test]
    fn run_batch_bit_identical_1_vs_n_threads() {
        let spec = two_factor_spec();
        let base_seed = 2137u64;
        let n_sims = 2000u32;
        let n_grid = [200u32, 500];
        let mt = run_batch(&spec, &n_grid, n_sims, base_seed, None).unwrap();
        let st = run_batch_st(&spec, &n_grid, n_sims, base_seed, None).unwrap();

        // Every BatchResult tensor is integer-valued, so equality IS bit-identity.
        assert_eq!(
            mt.uncorrected, st.uncorrected,
            "uncorrected significance diverged"
        );
        assert_eq!(
            mt.corrected, st.corrected,
            "corrected significance diverged"
        );
        assert_eq!(mt.posthoc_unc, st.posthoc_unc, "posthoc_unc diverged");
        assert_eq!(mt.posthoc_cor, st.posthoc_cor, "posthoc_cor diverged");
        assert_eq!(mt.converged, st.converged, "convergence diverged");
        assert_eq!(mt.boundary_hit, st.boundary_hit, "boundary_hit diverged");
        assert_eq!(mt.joint_unc, st.joint_unc, "joint_unc diverged");
        assert_eq!(mt.joint_cor, st.joint_cor, "joint_cor diverged");
        assert_eq!(mt.overall, st.overall, "overall diverged");
        assert_eq!(
            mt.factor_excluded, st.factor_excluded,
            "factor_excluded diverged"
        );
        assert_eq!(mt.shape.n_sims, st.shape.n_sims);
        assert_eq!(mt.shape.n_sample_sizes, st.shape.n_sample_sizes);
        assert_eq!(mt.shape.n_targets, st.shape.n_targets);
        assert_eq!(mt.shape.n_factors, st.shape.n_factors);
    }

    #[test]
    fn run_batch_power_increases_with_n() {
        let spec = minimal_spec();
        let result = run_batch(&spec, &[30, 200], 500, 42, None).unwrap();
        let stride = 1usize;
        let mut p30 = 0usize;
        let mut p200 = 0usize;
        for s in 0..500 {
            p30 += result.uncorrected[s * 2 * stride] as usize;
            p200 += result.uncorrected[s * 2 * stride + stride] as usize;
        }
        assert!(p200 > p30, "power(200) {p200} must exceed power(30) {p30}");
    }

    #[test]
    fn run_batch_validates_sample_sizes() {
        let spec = minimal_spec();
        // Non-increasing.
        let err = run_batch(&spec, &[100, 100], 10, 42, None).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSpec(_)));
        // Empty.
        let err = run_batch(&spec, &[], 10, 42, None).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSpec(_)));
    }

    #[test]
    fn run_batch_rejects_bad_target_index() {
        let mut spec = minimal_spec();
        spec.target_indices = vec![5];
        let err = run_batch(&spec, &[100], 10, 42, None).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSpec(_)));
    }

    #[test]
    fn run_batch_rejects_correlation_length_mismatch() {
        // correlation.len() must equal n_non_factor². A 1-predictor spec
        // with a length-2 correlation vector is rejected as InvalidSpec.
        let mut spec = minimal_spec();
        spec.correlation = vec![1.0, 0.0];
        let err = run_batch(&spec, &[100], 10, 42, None).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidSpec(_)),
            "expected InvalidSpec for correlation length mismatch, got {err:?}"
        );
    }

    #[test]
    fn run_batch_rejects_non_psd_correlation() {
        // A symmetric-but-indefinite correlation matrix fails the trial Cholesky
        // and is rejected as CorrelationNotPSD. [[1,2],[2,1]] has an eigenvalue of −1.
        let mut spec = minimal_spec();
        spec.n_non_factor = 2;
        spec.correlation = vec![1.0, 2.0, 2.0, 1.0];
        spec.var_types = vec![Distribution::Normal, Distribution::Normal];
        spec.var_params = vec![0.0, 0.0];
        spec.effect_sizes = vec![0.0, 0.5, 0.5];
        spec.target_indices = vec![1, 2];
        let err = run_batch(&spec, &[100], 10, 42, None).unwrap_err();
        assert!(
            matches!(err, EngineError::CorrelationNotPSD),
            "expected CorrelationNotPSD for indefinite correlation, got {err:?}"
        );
    }

    #[test]
    fn run_batch_rejects_non_psd_correlation_in_non_optimistic_scenario() {
        // The up-front PSD check sits before scenario dispatch, so a non-PSD
        // INPUT matrix is rejected even for a non-optimistic scenario — whose
        // per-sim path would otherwise silently PSD-repair its own perturbed
        // copy. Uses the classic in-range-but-indefinite 3×3 matrix
        // [[1,.9,.9],[.9,1,-.9],[.9,-.9,1]] (det < 0): passes range/symmetry/
        // diagonal but fails the trial Cholesky.
        let mut spec = minimal_spec();
        spec.n_non_factor = 3;
        spec.correlation = vec![
            1.0, 0.9, 0.9, //
            0.9, 1.0, -0.9, //
            0.9, -0.9, 1.0,
        ];
        spec.var_types = vec![
            Distribution::Normal,
            Distribution::Normal,
            Distribution::Normal,
        ];
        spec.var_params = vec![0.0, 0.0, 0.0];
        spec.effect_sizes = vec![0.0, 0.5, 0.5, 0.5];
        spec.target_indices = vec![1, 2, 3];
        // A non-zero correlation_noise_sd flips is_optimistic() to false,
        // routing data_gen to perturb_correlation → psd_repair_and_factor.
        spec.scenario = ScenarioPerturbations {
            name: "pessimistic".into(),
            correlation_noise_sd: 0.1,
            ..ScenarioPerturbations::optimistic()
        };
        assert!(!spec.scenario.is_optimistic());
        let err = run_batch(&spec, &[100], 10, 42, None).unwrap_err();
        assert!(
            matches!(err, EngineError::CorrelationNotPSD),
            "expected CorrelationNotPSD before scenario dispatch, got {err:?}"
        );
    }

    struct CancelAtSecondCall {
        seen: std::sync::atomic::AtomicU32,
    }
    impl ProgressSink for CancelAtSecondCall {
        fn report(&self, _current: u64, _total: u64) -> bool {
            let prev = self.seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            prev < 1
        }
    }

    #[test]
    fn run_batch_cancel_propagates() {
        let spec = minimal_spec();
        let sink = CancelAtSecondCall {
            seen: std::sync::atomic::AtomicU32::new(0),
        };
        // progress_step = n_sims / 50 = 20 → reports fire every 20 sims
        // (~50 reports per run). Cancellation on the 2nd report should abort.
        let err = run_batch(&spec, &[100], 1000, 42, Some(&sink)).unwrap_err();
        assert!(matches!(err, EngineError::Cancelled));
    }

    /// `report` never cancels; only the per-sim `is_cancelled` poll does. Proves
    /// cancellation is decoupled from the ~50×/run report checkpoints, so a slow
    /// run does not wait `progress_step` fits before observing cancel.
    struct CancelViaPoll {
        polls: std::sync::atomic::AtomicU32,
    }
    impl ProgressSink for CancelViaPoll {
        fn report(&self, _current: u64, _total: u64) -> bool {
            true // never cancels via the checkpoint path
        }
        fn is_cancelled(&self) -> bool {
            self.polls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                >= 3
        }
    }

    #[test]
    fn run_batch_cancel_via_per_sim_poll() {
        let spec = minimal_spec();
        let sink = CancelViaPoll {
            polls: std::sync::atomic::AtomicU32::new(0),
        };
        let err = run_batch(&spec, &[100], 1000, 42, Some(&sink)).unwrap_err();
        assert!(matches!(err, EngineError::Cancelled));
    }

    /// Build a minimal Logit spec — intercept at column 0 = logit(0.3),
    /// β₁ = 0.5. Effects layout follows the OLS convention.
    fn minimal_logit_spec() -> SimulationSpec {
        let p = 0.3_f64;
        let intercept = (p / (1.0 - p)).ln();
        SimulationSpec {
            effect_sizes: vec![intercept, 0.5],
            outcome_kind: OutcomeKind::Binary,
            estimator: EstimatorSpec::Glm,
            intercept,
            ..crate::test_support::base_spec()
        }
    }

    #[test]
    fn run_batch_rejects_logit_with_posthoc() {
        let mut spec = minimal_logit_spec();
        spec.posthoc = vec![crate::spec::PosthocSpec {
            factor_index: 0,
            target_indices: vec![1],
        }];
        let err = run_batch(&spec, &[200], 10, 42, None).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSpec(_)));
    }

    /// A clustered logit is a GLMM, whose arm fills only the marginal slots.
    #[test]
    fn run_batch_rejects_clustered_logit_with_contrast() {
        let mut spec = minimal_logit_spec();
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 10 },
            tau_squared: 0.2,
            slopes: vec![],
            extra_groupings: vec![],
        });
        spec.contrast_pairs = vec![(0, 1)];
        let err = run_batch(&spec, &[200], 10, 42, None).unwrap_err();
        assert!(
            matches!(&err, EngineError::InvalidSpec(m) if m.contains("contrasts")),
            "{err:?}"
        );
    }

    /// GLM (unclustered logit) determinism across dispatch: the multi-core
    /// `run_batch` and the single-core `run_batch_st` return identical buffers
    /// for the same seed (the IRLS arm's twin of
    /// `run_batch_bit_identical_1_vs_n_threads`).
    #[test]
    fn run_batch_logit_seed_reproducibility() {
        let spec = minimal_logit_spec();
        let mt = run_batch(&spec, &[200], 50, 123, None).unwrap();
        let st = run_batch_st(&spec, &[200], 50, 123, None).unwrap();
        assert_eq!(mt.uncorrected, st.uncorrected);
        assert_eq!(mt.corrected, st.corrected);
        assert_eq!(mt.converged, st.converged);
        assert_eq!(mt.boundary_hit, st.boundary_hit);
    }

    /// A between-within LMM fit that collapsed (τ̂² pinned at 0, `boundary_hit
    /// == 1`) is decided against the residual df, not the between df. Design:
    /// `y ~ x1 + (1 | g)`, x1 cluster-level, 6 clusters x 10 rows = 60, true
    /// τ² = 0 so a large share of fits pin.
    ///
    ///   live      p = 2, p_between = 2, g = 6 => df_between = 4,
    ///             crit t^2(0.975; 4) = 7.7086
    ///   collapsed df = N − P = 58, crit t^2(0.975; 58) = 4.0139
    ///
    /// Every converged sim's flag must equal `t^2 > crit(bh)` exactly, and the
    /// run must contain both kinds of fit and sims where the two crits disagree.
    #[test]
    fn lme_collapsed_fit_uses_residual_df() {
        let mut spec = minimal_lme_spec();
        spec.df_method = DfMethod::BetweenWithin;
        spec.between_var_indices = vec![1];
        spec.effect_sizes = vec![0.0, 0.6];
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 6 },
            tau_squared: 0.0,
            slopes: vec![],
            extra_groupings: vec![],
        });
        let t_live = crate::critvals::t_ppf(0.975, 4.0);
        let crit_live = t_live * t_live;
        let t_coll = crate::critvals::t_ppf(0.975, 58.0);
        let crit_coll = t_coll * t_coll;

        let n_sims = 96u32;
        let (batch, stat_sq) = run_batch_st_capture(&spec, &[60], n_sims, 2137).unwrap();
        let (mut live, mut collapsed, mut disagree) = (0, 0, 0);
        for (i, &t_sq) in stat_sq.iter().enumerate() {
            if batch.converged[i] == 0 {
                continue;
            }
            let crit = if batch.boundary_hit[i] == 1 {
                collapsed += 1;
                crit_coll
            } else {
                live += 1;
                crit_live
            };
            assert_eq!(
                batch.uncorrected[i],
                u8::from(t_sq > crit),
                "sim {i} (boundary_hit {}): t^2 {t_sq} must be decided against {crit}",
                batch.boundary_hit[i]
            );
            if (t_sq > crit_live) != (t_sq > crit_coll) {
                disagree += 1;
            }
        }
        assert!(
            collapsed >= 8,
            "expected many pinned fits at τ² = 0, got {collapsed}"
        );
        assert!(live >= 8, "expected some live fits, got {live}");
        assert!(
            disagree >= 4,
            "the two crits must disagree on some sims, got {disagree}"
        );
    }

    /// GLMM dispatch: a clustered logit (random intercept) routes Glm + cluster
    /// to glmm's GLMM fit, surfaces `n_variance_components == 1`, and writes a
    /// finite τ̂² for every converged fit.
    #[test]
    fn glm_cluster_batch_runs_and_surfaces_variance_components() {
        // y ~ x1 + (1 | g), logit, 12 clusters × 20 = 240, single random intercept.
        let mut spec = minimal_logit_spec();
        spec.cluster = Some(crate::spec::ClusterSpec::intercept_only(
            crate::spec::ClusterSizing::FixedClusters { n_clusters: 12 },
            0.20,
        ));
        let batch = run_batch(&spec, &[240], 64, 2137, None).unwrap();
        assert_eq!(batch.shape.n_variance_components, 1);
        let any_conv = batch.converged.iter().any(|&c| c != 0);
        assert!(any_conv, "some GLMM fits must converge");
        for i in 0..batch.converged.len() {
            if batch.converged[i] != 0 {
                assert!(
                    batch.tau_squared_hat[i].is_finite(),
                    "converged ⇒ finite τ̂²"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // LME tests
    // -----------------------------------------------------------------------

    /// Build a minimal LME spec: 1 continuous predictor (β₁ = 0.5),
    /// 5 clusters, τ² = 0.25.
    fn minimal_lme_spec() -> SimulationSpec {
        SimulationSpec {
            estimator: EstimatorSpec::Mle,
            cluster: Some(crate::spec::ClusterSpec {
                sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 5 },
                tau_squared: 0.25,
                slopes: vec![],
                extra_groupings: vec![],
            }),
            ..crate::test_support::base_spec()
        }
    }

    /// `y ~ x1 + x2 + (1 | g) + (1 | h)` with `h` crossed with `g` (6 × 4
    /// levels), `x1` cluster-level and `x2` within-cluster, under `auto`: a
    /// design the between/within split does not cover, so its targets are
    /// tested at each draw's Satterthwaite df.
    fn crossed_lme_spec() -> SimulationSpec {
        let mut spec = minimal_lme_spec();
        spec.df_method = DfMethod::Auto;
        spec.n_non_factor = 2;
        spec.correlation = vec![1.0, 0.0, 0.0, 1.0];
        spec.var_types = vec![Distribution::Normal; 2];
        spec.var_params = vec![0.0; 2];
        spec.between_var_indices = vec![1];
        spec.effect_sizes = vec![0.0, 0.6, 0.25];
        spec.target_indices = vec![1, 2];
        spec.correction_method = CorrectionMethod::Holm;
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 6 },
            tau_squared: 0.3,
            slopes: vec![],
            extra_groupings: vec![engine_contract::GroupingSpec {
                relation: engine_contract::GroupingRelation::Crossed { n_clusters: 4 },
                tau_squared: 0.2,
                slopes: vec![],
            }],
        });
        spec
    }

    /// Re-fit sim `sim_id`'s draw through the provided-data path, which
    /// reports that fit's per-target df and squared statistics.
    fn refit_draw(
        spec: &SimulationSpec,
        sim_id: u64,
        n: usize,
        seed: u64,
    ) -> crate::introspect::IntrospectResults {
        let p = n_predictors(spec);
        let mut ws = SimWorkspace::new(
            n,
            p,
            spec.n_non_factor as usize,
            spec.factor_n_levels.len(),
            spec.cluster.as_ref(),
        );
        generate_sim_data(spec, sim_id, seed, &mut ws).unwrap();
        let mut design = vec![0.0; n * p];
        for j in 0..p {
            for i in 0..n {
                design[j * n + i] = ws.x_full[(i, j)] as f64;
            }
        }
        let outcome: Vec<f64> = ws.y_full[..n].iter().map(|&v| v as f64).collect();
        let cids: Vec<u32> = ws.cluster_ids[..n].to_vec();
        crate::introspect::fit_provided_data(spec, seed, &design, n, p, &outcome, Some(&cids))
            .unwrap()
    }

    /// A Gaussian LMM tested at Satterthwaite df decides every draw at that
    /// draw's own df: each target's uncorrected flag is `p ≤ α` with `p` the t
    /// tail at the df the provided-data fit of the same draw reports, and the
    /// corrected flags (Holm or BH) are R's `p.adjust(p, method)` decisions on
    /// those p-values. The run must also contain draws where the asymptotic
    /// Wald z decides otherwise, or the check would not discriminate. Returns
    /// how many converged draws gave their targets different df.
    fn assert_each_draw_at_satterthwaite_df(spec: &SimulationSpec) -> usize {
        let m = spec.target_indices.len();
        let (n, n_sims, seed) = (96usize, 32u32, 2137u64);
        let (batch, stat_sq) = run_batch_st_capture(spec, &[n as u32], n_sims, seed).unwrap();
        let z = crate::critvals::norm_ppf(0.975);
        let (mut converged, mut differs_from_z, mut df_differ) = (0, 0, 0);
        for sim in 0..n_sims as usize {
            if batch.converged[sim] == 0 {
                continue;
            }
            converged += 1;
            let r = refit_draw(spec, sim as u64, n, seed);
            if r.df_per_target.windows(2).any(|w| w[0] != w[1]) {
                df_differ += 1;
            }
            assert_eq!(
                r.df_per_target.len(),
                m,
                "sim {sim}: Satterthwaite df per target"
            );
            let mut p = vec![0.0; m];
            for j in 0..m {
                let t_sq = stat_sq[sim * m + j];
                let refit_t_sq = r.statistic[j] * r.statistic[j];
                assert!(
                    (t_sq - refit_t_sq).abs() <= 1e-12 * t_sq,
                    "sim {sim}: same fit"
                );
                p[j] = crate::critvals::t_tail_sq(t_sq, r.df_per_target[j]);
                assert_eq!(
                    batch.uncorrected[sim * m + j],
                    u8::from(p[j] <= 0.05),
                    "sim {sim} target {j}: t² {t_sq} at df {}",
                    r.df_per_target[j]
                );
                if u8::from(t_sq > z * z) != batch.uncorrected[sim * m + j] {
                    differs_from_z += 1;
                }
            }
            let mut adjusted = vec![0u8; m];
            crate::correction::apply_correction_p(spec.correction_method, &p, 0.05, &mut adjusted);
            assert_eq!(
                &batch.corrected[sim * m..(sim + 1) * m],
                &adjusted[..],
                "sim {sim}: {:?}",
                spec.correction_method
            );
        }
        assert!(
            converged >= 28,
            "expected nearly every fit to converge, got {converged}"
        );
        assert!(
            differs_from_z >= 2,
            "Satterthwaite and Wald z must disagree on some draws"
        );
        df_differ
    }

    #[test]
    fn crossed_lme_decides_each_draw_at_its_satterthwaite_df() {
        assert_each_draw_at_satterthwaite_df(&crossed_lme_spec());
    }

    /// `y ~ x1 + x2 + (1 + x1 | g)`, 8 clusters, `x1` within-cluster with a
    /// random slope and `x2` cluster-level, targets both, under `auto`: a
    /// single-grouping LMM with a primary slope, so each draw is tested at its
    /// Satterthwaite df. `x1`'s df rests on the clusters through its slope and
    /// `x2`'s on the cluster-level split, so the two targets' df differ.
    fn slope_lme_spec() -> SimulationSpec {
        let mut spec = crossed_lme_spec();
        spec.between_var_indices = vec![2];
        spec.effect_sizes = vec![0.0, 0.3, 0.5];
        let cluster = spec.cluster.as_mut().unwrap();
        cluster.sizing = crate::spec::ClusterSizing::FixedClusters { n_clusters: 8 };
        cluster.extra_groupings.clear();
        cluster.slopes = vec![engine_contract::SlopeTerm {
            column: engine_contract::ColumnId(0),
            variance: 0.1,
            corr_with_intercept: 0.2,
            corr_with: vec![],
        }];
        spec.cluster_slope_design_cols = vec![1];
        spec
    }

    /// The slope design under `auto` decides each draw at its Satterthwaite
    /// df, with Holm and BH taken as `p.adjust` on per-target p-values whose
    /// df differ, and on two `test_formula` reduced fits: one that drops `x2`
    /// after the slope column (the slope stays on fitted column 1), and one
    /// with the slope on `x2` that drops `x1` before it, so the slope moves
    /// from design column 2 to fitted column 1.
    #[test]
    fn slope_lme_decides_each_draw_at_its_satterthwaite_df() {
        assert_eq!(
            crate::critvals::mixed_test(&slope_lme_spec()).unwrap(),
            Some(MixedTest::Satterthwaite)
        );
        for correction in [CorrectionMethod::Holm, CorrectionMethod::BenjaminiHochberg] {
            let mut spec = slope_lme_spec();
            spec.correction_method = correction;
            let df_differ = assert_each_draw_at_satterthwaite_df(&spec);
            assert!(
                df_differ >= 28,
                "{correction:?}: the targets' df must differ, got {df_differ} draws"
            );
        }
        let mut reduced = slope_lme_spec();
        reduced.target_indices = vec![1];
        reduced.fit_columns = vec![0, 1];
        assert_each_draw_at_satterthwaite_df(&reduced);

        let mut shifted = slope_lme_spec();
        shifted.between_var_indices = vec![1];
        shifted.effect_sizes = vec![0.0, 0.5, 0.3];
        shifted.cluster.as_mut().unwrap().slopes[0].column = engine_contract::ColumnId(1);
        shifted.cluster_slope_design_cols = vec![2];
        shifted.target_indices = vec![2];
        shifted.fit_columns = vec![0, 2];
        assert_each_draw_at_satterthwaite_df(&shifted);
    }

    /// Named `satterthwaite` on a single-grouping intercept-only LMM, which
    /// `auto` would test at between-within df, runs per-draw Satterthwaite.
    #[test]
    fn named_satterthwaite_runs_on_intercept_only_lmm() {
        let mut spec = crossed_lme_spec();
        spec.cluster.as_mut().unwrap().extra_groupings.clear();
        spec.df_method = DfMethod::Satterthwaite;
        assert_each_draw_at_satterthwaite_df(&spec);
    }

    /// Named `between_within` on the slope design keeps the between-within
    /// table: every converged draw is `t² > crit` at its target's between or
    /// within df (`x1` within: 96 − 3 − (8 − 2) = 87; `x2` between: 8 − 2 = 6),
    /// or the residual df 93 on a collapsed fit. `auto` on the same draws must
    /// decide some of them differently.
    #[test]
    fn named_between_within_on_slope_lmm_keeps_the_table() {
        let mut bw = slope_lme_spec();
        bw.df_method = DfMethod::BetweenWithin;
        let (n, n_sims, seed) = (96u32, 48u32, 2137u64);
        let (batch, stat_sq) = run_batch_st_capture(&bw, &[n], n_sims, seed).unwrap();
        let auto = run_batch_st(&slope_lme_spec(), &[n], n_sims, seed, None).unwrap();
        let crit = |df: f64| {
            let t = crate::critvals::t_ppf(0.975, df);
            t * t
        };
        let collapsed_crit = crit(93.0);
        let live_crit = [crit(87.0), crit(6.0)];
        let mut converged = 0;
        for sim in 0..n_sims as usize {
            if batch.converged[sim] == 0 {
                continue;
            }
            converged += 1;
            let collapsed = fit_collapsed(2, batch.pinned_components[sim]);
            for j in 0..2 {
                let c = if collapsed {
                    collapsed_crit
                } else {
                    live_crit[j]
                };
                let t_sq = stat_sq[sim * 2 + j];
                assert_eq!(
                    batch.uncorrected[sim * 2 + j],
                    u8::from(t_sq > c),
                    "sim {sim} target {j}: t² {t_sq} vs {c}"
                );
            }
        }
        assert!(converged >= 40, "got {converged} converged fits");
        assert_eq!(batch.converged, auto.converged, "same fits");
        assert_ne!(
            batch.uncorrected, auto.uncorrected,
            "auto must test the slope design differently"
        );
    }

    /// The same on the `test_formula` reduced fit, whose one-shot workspace
    /// and compact column order differ from the hot fit's: the test design
    /// keeps `{intercept, x2}`, so the target's fitted column (1) is not its
    /// design column (2). `x2` is made cluster-level so its df is small and
    /// Satterthwaite departs from Wald z.
    #[test]
    fn crossed_lme_reduced_fit_decides_each_draw_at_its_satterthwaite_df() {
        let mut spec = crossed_lme_spec();
        spec.between_var_indices = vec![2];
        spec.effect_sizes = vec![0.0, 0.25, 0.6];
        spec.target_indices = vec![2];
        spec.fit_columns = vec![0, 2];
        assert_each_draw_at_satterthwaite_df(&spec);
    }

    /// Tukey HSD on a crossed LMM decides each draw at the target's own
    /// Satterthwaite df. For a 2-level factor the studentized range at k = 2 is
    /// the two-sided t, so the factor target's flag must equal `t tail ≤ α` at
    /// the draw's df; the continuous target has no Tukey k and never passes.
    #[test]
    fn crossed_lme_tukey_decides_each_draw_at_its_satterthwaite_df() {
        let mut spec = lme_factor_spec(0.3, 0.45, vec![0.5, 0.5], 0);
        spec.df_method = DfMethod::Auto;
        spec.correction_method = CorrectionMethod::TukeyHsd;
        spec.cluster = crossed_lme_spec().cluster;
        let (n, n_sims, seed) = (96usize, 48u32, 2137u64);
        let (batch, stat_sq) = run_batch_st_capture(&spec, &[n as u32], n_sims, seed).unwrap();
        let (mut converged, mut wrong_k_differs) = (0, 0);
        for sim in 0..n_sims as usize {
            if batch.converged[sim] == 0 {
                continue;
            }
            converged += 1;
            let r = refit_draw(&spec, sim as u64, n, seed);
            let (t_sq, df) = (stat_sq[sim * 2 + 1], r.df_per_target[1]);
            let p = crate::critvals::t_tail_sq(t_sq, df);
            assert_eq!(
                batch.corrected[sim * 2 + 1],
                u8::from(p <= 0.05),
                "sim {sim}"
            );
            assert_eq!(batch.corrected[sim * 2], 0, "sim {sim}: continuous target");
            // A k = 3 lookup would decide this draw differently.
            use commonstats::dist::ContinuousCdf;
            let k3 = commonstats::dist::StudentizedRange::new(3.0, df).unwrap();
            if (k3.sf(std::f64::consts::SQRT_2 * t_sq.sqrt()) <= 0.05) != (p <= 0.05) {
                wrong_k_differs += 1;
            }
        }
        assert!(
            converged >= 40,
            "expected nearly every fit to converge, got {converged}"
        );
        assert!(
            wrong_k_differs >= 2,
            "the draws must discriminate k = 2 from k = 3"
        );
    }

    /// Against the asymptotic reference on the same draws, the Satterthwaite t
    /// can only reject less: every p-value grows, so no uncorrected, Holm, BH or
    /// joint flag turns on, on the hot fit and on the `test_formula` reduced fit
    /// alike, and some turn off.
    #[test]
    fn crossed_satterthwaite_only_removes_rejections() {
        let (n, n_sims, seed) = (96u32, 48u32, 2137u64);
        for (correction, fit_columns) in [
            (CorrectionMethod::Holm, vec![]),
            (CorrectionMethod::BenjaminiHochberg, vec![]),
            (CorrectionMethod::Bonferroni, vec![0, 1]),
        ] {
            let mut bw = crossed_lme_spec();
            bw.correction_method = correction;
            if !fit_columns.is_empty() {
                bw.target_indices = vec![1];
            }
            bw.fit_columns = fit_columns.clone();
            let mut asym = bw.clone();
            asym.df_method = DfMethod::Asymptotic;
            let b = run_batch(&bw, &[n], n_sims, seed, None).unwrap();
            let a = run_batch(&asym, &[n], n_sims, seed, None).unwrap();
            let label = format!("{correction:?}, fit_columns {fit_columns:?}");
            assert_eq!(b.converged, a.converged, "{label}: same fits");
            for (bs, as_) in [
                (&b.uncorrected, &a.uncorrected),
                (&b.corrected, &a.corrected),
                (&b.joint_unc, &a.joint_unc),
            ] {
                assert!(
                    bs.iter().zip(as_.iter()).all(|(&x, &y)| x <= y),
                    "{label}: a flag turned on"
                );
            }
            let count = |v: &[u8]| v.iter().map(|&x| x as u32).sum::<u32>();
            assert!(
                count(&b.uncorrected) < count(&a.uncorrected),
                "{label}: some rejection must turn off"
            );
        }
    }

    /// A mixed spec whose fit is reduced by `test_formula` must take its
    /// between-within denominator df from the REDUCED design, not the full one.
    /// Design: `y ~ x1 + x2 + x3 + x4 + (1 | g)`, all four predictors
    /// cluster-level, 6 clusters x 10 rows = 60, target x1, `fit_columns = [0, 1]`.
    ///
    ///   full    p = 5, p_between = 5, g = 6 => df_between = 6 - 5 = 1,
    ///           crit t^2(0.975; 1) = 161.4476
    ///   reduced p = 2, p_between = 2, g = 6 => df_between = 6 - 2 = 4,
    ///           crit t^2(0.975; 4) =   7.7086
    ///
    /// Every converged sim's significance flag must equal `t^2 > 7.7086` exactly,
    /// and the two thresholds must disagree on a real share of the sims — without
    /// that second check the first one would pass on a design where the tables
    /// happen to decide alike.
    #[test]
    fn lme_test_formula_uses_reduced_between_within_df() {
        let mut spec = minimal_lme_spec();
        spec.df_method = DfMethod::BetweenWithin;
        spec.n_non_factor = 4;
        spec.correlation = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        spec.var_types = vec![Distribution::Normal; 4];
        spec.var_params = vec![0.0; 4];
        spec.between_var_indices = vec![1, 2, 3, 4];
        spec.effect_sizes = vec![0.0, 1.0, 0.0, 0.0, 0.0];
        spec.target_indices = vec![1];
        spec.fit_columns = vec![0, 1];
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 6 },
            tau_squared: 0.01,
            slopes: vec![],
            extra_groupings: vec![],
        });

        let t_red = crate::critvals::t_ppf(0.975, 4.0);
        let crit_reduced = t_red * t_red;
        let t_full = crate::critvals::t_ppf(0.975, 1.0);
        let crit_full = t_full * t_full;
        // A fit that pinned τ̂² at 0 is decided against the reduced model's
        // residual df instead (60 − 2 = 58; see `lme_collapsed_fit_uses_residual_df`).
        let t_coll = crate::critvals::t_ppf(0.975, 58.0);
        let crit_collapsed = t_coll * t_coll;

        let n_sims = 64u32;
        let (batch, stat_sq) = run_batch_st_capture(&spec, &[60], n_sims, 2137).unwrap();
        let mut converged = 0;
        let mut live = 0;
        let mut disagree = 0;
        for (i, &t_sq) in stat_sq.iter().enumerate() {
            if batch.converged[i] == 0 {
                continue;
            }
            converged += 1;
            if batch.boundary_hit[i] == 1 {
                assert_eq!(
                    batch.uncorrected[i],
                    u8::from(t_sq > crit_collapsed),
                    "sim {i} (pinned): t^2 {t_sq} must be decided against the reduced \
                     model's residual-df crit {crit_collapsed}"
                );
                continue;
            }
            live += 1;
            assert_eq!(
                batch.uncorrected[i],
                u8::from(t_sq > crit_reduced),
                "sim {i}: t^2 {t_sq} must be decided against the reduced-model crit \
                 {crit_reduced}, not the full-model crit {crit_full}"
            );
            if (t_sq > crit_reduced) != (t_sq > crit_full) {
                disagree += 1;
            }
        }
        assert!(
            converged as f64 >= 0.9 * n_sims as f64,
            "expected nearly every fit to converge, got {converged}/{n_sims}"
        );
        assert!(
            live >= 16 && disagree * 4 >= live,
            "the two tables must decide differently on a real share of live sims for \
             this test to discriminate, got {disagree}/{live}"
        );
    }

    /// A between-within spec whose FULL design has no between-cluster df left
    /// (`g − p_between < 1`) still runs when `test_formula` reduces every fit to
    /// a design that does: 4 clusters, 4 cluster-level predictors
    /// (full p_between = 5 ⇒ df_between = −1), fitted down to `{intercept, x1}`
    /// (p_between = 2 ⇒ df_between = 2, df_within = 38 − 2 = 36). No fit ever
    /// reads a full-width threshold, so the full width must not gate the run.
    #[test]
    fn between_within_full_design_df_gate_does_not_block_reduced_fit() {
        let mut spec = minimal_lme_spec();
        spec.df_method = DfMethod::BetweenWithin;
        spec.n_non_factor = 4;
        spec.correlation = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        spec.var_types = vec![Distribution::Normal; 4];
        spec.var_params = vec![0.0; 4];
        spec.between_var_indices = vec![1, 2, 3, 4];
        spec.effect_sizes = vec![0.0, 1.0, 0.0, 0.0, 0.0];
        spec.target_indices = vec![1];
        spec.fit_columns = vec![0, 1];
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 4 },
            tau_squared: 0.25,
            slopes: vec![],
            extra_groupings: vec![],
        });

        let n_sims = 32u32;
        let (batch, stat_sq) = run_batch_st_capture(&spec, &[40], n_sims, 2137)
            .expect("the reduced fit has between-within df to spare and must run");

        // The thresholds actually applied are the reduced design's, not the
        // full design's (which has no df at all).
        let t_red = crate::critvals::t_ppf(0.975, 2.0);
        let crit_reduced = t_red * t_red;
        let t_coll = crate::critvals::t_ppf(0.975, 38.0);
        let crit_collapsed = t_coll * t_coll;
        let mut converged = 0;
        for (i, &t_sq) in stat_sq.iter().enumerate() {
            if batch.converged[i] == 0 {
                continue;
            }
            converged += 1;
            let crit = if batch.boundary_hit[i] == 1 {
                crit_collapsed
            } else {
                crit_reduced
            };
            assert_eq!(
                batch.uncorrected[i],
                u8::from(t_sq > crit),
                "sim {i}: t^2 {t_sq} must be decided against the reduced-design crit {crit}"
            );
        }
        assert!(
            converged as f64 >= 0.9 * n_sims as f64,
            "expected nearly every fit to converge, got {converged}/{n_sims}"
        );
    }

    /// The between-within df refusal still fires when the FITTED design is the
    /// one without between-cluster df: same 4-cluster spec, but the test formula
    /// keeps all four cluster-level predictors (p_between = 4 ⇒ df_between = 0).
    #[test]
    fn between_within_refuses_when_fitted_design_has_no_between_df() {
        let mut spec = minimal_lme_spec();
        spec.df_method = DfMethod::BetweenWithin;
        spec.n_non_factor = 4;
        spec.correlation = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        spec.var_types = vec![Distribution::Normal; 4];
        spec.var_params = vec![0.0; 4];
        spec.between_var_indices = vec![1, 2, 3, 4];
        spec.effect_sizes = vec![0.0, 1.0, 0.0, 0.0, 0.0];
        spec.target_indices = vec![1];
        spec.fit_columns = vec![0, 1, 2, 3];
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 4 },
            tau_squared: 0.25,
            slopes: vec![],
            extra_groupings: vec![],
        });

        let err = run_batch(&spec, &[40], 8, 2137, None).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidSpec(_)),
            "expected InvalidSpec for a fitted design with df_between = 0, got {err:?}"
        );
    }

    /// Power rises with N on the Brent LMM grid. β₁ = 0.2 keeps every grid
    /// point strictly inside (0, n_sims), so the strict increase is a real
    /// check of the n-stride and prefix nesting rather than a ceiling tie.
    #[test]
    fn run_batch_lme_power_monotone_in_n() {
        let mut spec = minimal_lme_spec();
        spec.effect_sizes = vec![0.0, 0.2];
        // sample_sizes=[50, 100, 200]; n_sims=500; 1 target.
        let n_sims: u32 = 500;
        let sample_sizes = &[50u32, 100, 200];
        let result = run_batch(&spec, sample_sizes, n_sims, 42, None).unwrap();

        // layout: uncorrected[sim * n_sample_sizes * n_targets + n_idx * n_targets + t_idx]
        // n_targets=1, n_sample_sizes=3.
        let ns = n_sims as usize;
        let mut power = [0usize; 3];
        for s in 0..ns {
            for (n_idx, p) in power.iter_mut().enumerate() {
                *p += result.uncorrected[s * 3 + n_idx] as usize;
            }
        }

        assert!(
            power[0] > 0 && power[0] < power[1] && power[1] < power[2],
            "LME power must rise strictly with N: p50={}, p100={}, p200={}",
            power[0],
            power[1],
            power[2]
        );
        assert!(
            power[2] < ns,
            "p200={} at the ceiling makes the increase uninformative",
            power[2]
        );
    }

    /// Joint Wald-χ² buffers (LME shape rules):
    ///   - joint_unc / joint_cor have length n_sims × n_sample_sizes and carry
    ///     real rejections.
    ///   - the joint test sits OUTSIDE the correction family: under Bonferroni
    ///     over two targets the marginal `corrected` flags differ from
    ///     `uncorrected` on some sim, while `joint_cor == joint_unc` exactly.
    #[test]
    fn run_batch_lme_joint_buffers_populated() {
        let mut spec = minimal_lme_spec();
        spec.n_non_factor = 2;
        spec.correlation = vec![1.0, 0.0, 0.0, 1.0];
        spec.var_types = vec![Distribution::Normal, Distribution::Normal];
        spec.var_params = vec![0.0, 0.0];
        spec.effect_sizes = vec![0.0, 0.2, 0.2];
        spec.target_indices = vec![1, 2];
        spec.correction_method = CorrectionMethod::Bonferroni;
        let n_sims: u32 = 200;
        let result = run_batch(&spec, &[200], n_sims, 42, None).unwrap();
        let n = n_sims as usize;

        assert_eq!(result.joint_unc.len(), n, "joint_unc wrong length");
        assert_eq!(result.joint_cor.len(), n, "joint_cor wrong length");
        assert!(
            result.joint_unc.contains(&1),
            "joint_unc must carry some rejections"
        );
        assert_ne!(
            result.uncorrected, result.corrected,
            "Bonferroni over 2 targets must change some marginal verdict"
        );
        assert_eq!(
            result.joint_unc, result.joint_cor,
            "the joint test is outside the correction family: joint_cor == joint_unc"
        );
    }

    #[test]
    fn run_batch_ols_joint_buffers_all_zero() {
        // OLS spec — joint_unc / joint_cor must stay at the zero default.
        let spec = minimal_spec();
        let result = run_batch(&spec, &[100, 200], 50, 42, None).unwrap();
        for &b in &result.joint_unc {
            assert_eq!(b, 0, "OLS joint_unc must be all zero");
        }
        for &b in &result.joint_cor {
            assert_eq!(b, 0, "OLS joint_cor must be all zero");
        }
    }

    #[test]
    fn run_batch_overall_buffer_gated_on_flag() {
        let mut spec = minimal_spec();
        // Default flag is false → buffer should be empty.
        let r_off = run_batch(&spec, &[200], 20, 42, None).unwrap();
        assert!(
            r_off.overall.is_empty(),
            "overall must be empty when flag is off"
        );

        spec.report_overall = true;
        // β₁ = 0.15 at N = 200 puts t² astride the crit (≈ half the sims reject),
        // so the verdict identity below checks the overall crit, not a ceiling.
        spec.effect_sizes = vec![0.0, 0.15];
        let r_on = run_batch(&spec, &[200], 200, 42, None).unwrap();
        assert_eq!(
            r_on.overall.len(),
            200,
            "overall buffer must be n_sims × n_sample_sizes = 200"
        );
        // minimal_spec has one slope (p = 2), so the overall F tests that single
        // slope: F = t² and F(0.95; 1, ν) = t²(0.975; ν). The overall verdict
        // must therefore equal the marginal verdict on every sim.
        assert_eq!(
            r_on.overall, r_on.uncorrected,
            "with p = 2 the overall F verdict must equal the marginal t² verdict"
        );
        let hits = r_on.overall.iter().filter(|&&b| b == 1).count();
        assert!(
            hits > 0 && hits < 200,
            "intermediate power needed for the identity to bite, got {hits}/200"
        );
    }

    #[test]
    fn run_batch_overall_lme_always_zero() {
        let mut spec = minimal_lme_spec();
        spec.report_overall = true;
        let r = run_batch(&spec, &[50], 30, 42, None).unwrap();
        assert_eq!(r.overall.len(), 30);
        for &b in &r.overall {
            assert_eq!(
                b, 0,
                "LME must emit 0 in overall regardless of report_overall"
            );
        }
    }

    #[test]
    fn run_batch_overall_zero_on_non_converged() {
        let mut spec = minimal_logit_spec();
        spec.report_overall = true;
        spec.max_failed_fraction = 1.0;
        // Drive separation so most fits fail.
        spec.effect_sizes = vec![0.0, 20.0]; // huge effect → separation at any N
        let r = run_batch(&spec, &[40], 30, 42, None).unwrap();
        assert_eq!(r.overall.len(), 30);
        assert!(
            r.converged.contains(&0),
            "the separation design must leave some fits non-converged"
        );
        for (i, &b) in r.overall.iter().enumerate() {
            if r.converged[i] == 0 {
                assert_eq!(b, 0, "non-converged sim {i} must have overall=0");
            }
        }
    }

    /// LME without ClusterSpec → InvalidSpec.
    #[test]
    fn run_batch_lme_rejects_no_cluster_spec() {
        let mut spec = minimal_lme_spec();
        spec.cluster = None;
        let err = run_batch(&spec, &[50], 10, 42, None).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidSpec(_)),
            "Expected InvalidSpec, got {err:?}"
        );
    }

    /// A `FixedSize` design whose largest sample size is not a whole number of
    /// clusters is refused, not run. The per-cluster draw buffers are sized by
    /// flooring `max_n / cluster_size`, while the row→cluster map sends the
    /// remainder rows to one further cluster, so generation would index past the
    /// end of those buffers.
    #[test]
    fn run_batch_rejects_fixed_size_partial_trailing_cluster() {
        let mut spec = minimal_lme_spec();
        spec.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedSize { cluster_size: 8 },
            tau_squared: 0.25,
            slopes: vec![],
            extra_groupings: vec![],
        });
        let err = run_batch(&spec, &[41], 8, 42, None).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidSpec(_)),
            "expected InvalidSpec for N = 41 in clusters of 8, got {err:?}"
        );
        // The same design on a whole number of clusters still runs.
        run_batch(&spec, &[40], 8, 42, None)
            .expect("N = 40 is five complete clusters of 8 and must run");
    }

    /// LME + posthoc → InvalidSpec (posthoc stays Ols-only). Scenarios on the
    /// Mle path are no longer rejected — see `run_batch_lme_icc_noise_perturbs`.
    #[test]
    fn run_batch_lme_rejects_posthoc() {
        let mut spec = minimal_lme_spec();
        spec.posthoc = vec![crate::spec::PosthocSpec {
            factor_index: 0,
            target_indices: vec![1],
        }];
        let err = run_batch(&spec, &[50], 10, 42, None).unwrap_err();
        assert!(
            matches!(err, EngineError::InvalidSpec(_)),
            "Expected InvalidSpec for LME + posthoc, got {err:?}"
        );
    }

    #[test]
    fn run_batch_lme_rejects_contrast() {
        let mut spec = minimal_lme_spec();
        spec.contrast_pairs = vec![(0, 1)];
        let err = run_batch(&spec, &[50], 10, 42, None).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSpec(_)));
    }

    /// Removing the gate must not perturb the optimistic Mle path: the default
    /// (optimistic) scenario only ever skipped the now-deleted early return, so
    /// its output is structurally untouched. Pin a representative power count so
    /// a future change that leaks scenario state into the optimistic path trips.
    #[test]
    fn run_batch_lme_optimistic_unchanged() {
        let spec = minimal_lme_spec();
        let res = run_batch(&spec, &[100], 200, 2137, None).unwrap();
        let power: usize = res.uncorrected.iter().map(|&b| b as usize).sum();
        // Captured pre-gate-removal (optimistic path is identical before/after).
        assert_eq!(power, 197, "optimistic Mle power count drifted: {power}");
    }

    /// `icc_noise_sd > 0` measurably perturbs Mle results vs the zero-knob run:
    /// the per-sim τ² jitter (data_gen D6) changes the random-intercept variance,
    /// so the converged power count moves. The base run takes the optimistic fast
    /// path (no scenario RNG); the jittered run enters the scenario path, but with
    /// every other knob at zero its correlation/var-type/residual draws are
    /// identity no-ops and the data stream (tag 0) matches the base run — so any
    /// difference can come only from the τ² jitter.
    #[test]
    fn run_batch_lme_icc_noise_perturbs() {
        let base = minimal_lme_spec();
        let base_res = run_batch(&base, &[80], 400, 99, None).unwrap();
        let base_power: usize = base_res.uncorrected.iter().map(|&b| b as usize).sum();

        let mut jittered = minimal_lme_spec();
        jittered.scenario = ScenarioPerturbations {
            name: "pessimistic".into(),
            lme: Some(crate::spec::LmeScenarioPerturbations {
                random_effect_dist: ResidualDist::Normal,
                random_effect_df: 0.0,
                icc_noise_sd: 0.5, // large relative to base τ²=0.25 ⇒ visible shift
            }),
            ..Default::default()
        };
        assert!(!jittered.scenario.is_optimistic());
        let jit_res = run_batch(&jittered, &[80], 400, 99, None).unwrap();
        let jit_power: usize = jit_res.uncorrected.iter().map(|&b| b as usize).sum();

        assert_ne!(
            base_power, jit_power,
            "icc_noise_sd>0 must move Mle power vs zero-knob: base={base_power} jit={jit_power}"
        );
    }

    // -----------------------------------------------------------------------
    // Posthoc pairwise contrast tests
    // -----------------------------------------------------------------------

    #[test]
    fn build_posthoc_contrasts_is_all_pairwise() {
        // 1 continuous (col 1) + a 3-level factor (dummies at cols 2,3); reference = level 0.
        // p = 1 (intercept) + 1 (n_non_factor) + 2 (n_factor_dummies) = 4.
        let mut spec = minimal_spec();
        spec.n_non_factor = 1;
        spec.n_factor_dummies = 2;
        spec.factor_n_levels = vec![3];
        spec.factor_proportions = vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        spec.effect_sizes = vec![0.0, 0.0, 0.3, 0.5];
        spec.target_indices = vec![2, 3];
        spec.posthoc = vec![crate::spec::PosthocSpec {
            factor_index: 0,
            target_indices: vec![2, 3], // dummy cols in level order
        }];
        let cs = build_posthoc_contrasts(&spec).unwrap();
        assert_eq!(cs.len(), 3, "C(3,2) pairwise contrasts");
        assert_eq!(cs[0], vec![0.0, 0.0, 1.0, 0.0], "contrast (0,1): L1 vs ref");
        assert_eq!(cs[1], vec![0.0, 0.0, 0.0, 1.0], "contrast (0,2): L2 vs ref");
        assert_eq!(cs[2], vec![0.0, 0.0, -1.0, 1.0], "contrast (1,2): L2 vs L1");
    }

    // -----------------------------------------------------------------------
    // Posthoc Tukey-k crit test
    // -----------------------------------------------------------------------

    /// Build a minimal OLS spec with a 3-level factor, zero main targets
    /// (target_indices=[], contrast_pairs=[]), report_overall=true, and one
    /// 3-level posthoc block (→ 3 pairwise contrasts). This is the canonical
    /// ANOVA "overall + all-contrasts" request where n_targets == 0.
    ///
    /// Before the fix: panics at `chunks_exact_mut(0)`.
    /// After the fix: returns a valid BatchResult with empty main buffers and a
    /// populated 3-contrast posthoc block.
    fn zero_main_targets_posthoc_spec() -> SimulationSpec {
        // intercept + 1 continuous + 2 factor dummies = 4 predictors
        SimulationSpec {
            n_factor_dummies: 2,
            factor_n_levels: vec![3],
            factor_proportions: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            effect_sizes: vec![0.0, 0.0, 0.3, 0.5],
            target_indices: vec![],
            posthoc: vec![crate::spec::PosthocSpec {
                factor_index: 0,
                target_indices: vec![2, 3], // dummy cols for the 3-level factor
            }],
            report_overall: true,
            ..crate::test_support::base_spec()
        }
    }

    #[test]
    fn run_batch_zero_main_targets_with_posthoc() {
        // Regression test: n_targets == 0 must not panic at chunks_exact_mut(0).
        // The result must have empty main buffers and a populated 3-contrast
        // posthoc block.
        let spec = zero_main_targets_posthoc_spec();
        let n_sims = 40u32;
        let sample_sizes = &[120u32];
        let result = run_batch(&spec, sample_sizes, n_sims, 42, None)
            .expect("n_targets==0 with posthoc must not panic");

        // Shape checks.
        assert_eq!(result.shape.n_sims, n_sims);
        assert_eq!(result.shape.n_sample_sizes, 1);
        assert_eq!(result.shape.n_targets, 0);
        assert_eq!(result.shape.posthoc_blocks.len(), 1);
        assert_eq!(result.shape.posthoc_blocks[0].n_contrasts, 3);

        // Main buffers must be empty.
        assert!(result.uncorrected.is_empty(), "uncorrected must be empty");
        assert!(result.corrected.is_empty(), "corrected must be empty");

        // Converged/boundary_hit still have n_sims entries.
        assert_eq!(result.converged.len(), n_sims as usize);
        assert_eq!(result.boundary_hit.len(), n_sims as usize);

        // Posthoc buffers: n_sims * 1_ss * 3_contrasts = 120 bytes each.
        let expected_posthoc_len = (n_sims as usize) * 3;
        assert_eq!(result.posthoc_unc.len(), expected_posthoc_len);
        assert_eq!(result.posthoc_cor.len(), expected_posthoc_len);
        // At n=120, a medium effect (0.3/0.5 dummies) should fire at least sometimes.
        let posthoc_fire: usize = result.posthoc_unc.iter().map(|&b| b as usize).sum();
        assert!(
            posthoc_fire > 0,
            "at least some posthoc contrasts should be significant (effect=0.3/0.5, n=120)"
        );

        // overall buffer: n_sims entries (report_overall=true).
        assert_eq!(result.overall.len(), n_sims as usize);
        // At n=120 with medium effects, F should fire.
        let overall_fire: usize = result.overall.iter().map(|&b| b as usize).sum();
        assert!(
            overall_fire > 0,
            "at least some overall F tests should be significant"
        );

        // The sequential path (the WASM dispatch) takes the same zero-stride
        // route and must agree with the multi-core run.
        let st = run_batch_st(&spec, sample_sizes, n_sims, 42, None)
            .expect("run_batch_st n_targets==0 must not panic");
        assert!(st.uncorrected.is_empty());
        assert_eq!(st.posthoc_unc, result.posthoc_unc);
        assert_eq!(st.posthoc_cor, result.posthoc_cor);
        assert_eq!(st.overall, result.overall);
    }

    #[test]
    fn posthoc_tukey_crit_is_finite_and_between_unc_and_bonferroni() {
        let crit = CritValues {
            alpha: 0.05,
            posthoc_alpha: None,
        };
        let sample_sizes = [120u32];
        let n_pred = 4u32; // intercept + 1 cont + 2 dummies
        let factor_n_levels = [3i32];
        let tukey = build_posthoc_correction_crit_with_levels(
            &crit,
            &sample_sizes,
            n_pred,
            3,
            CorrectionMethod::TukeyHsd,
            EstimatorSpec::Ols,
            &factor_n_levels,
            &TukeyThresholds::default(),
        )
        .unwrap();
        assert_eq!(tukey.len(), 1);
        assert_eq!(tukey[0].len(), 3);
        // df = 120 − 4 = 116. Tukey HSD for k = 3 levels (3 contrasts) sits
        // strictly between the uncorrected t² and the Bonferroni(m = 3) t².
        let df = f64::from(sample_sizes[0] - n_pred);
        let unc = crate::critvals::t_ppf(1.0 - 0.05 / 2.0, df).powi(2);
        let bonf = crate::critvals::t_ppf(1.0 - 0.05 / (2.0 * 3.0), df).powi(2);
        for v in &tukey[0] {
            assert!(
                unc < *v && *v < bonf,
                "tukey posthoc crit {v} must lie in (unc {unc}, bonferroni {bonf})"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Exclusion helper tests
    // -----------------------------------------------------------------------

    /// Build a 2-factor spec: factor 0 is 2-level (1 dummy col at dummy_base),
    /// factor 1 is 3-level (2 dummy cols at dummy_base+1..+2), plus one
    /// interaction column `x1:factor0_dummy` at inter_base.
    ///
    /// Full column layout (p = 5):
    ///   col 0: intercept
    ///   col 1: continuous x1 (n_non_factor = 1)
    ///   col 2: factor0 dummy (dummy_base = 2, width = 1)
    ///   col 3: factor1 dummy[0] (level 1 vs ref)
    ///   col 4: factor1 dummy[1] (level 2 vs ref)
    ///   col 5: interaction x1 * col2 (inter_base = 5)
    fn two_factor_spec() -> SimulationSpec {
        // n_non_factor=1, n_factor_dummies=3, interactions=[vec![1,2]].
        // effect_sizes length = 1 + 1 + 3 + 1 = 6.
        SimulationSpec {
            n_factor_dummies: 3,
            factor_n_levels: vec![2, 3], // factor0: 2 levels, factor1: 3 levels
            factor_proportions: vec![0.5, 0.5, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            // effect_sizes: intercept, x1, f0_dummy, f1_dummy0, f1_dummy1, interaction
            effect_sizes: vec![0.0, 0.3, 0.2, 0.2, 0.3, 0.1],
            target_indices: vec![1, 2],
            // interaction: x1 (col 1) * factor0 dummy (col 2)
            interactions: vec![vec![1, 2]],
            ..crate::test_support::base_spec()
        }
    }

    /// `build_exclusion_remap` with factor 0 flagged (flag[0] = 1):
    ///   - dropped columns: col 2 (factor0 dummy) and col 5 (interaction x1*col2)
    ///   - kept columns: 0, 1, 3, 4 → p_red = 4
    ///   - col_remap[2] = -1, col_remap[5] = -1
    ///   - col_remap[1] = 1 (continuous target survives)
    #[test]
    fn build_exclusion_remap_drops_factor0_and_interaction() {
        let spec = two_factor_spec();
        // p = 1 + 1 + 3 + 1 = 6 columns total
        let p = 1
            + spec.n_non_factor as usize
            + spec.n_factor_dummies as usize
            + spec.interactions.len();
        let flags = [1u8, 0]; // factor0 excluded, factor1 kept
        let mut kept_cols: Vec<u32> = Vec::new();
        let mut col_remap = vec![-1i32; p];
        let p_red = build_exclusion_remap(&spec, &flags, &mut kept_cols, &mut col_remap);

        // intercept + x1 + 2 factor1 dummies = 4 kept columns
        assert_eq!(p_red, 4, "p_red must be 4 with factor0 dropped");
        assert_eq!(
            kept_cols,
            vec![0u32, 1, 3, 4],
            "kept cols: intercept, x1, f1 dummies"
        );

        // col_remap for kept columns: 0→0, 1→1, 3→2, 4→3
        assert_eq!(col_remap[0], 0, "intercept remap");
        assert_eq!(col_remap[1], 1, "x1 remap survives");
        // factor0 dummy and interaction are dropped
        assert_eq!(col_remap[2], -1, "factor0 dummy must be dropped");
        assert_eq!(col_remap[5], -1, "interaction x1:f0 must be dropped");
        // factor1 dummies get new positions
        assert_eq!(col_remap[3], 2, "f1 dummy0 remap");
        assert_eq!(col_remap[4], 3, "f1 dummy1 remap");
    }

    /// `fit_columns` can drop a *continuous* column — something factor flags
    /// cannot express. Keeping {intercept, x1} and dropping x2 (col 2) yields a
    /// 2-column reduced design. This is the `test_formula` keep-set entry point.
    #[test]
    fn build_exclusion_remap_honors_fit_columns_drops_continuous() {
        // build_exclusion_remap only reads n_non_factor / n_factor_dummies /
        // factor_n_levels / interactions / fit_columns; the rest of minimal_spec
        // is irrelevant to the column-keep logic exercised here.
        let mut spec = minimal_spec();
        spec.n_non_factor = 2; // cols: 0 intercept, 1 x1, 2 x2
        spec.fit_columns = vec![0, 1]; // keep intercept + x1, drop x2
        let p = 3;
        let flags: [u8; 0] = []; // no factors
        let mut kept_cols: Vec<u32> = Vec::new();
        let mut col_remap = vec![-1i32; p];
        let p_red = build_exclusion_remap(&spec, &flags, &mut kept_cols, &mut col_remap);
        assert_eq!(p_red, 2, "dropping x2 leaves intercept + x1");
        assert_eq!(kept_cols, vec![0u32, 1]);
        assert_eq!(col_remap, vec![0, 1, -1], "x2 (col 2) maps to -1");
    }

    /// Factor exclusion and `fit_columns` reduction COMPOSE by intersection:
    /// keep(col) = in_fit_columns(col) ∧ not_factor_excluded(col). Here factor0
    /// is flagged (drops its dummy col 2 + interaction col 5) AND fit_columns
    /// drops the continuous x1 (col 1), keeping only intercept + factor1's two
    /// dummies.
    #[test]
    fn build_exclusion_remap_composes_factor_and_fit_columns() {
        let mut spec = two_factor_spec();
        spec.fit_columns = vec![0, 3, 4]; // intercept + f1 dummies; drops x1
        let p = 1
            + spec.n_non_factor as usize
            + spec.n_factor_dummies as usize
            + spec.interactions.len();
        let flags = [1u8, 0]; // factor0 excluded
        let mut kept_cols: Vec<u32> = Vec::new();
        let mut col_remap = vec![-1i32; p];
        let p_red = build_exclusion_remap(&spec, &flags, &mut kept_cols, &mut col_remap);
        assert_eq!(
            p_red, 3,
            "intercept + 2 factor1 dummies survive the intersection"
        );
        assert_eq!(kept_cols, vec![0u32, 3, 4]);
        // col1 (x1) dropped by fit_columns; col2/col5 dropped by factor0 flag.
        assert_eq!(col_remap, vec![0, -1, -1, 1, 2, -1]);
    }

    // --- test_formula reduced-fit end-to-end regressions (one per estimator arm) ---
    // Shared DGP: y ~ 0.1·x1 + 0.8·x2 with corr(x1,x2)=0.7. The FULL fit recovers
    // x1's *partial* coefficient (0.1 → weak power); dropping x2 via fit_columns
    // recovers x1's *marginal* coefficient (0.1 + 0.7·0.8 = 0.66 → strong power).
    // With the trigger off, reduced == full (the bug); the assertions encode the
    // post-fix power jump. One test per arm because each refits differently.

    fn corr_two_continuous(estimator: EstimatorSpec, outcome: OutcomeKind) -> SimulationSpec {
        let mut s = minimal_spec();
        s.n_non_factor = 2;
        s.correlation = vec![1.0, 0.7, 0.7, 1.0]; // flat col-major 2×2, ρ=0.7
        s.var_types = vec![Distribution::Normal, Distribution::Normal];
        s.var_params = vec![0.0, 0.0];
        s.effect_sizes = vec![0.0, 0.1, 0.8]; // intercept, x1 (weak), x2 (strong)
        s.target_indices = vec![1]; // report x1 only
        s.estimator = estimator;
        s.outcome_kind = outcome;
        s
    }

    /// Power of the single reported target: 1 target × 1 sample size ⇒
    /// `uncorrected.len() == n_sims`, so power is the mean of the hit flags.
    fn power_single_target(spec: &SimulationSpec, n: u32, n_sims: u32, seed: u64) -> f64 {
        let r = run_batch(spec, &[n], n_sims, seed, None).unwrap();
        r.uncorrected.iter().map(|&v| v as usize).sum::<usize>() as f64 / n_sims as f64
    }

    #[test]
    fn test_formula_reduced_fit_ols_recovers_marginal_coefficient() {
        let full = corr_two_continuous(EstimatorSpec::Ols, OutcomeKind::Continuous);
        let mut reduced = corr_two_continuous(EstimatorSpec::Ols, OutcomeKind::Continuous);
        reduced.fit_columns = vec![0, 1]; // keep intercept + x1, drop x2 (col 2)

        let p_full = power_single_target(&full, 120, 1000, 2137);
        let p_red = power_single_target(&reduced, 120, 1000, 2137);

        assert!(
            p_full < 0.30,
            "full fit reports x1's weak partial power, got {p_full}"
        );
        assert!(
            p_red > 0.90,
            "reduced fit recovers x1's strong marginal power, got {p_red}"
        );
        assert!(
            p_red - p_full > 0.50,
            "reduced power must jump vs full: {p_red} vs {p_full}"
        );
    }

    #[test]
    fn test_formula_reduced_fit_glm_recovers_marginal_coefficient() {
        let full = corr_two_continuous(EstimatorSpec::Glm, OutcomeKind::Binary);
        let mut reduced = corr_two_continuous(EstimatorSpec::Glm, OutcomeKind::Binary);
        reduced.fit_columns = vec![0, 1]; // drop x2 (col 2)

        // Binary outcomes carry less information than Gaussian → larger N for a
        // clean partial-vs-marginal gap.
        let p_full = power_single_target(&full, 400, 1000, 2137);
        let p_red = power_single_target(&reduced, 400, 1000, 2137);

        assert!(
            p_full < 0.40,
            "full logit fit reports x1's weak partial power, got {p_full}"
        );
        assert!(
            p_red > 0.60,
            "reduced logit fit recovers x1's marginal power, got {p_red}"
        );
        assert!(
            p_red - p_full > 0.25,
            "reduced power must jump vs full: {p_red} vs {p_full}"
        );
    }

    #[test]
    fn test_formula_reduced_fit_lme_recovers_marginal_coefficient() {
        // Intercept-only cluster random effect on top of the shared DGP.
        let lme_cluster = || {
            Some(crate::spec::ClusterSpec {
                sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 5 },
                tau_squared: 0.25,
                slopes: vec![],
                extra_groupings: vec![],
            })
        };
        let mut full = corr_two_continuous(EstimatorSpec::Mle, OutcomeKind::Continuous);
        full.cluster = lme_cluster();
        let mut reduced = corr_two_continuous(EstimatorSpec::Mle, OutcomeKind::Continuous);
        reduced.cluster = lme_cluster();
        reduced.fit_columns = vec![0, 1]; // drop x2 (col 2)

        let p_full = power_single_target(&full, 200, 800, 2137);
        let p_red = power_single_target(&reduced, 200, 800, 2137);

        assert!(
            p_full < 0.35,
            "full LME fit reports x1's weak partial power, got {p_full}"
        );
        assert!(
            p_red > 0.80,
            "reduced LME fit recovers x1's marginal power, got {p_red}"
        );
        assert!(
            p_red - p_full > 0.40,
            "reduced power must jump vs full: {p_red} vs {p_full}"
        );
    }

    #[test]
    fn test_formula_reduced_fit_glmm_recovers_marginal_coefficient() {
        // Clustered logit (random intercept) on the shared DGP. The reduced fit
        // refits only x1 + (1 | g); x1 absorbs x2's marginal log-odds while the
        // random intercept is unchanged (Z/θ-truth stay full). Binary + GLMM
        // carry less information than the OLS twin → loose thresholds, like the
        // plain-GLM case.
        let glmm_cluster = || {
            Some(crate::spec::ClusterSpec {
                sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 8 },
                tau_squared: 0.25,
                slopes: vec![],
                extra_groupings: vec![],
            })
        };
        let mut full = corr_two_continuous(EstimatorSpec::Glm, OutcomeKind::Binary);
        full.cluster = glmm_cluster();
        let mut reduced = corr_two_continuous(EstimatorSpec::Glm, OutcomeKind::Binary);
        reduced.cluster = glmm_cluster();
        reduced.fit_columns = vec![0, 1]; // drop x2 (col 2)

        // GLMM fits are costly (joint [θ|β] BOBYQA + PIRLS); keep N·clusters
        // small. The partial/marginal gap (0.1 vs 0.66 log-odds) is wide enough
        // that 150 sims at N=120 separates them well outside MC noise.
        let p_full = power_single_target(&full, 120, 150, 2137);
        let p_red = power_single_target(&reduced, 120, 150, 2137);

        assert!(
            p_full < 0.40,
            "full GLMM fit reports x1's weak partial power, got {p_full}"
        );
        assert!(
            p_red > 0.60,
            "reduced GLMM fit recovers x1's marginal power, got {p_red}"
        );
        assert!(
            p_red - p_full > 0.25,
            "reduced power must jump vs full: {p_red} vs {p_full}"
        );
    }

    /// `n_nf` independent standard-normal predictors with `effect_sizes`
    /// (intercept first), a random intercept (τ² = `tau_squared`) and ONE random
    /// slope (variance 0.5) on generation column `slope_gen_col`, i.e. design
    /// column `slope_gen_col + 1`. The fixed-effect and random parts the
    /// reduced-fit slope tests compare.
    fn one_slope_spec(
        n_nf: u32,
        effect_sizes: Vec<f64>,
        slope_gen_col: u32,
        n_clusters: u32,
        tau_squared: f64,
    ) -> SimulationSpec {
        let k = n_nf as usize;
        let mut s = minimal_lme_spec();
        s.n_non_factor = n_nf;
        s.correlation = (0..k * k)
            .map(|i| if i % (k + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        s.var_types = vec![Distribution::Normal; k];
        s.var_params = vec![0.0; k];
        s.effect_sizes = effect_sizes;
        s.cluster = Some(crate::spec::ClusterSpec {
            sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters },
            tau_squared,
            slopes: vec![engine_contract::SlopeTerm {
                column: engine_contract::ColumnId(slope_gen_col),
                variance: 0.5,
                corr_with_intercept: 0.0,
                corr_with: vec![],
            }],
            extra_groupings: vec![],
        });
        s.cluster_slope_design_cols = vec![slope_gen_col + 1];
        s
    }

    /// A `test_formula` that drops a null predictor must still fit the random
    /// slope: `y ~ x1 + x2 + (1 + x1 | g)` with β₂ = 0 tested as `y ~ x1 + (1 + x1 | g)`
    /// has the power of the model generated without x2. Fitting the reduced
    /// model without the slope leaves the slope variance in the residual and
    /// inflates x1's power by about 0.5.
    #[test]
    fn test_formula_reduced_lmm_keeps_random_slope() {
        // `Auto` tests the slope LMM at Satterthwaite df; named `BetweenWithin`
        // takes the reduced crit-table path instead. Both must keep the slope.
        for df_method in [DfMethod::Auto, DfMethod::BetweenWithin] {
            let mut reduced = one_slope_spec(2, vec![0.0, 0.3, 0.0], 0, 20, 0.25);
            reduced.target_indices = vec![1];
            reduced.fit_columns = vec![0, 1]; // drop x2 (col 2)
            reduced.df_method = df_method;
            let mut reference = one_slope_spec(1, vec![0.0, 0.3], 0, 20, 0.25);
            reference.target_indices = vec![1];
            reference.df_method = df_method;

            let p_red = power_single_target(&reduced, 200, 600, 2137);
            let p_ref = power_single_target(&reference, 200, 600, 2137);
            assert!(
                (p_red - p_ref).abs() < 0.08,
                "{df_method:?}: reduced fit {p_red} vs the model without x2 {p_ref}"
            );
        }
    }

    /// A `test_formula` that drops a column BEFORE the slope column must move the
    /// slope with it: `y ~ x1 + x2 + x3 + (1 + x2 | g)` with β₁ = 0 tested as
    /// `y ~ x2 + x3` has the power of the model generated without x1. Leaving the
    /// slope at its full-design column puts it on x3, which drops x2's slope
    /// variance from its SE.
    #[test]
    fn test_formula_reduced_glmm_slope_on_shifted_column() {
        let glmm = |mut s: SimulationSpec| {
            s.estimator = EstimatorSpec::Glm;
            s.outcome_kind = OutcomeKind::Binary;
            s
        };
        let mut reduced = glmm(one_slope_spec(3, vec![0.0, 0.0, 0.4, 0.3], 1, 15, 0.37));
        reduced.target_indices = vec![2];
        reduced.fit_columns = vec![0, 2, 3]; // drop x1 (col 1)
        let mut reference = glmm(one_slope_spec(2, vec![0.0, 0.4, 0.3], 0, 15, 0.37));
        reference.target_indices = vec![1];

        let p_red = power_single_target(&reduced, 300, 300, 2137);
        let p_ref = power_single_target(&reference, 300, 300, 2137);
        assert!(
            (p_red - p_ref).abs() < 0.08,
            "reduced fit {p_red} vs the model without x1 {p_ref}"
        );
    }

    /// Sparse-factor exclusion refits without the factor's dummies, and that
    /// refit must keep the random slope: `y ~ x1 + f + (1 + x1 | g)` with a null
    /// 3-level factor whose two minority levels are always excluded has the
    /// power of the model generated without f.
    #[test]
    fn factor_exclusion_lmm_keeps_random_slope() {
        // Under `Auto` (Satterthwaite) and named `BetweenWithin` alike.
        for df_method in [DfMethod::Auto, DfMethod::BetweenWithin] {
            let mut excluded = one_slope_spec(1, vec![0.0, 0.3, 0.0, 0.0], 0, 20, 0.25);
            excluded.n_factor_dummies = 2;
            excluded.factor_n_levels = vec![3];
            excluded.factor_proportions = vec![0.96, 0.02, 0.02];
            excluded.factor_min_level_count = 10;
            excluded.target_indices = vec![1];
            excluded.df_method = df_method;
            let mut reference = one_slope_spec(1, vec![0.0, 0.3], 0, 20, 0.25);
            reference.target_indices = vec![1];
            reference.df_method = df_method;

            let n_sims = 600;
            let r = run_batch(&excluded, &[200], n_sims, 2137, None).unwrap();
            assert!(
                r.factor_excluded.iter().all(|&c| c == 1),
                "the minority levels (about 4 rows each) must be excluded in every sim"
            );
            let p_excl =
                r.uncorrected.iter().map(|&v| v as usize).sum::<usize>() as f64 / n_sims as f64;
            let p_ref = power_single_target(&reference, 200, n_sims, 2137);
            assert!(
                (p_excl - p_ref).abs() < 0.08,
                "{df_method:?}: exclusion refit {p_excl} vs the model without f {p_ref}"
            );
        }
    }

    /// Hand-built x_full dummy block: 6 rows, 3 dummy columns (cols 2,3,4).
    /// factor0 has 1 dummy (col 2); factor1 has 2 dummies (cols 3,4).
    ///
    /// Row encoding:
    ///   row 0: factor0=level0 (ref), factor1=level0 (ref)   → col2=0,col3=0,col4=0
    ///   row 1: factor0=level1,       factor1=level0 (ref)   → col2=1,col3=0,col4=0
    ///   row 2: factor0=level0 (ref), factor1=level1         → col2=0,col3=1,col4=0
    ///   row 3: factor0=level1,       factor1=level2         → col2=1,col3=0,col4=1
    ///   row 4: factor0=level0 (ref), factor1=level0 (ref)   → col2=0,col3=0,col4=0
    ///   row 5: factor0=level1,       factor1=level1         → col2=1,col3=1,col4=0
    ///
    /// After 6 rows (from=0, to=6):
    ///   factor0: level0(ref)=3, level1=3 → min=3
    ///   factor1: level0(ref)=3, level1=2, level2=1 → min=1
    ///
    /// With min_count=2: factor0 not flagged (min=3≥2), factor1 not flagged (min=1<2 → flagged).
    /// With min_count=4: both flagged (min=3<4 and min=1<4).
    /// With min_count=0: never flagged.
    #[test]
    fn update_factor_exclusions_counts_and_boundary() {
        let n_nf = 1usize; // one non-factor continuous col
        let dummy_base = 1 + n_nf; // = 2
        let ncols = dummy_base + 3; // intercept + x1 + col2 + col3 + col4 = 5
        let nrows = 6usize;
        let factor_n_levels: Vec<i32> = vec![2, 3];

        // Build x: intercept=1, x1=anything, then dummy cols.
        let mut x = faer::Mat::<f32>::zeros(nrows, ncols);
        for i in 0..nrows {
            x[(i, 0)] = 1.0; // intercept
        }
        // factor0 dummies (col 2): rows 1,3,5 are level1.
        x[(1, 2)] = 1.0;
        x[(3, 2)] = 1.0;
        x[(5, 2)] = 1.0;
        // factor1 dummies (cols 3,4): rows 2,5 → level1 (col3=1); row 3 → level2 (col4=1).
        x[(2, 3)] = 1.0;
        x[(5, 3)] = 1.0;
        x[(3, 4)] = 1.0;

        // factor_proportions layout: [f0_l0, f0_l1, f1_l0, f1_l1, f1_l2]
        let mut prefix_counts = vec![0u32; 2 + 3];
        let mut flags = vec![0u8; 2];

        // --- min_count = 0 → feature disabled, never flagged ---
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            0,
            nrows,
            0,
            &mut prefix_counts,
            &mut flags,
        );
        assert_eq!(flags, [0, 0], "min_count=0 must never flag any factor");
        // Counts: f0: [3, 3], f1: [3, 2, 1]
        assert_eq!(prefix_counts[0], 3, "f0 level0 count");
        assert_eq!(prefix_counts[1], 3, "f0 level1 count");
        assert_eq!(prefix_counts[2], 3, "f1 level0 count");
        assert_eq!(prefix_counts[3], 2, "f1 level1 count");
        assert_eq!(prefix_counts[4], 1, "f1 level2 count");

        // --- min_count = 2 → factor1 flagged (min=1 < 2), factor0 not (min=3 ≥ 2) ---
        prefix_counts.fill(0);
        flags.fill(0);
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            0,
            nrows,
            2,
            &mut prefix_counts,
            &mut flags,
        );
        assert_eq!(
            flags[0], 0,
            "factor0 must not be flagged at min_count=2 (min=3)"
        );
        assert_eq!(
            flags[1], 1,
            "factor1 must be flagged at min_count=2 (min=1)"
        );

        // --- min_count = 4 over first 5 rows → both factors flagged (f0 min=2, f1 min=1) ---
        prefix_counts.fill(0);
        flags.fill(0);
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            0,
            5, // first 5 rows only
            4,
            &mut prefix_counts,
            &mut flags,
        );
        // f0: level0 rows {0,2,4}=3, level1 rows {1,3}=2 → min=2 < 4 → flagged
        assert_eq!(
            flags[0], 1,
            "factor0 must be flagged at min_count=4 (min=2 in 5 rows)"
        );
        // f1: level0 rows {0,1,4}=3, level1 rows {2}=1, level2 rows {3}=1 → min=1 < 4 → flagged
        assert_eq!(
            flags[1], 1,
            "factor1 must be flagged at min_count=4 (min=1 in 5 rows)"
        );

        // Boundary: exactly 5 obs per level, min_count=5 → not flagged.
        // Build a 10-row matrix: 5 rows factor0=ref, 5 rows factor0=level1.
        let ncols2 = dummy_base + 1; // only factor0 (1 dummy)
        let factor_n_levels2: Vec<i32> = vec![2];
        let mut x2 = faer::Mat::<f32>::zeros(10, ncols2);
        for i in 0..10 {
            x2[(i, 0)] = 1.0;
            if i >= 5 {
                x2[(i, 2)] = 1.0; // level1
            }
        }
        let mut pc2 = vec![0u32; 2];
        let mut fl2 = vec![0u8; 1];
        update_factor_exclusions(
            x2.as_ref(),
            &factor_n_levels2,
            dummy_base,
            0,
            10,
            5, // min=5, counts=[5,5] → not flagged
            &mut pc2,
            &mut fl2,
        );
        assert_eq!(fl2[0], 0, "exactly min_count observations → not flagged");

        // One fewer: 4 on one side, 6 on the other, min_count=5 → flagged.
        let mut pc3 = vec![0u32; 2];
        let mut fl3 = vec![0u8; 1];
        // Adjust x2 so rows 0..4 are ref, rows 4..10 are level1 (4 ref, 6 level1).
        let mut x3 = faer::Mat::<f32>::zeros(10, ncols2);
        for i in 0..10 {
            x3[(i, 0)] = 1.0;
            if i >= 4 {
                x3[(i, 2)] = 1.0;
            }
        }
        update_factor_exclusions(
            x3.as_ref(),
            &factor_n_levels2,
            dummy_base,
            0,
            10,
            5,
            &mut pc3,
            &mut fl3,
        );
        assert_eq!(fl3[0], 1, "min=4 < min_count=5 must be flagged");
    }

    /// OLS calls update_factor_exclusions incrementally (from=last..n_usize).
    /// This test pins that two incremental calls produce identical counts and
    /// flags as one full scan over the same rows.
    #[test]
    fn update_factor_exclusions_incremental_matches_full_scan() {
        // Reuse the 6-row dummy fixture from update_factor_exclusions_counts_and_boundary.
        let n_nf = 1usize;
        let dummy_base = 1 + n_nf; // = 2
        let ncols = dummy_base + 3;
        let nrows = 6usize;
        let factor_n_levels: Vec<i32> = vec![2, 3];

        let mut x = faer::Mat::<f32>::zeros(nrows, ncols);
        for i in 0..nrows {
            x[(i, 0)] = 1.0;
        }
        x[(1, 2)] = 1.0;
        x[(3, 2)] = 1.0;
        x[(5, 2)] = 1.0;
        x[(2, 3)] = 1.0;
        x[(5, 3)] = 1.0;
        x[(3, 4)] = 1.0;

        let min_count = 2u32;

        // Full scan: from=0, to=6.
        let mut full_counts = vec![0u32; 2 + 3];
        let mut full_flags = vec![0u8; 2];
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            0,
            6,
            min_count,
            &mut full_counts,
            &mut full_flags,
        );

        // Incremental: two calls covering [0..3) then [3..6).
        let mut inc_counts = vec![0u32; 2 + 3];
        let mut inc_flags = vec![0u8; 2];
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            0,
            3,
            min_count,
            &mut inc_counts,
            &mut inc_flags,
        );
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            3,
            6,
            min_count,
            &mut inc_counts,
            &mut inc_flags,
        );

        assert_eq!(
            inc_counts, full_counts,
            "incremental counts must match full scan"
        );
        assert_eq!(
            inc_flags, full_flags,
            "incremental flags must match full scan"
        );
    }

    // -----------------------------------------------------------------------
    // Step 6.7 — OLS reduced-model tests
    // -----------------------------------------------------------------------

    /// Build an OLS spec: y ~ x1 + g, g 2-level, with the given continuous-
    /// predictor beta, factor-dummy beta, and factor proportions.
    /// Column layout: [0=intercept, 1=x1, 2=g_dummy].
    /// effect_sizes = [intercept=0, x1_beta, g_beta].
    /// target_indices = [1, 2] (test both x1 and g[2]).
    fn factor_spec(
        x1_beta: f64,
        g_beta: f64,
        proportions: Vec<f64>,
        factor_min_level_count: u32,
    ) -> SimulationSpec {
        SimulationSpec {
            n_factor_dummies: 1,
            factor_n_levels: vec![2],
            factor_proportions: proportions,
            effect_sizes: vec![0.0, x1_beta, g_beta],
            target_indices: vec![1, 2],
            // Overall-F on, so the healthy-path parity test also pins the
            // overall buffer (dfn/dfd switch to p_red under exclusion).
            report_overall: true,
            factor_min_level_count,
            ..crate::test_support::base_spec()
        }
    }

    /// A Tukey grid run with more than 13 distinct df reads a threshold curve,
    /// sparse-exclusion rebuilds at the low N included (the 0.2 level gets 3
    /// rows at N = 15). Its results depend on its own inputs only: a cold
    /// cache, a warm one, and one also holding another range's curve give the
    /// same tensors.
    ///
    /// Other tests share the process-wide cache and run in parallel, so 'cold'
    /// means just cleared, not guaranteed empty; that can only make the runs
    /// agree more easily, never fail spuriously. Run with `--test-threads=1` for
    /// a guaranteed cold start.
    #[test]
    fn tukey_grid_run_is_independent_of_the_cache() {
        let spec = SimulationSpec {
            n_factor_dummies: 2,
            factor_n_levels: vec![3],
            factor_proportions: vec![0.5, 0.3, 0.2],
            effect_sizes: vec![0.0, 0.2, 0.3, 0.6],
            target_indices: vec![2, 3],
            correction_method: CorrectionMethod::TukeyHsd,
            factor_min_level_count: 5,
            ..crate::test_support::base_spec()
        };
        let grid: Vec<u32> = (0..14).map(|i| 15 + 5 * i).collect();
        assert_ne!(
            plan_tukey_thresholds(&spec, &grid, 4, 0).unwrap(),
            TukeyThresholds::default(),
            "14 grid df must plan a curve"
        );
        let run = |g: &[u32]| run_batch(&spec, g, 200, 2137, None).unwrap();
        crate::critvals::clear_tukey_cache();
        let cold = run(&grid);
        let warm = run(&grid);
        run(&(0..14).map(|i| 30 + 7 * i).collect::<Vec<u32>>());
        let after_other = run(&grid);
        assert!(cold.factor_excluded.contains(&1), "no rebuild exercised");
        assert!(cold.corrected.contains(&1), "no Tukey rejection");
        for r in [&warm, &after_other] {
            assert_eq!(cold.corrected, r.corrected);
            assert_eq!(cold.uncorrected, r.uncorrected);
            assert_eq!(cold.factor_excluded, r.factor_excluded);
        }
    }

    /// Sparse-excluded factor: proportions [0.95, 0.05] at N=40 → minority level
    /// gets ~2 rows (< 5) → excluded in every sim. Target index 1 (g[2]) is the
    /// factor dummy target; it must never be significant and factor_excluded must
    /// be 1. Target index 0 (x1) is the continuous predictor; it can still pass.
    #[test]
    fn sparse_factor_is_excluded_and_targets_report_zero() {
        let spec = factor_spec(0.5, 0.8, vec![0.95, 0.05], 5);
        let n_sims = 200u32;
        let result = run_batch(&spec, &[40], n_sims, 42, None).unwrap();

        // Factor excluded in all sims (code 1 = sparse exclusion).
        assert!(
            result.factor_excluded.iter().all(|&c| c == 1),
            "all sims must have factor_excluded=1 at N=40 with proportions [0.95,0.05]"
        );
        // Every sim converged (reduced model drops the dummy and fits fine).
        assert!(
            result.converged.iter().all(|&c| c == 1),
            "all sims must converge on the reduced model"
        );
        // g[2] target (slot 1) never significant; x1 (slot 0) often significant.
        let mut x1_hits = 0usize;
        for sim in 0..n_sims as usize {
            assert_eq!(
                result.uncorrected[sim * 2 + 1],
                0,
                "sim {sim}: excluded g[2] target must never be significant"
            );
            x1_hits += result.uncorrected[sim * 2] as usize;
        }
        assert!(
            x1_hits > 0,
            "x1 (beta=0.5) at N=40 must achieve some power across {n_sims} sims"
        );
    }

    /// Healthy factor: proportions [0.5, 0.5] at N=40 → counts [20, 20] — no
    /// exclusion. The BatchResult must be bit-identical to the same spec with
    /// factor_min_level_count=0 (hot path untouched — verifies the healthy path
    /// is bit-for-bit identical after the exclusion branch was added).
    #[test]
    fn healthy_factor_is_never_excluded_and_results_are_unchanged() {
        let n_sims = 100u32;
        let seed = 99u64;
        let sample_sizes = &[40u32];
        // Run with min_level_count active (but proportions guarantee no exclusion).
        let spec_with_guard = factor_spec(0.5, 0.8, vec![0.5, 0.5], 5);
        // Run with min_level_count disabled (classic hot path, no exclusion logic).
        let spec_no_guard = factor_spec(0.5, 0.8, vec![0.5, 0.5], 0);

        let r_guard = run_batch(&spec_with_guard, sample_sizes, n_sims, seed, None).unwrap();
        let r_no = run_batch(&spec_no_guard, sample_sizes, n_sims, seed, None).unwrap();

        // factor_excluded must be all 0 — neither run excluded the factor.
        assert!(
            r_guard.factor_excluded.iter().all(|&c| c == 0),
            "healthy factor must never produce exclusion code 1"
        );
        // Both runs must be bit-identical on the significance buffers.
        assert_eq!(
            r_guard.uncorrected, r_no.uncorrected,
            "healthy path: uncorrected must be bit-identical with/without guard"
        );
        assert_eq!(
            r_guard.corrected, r_no.corrected,
            "healthy path: corrected must be bit-identical with/without guard"
        );
        assert_eq!(
            r_guard.converged, r_no.converged,
            "healthy path: converged must be bit-identical with/without guard"
        );
        assert_eq!(
            r_guard.overall, r_no.overall,
            "healthy path: overall-F must be bit-identical with/without guard"
        );
    }

    /// Grid test: proportions [0.9, 0.1] at N=20 (count 2 < 5 → excluded) and
    /// N=100 (count 10 ≥ 5 → included). Exclusion codes must reflect per-N
    /// behaviour; at N=100 the g[2] target achieves some power.
    #[test]
    fn exclusion_is_per_n_on_a_grid() {
        let spec = factor_spec(0.3, 0.8, vec![0.9, 0.1], 5);
        let n_sims = 200u32;
        // sample_sizes stride = 2: [n_idx=0 → N=20, n_idx=1 → N=100].
        let result = run_batch(&spec, &[20, 100], n_sims, 42, None).unwrap();

        // n_factors=1, n_sample_sizes=2 → factor_excluded layout:
        // (n_sims × n_sample_sizes × n_factors) sim-major.
        // factor_excl_stride = n_sample_sizes * n_factors = 2.
        let mut all_excluded_at_n20 = true;
        let mut all_included_at_n100 = true;
        for sim in 0..n_sims as usize {
            // sim-major: factor_excluded[sim*2 + n_idx].
            if result.factor_excluded[sim * 2] != 1 {
                all_excluded_at_n20 = false;
            }
            if result.factor_excluded[sim * 2 + 1] != 0 {
                all_included_at_n100 = false;
            }
        }
        assert!(
            all_excluded_at_n20,
            "N=20 with proportions [0.9,0.1]: factor must be excluded in all sims"
        );
        assert!(
            all_included_at_n100,
            "N=100 with proportions [0.9,0.1]: factor must be included in all sims"
        );

        // At N=100 the factor is included: g[2] with beta=0.8 must have some hits.
        // main_row = 2 (2 targets), layout: uncorrected[sim * 2*n_samples + n_idx*2 + target].
        // n_sample_sizes=2, n_targets=2 → sim_main_stride=4.
        // slot for (n_idx=1, target=1) = n_idx*2+1 = 3 within the sim row.
        let mut g_hits_n100 = 0usize;
        for sim in 0..n_sims as usize {
            g_hits_n100 += result.uncorrected[sim * 4 + 3] as usize;
        }
        assert!(
            g_hits_n100 > 0,
            "g[2] target at N=100 with beta=0.8 must achieve nonzero power ({g_hits_n100} hits)"
        );
    }

    /// A factor where every row is at the reference level (all dummies zero)
    /// has a non-reference count of 0, which is below any min_count > 0.
    /// The reference-level count lands in slot 0; flag == 1.
    #[test]
    fn update_factor_exclusions_flags_factor_with_absent_level() {
        let n_nf = 0usize;
        let dummy_base = 1 + n_nf; // = 1
        let ncols = dummy_base + 1; // intercept + 1 dummy
        let nrows = 5usize;
        let factor_n_levels: Vec<i32> = vec![2];

        // All rows at reference (dummy stays 0).
        let mut x = faer::Mat::<f32>::zeros(nrows, ncols);
        for i in 0..nrows {
            x[(i, 0)] = 1.0;
        }

        let mut counts = vec![0u32; 2];
        let mut flags = vec![0u8; 1];
        update_factor_exclusions(
            x.as_ref(),
            &factor_n_levels,
            dummy_base,
            0,
            nrows,
            1,
            &mut counts,
            &mut flags,
        );

        // All 5 rows counted in the reference slot; non-reference slot = 0.
        assert_eq!(counts[0], 5, "reference slot must hold all rows");
        assert_eq!(counts[1], 0, "non-reference level is absent");
        assert_eq!(
            flags[0], 1,
            "absent non-reference level must flag the factor"
        );
    }

    /// 3-level factor with proportions [0.90, 0.05, 0.05] at N=40: both minority
    /// levels get floor(0.05·40)=2 rows, which is below factor_min_level_count=5,
    /// so the factor is excluded in every sim. All 3 pairwise posthoc contrasts
    /// must be zero in every sim (se_sq guard at posthoc.rs:97 zeros dropped
    /// columns); the continuous x1 predictor must still achieve hits (sanity that
    /// the reduced fit ran).
    ///
    /// Column layout (p=4): [0=intercept, 1=x1, 2=f_dummy0, 3=f_dummy1].
    /// posthoc target_indices=[2,3] are the dummy column positions; the C(3,2)=3
    /// contrasts land at posthoc_unc[sim*3..sim*3+3] (1 sample size, 3 contrasts).
    #[test]
    fn excluded_factor_posthoc_contrasts_report_zero() {
        // proportions: [ref=0.90, level1=0.05, level2=0.05]
        // At N=40: level1 count = floor(0.05·40) = 2 < 5 → excluded every sim.
        let spec = SimulationSpec {
            n_factor_dummies: 2,
            factor_n_levels: vec![3],
            factor_proportions: vec![0.90, 0.05, 0.05],
            effect_sizes: vec![0.0, 0.5, 0.3, 0.3],
            posthoc: vec![crate::spec::PosthocSpec {
                factor_index: 0,
                target_indices: vec![2, 3], // dummy column indices for the 3-level factor
            }],
            factor_min_level_count: 5,
            // target_indices stays [1]: x1 only, as a sanity check
            ..crate::test_support::base_spec()
        };

        let n_sims = 150u32;
        let result = run_batch(&spec, &[40], n_sims, 42, None)
            .expect("excluded-factor posthoc spec must not error");

        // Every sim must converge (reduced model drops both dummies and fits fine).
        assert!(
            result.converged.iter().all(|&c| c == 1),
            "all sims must converge on the reduced model"
        );

        // Factor excluded in all sims (code 1 = sparse exclusion).
        assert!(
            result.factor_excluded.iter().all(|&c| c == 1),
            "all sims must have factor_excluded=1 at N=40 with proportions [0.90,0.05,0.05]"
        );

        // All posthoc contrasts must be zero across every sim.
        // Layout: posthoc_unc[sim * 3 + contrast_idx] (1 sample size, 3 contrasts).
        assert_eq!(
            result.shape.posthoc_blocks.len(),
            1,
            "must have exactly one posthoc block"
        );
        assert_eq!(
            result.shape.posthoc_blocks[0].n_contrasts, 3,
            "3-level factor produces C(3,2)=3 pairwise contrasts"
        );
        assert_eq!(
            result.posthoc_unc.len(),
            n_sims as usize * 3,
            "posthoc_unc must be n_sims * 3 bytes"
        );
        assert!(
            result.posthoc_unc.iter().all(|&b| b == 0),
            "all posthoc contrasts must be zero when factor is excluded in every sim"
        );
        assert!(
            result.posthoc_cor.iter().all(|&b| b == 0),
            "corrected posthoc contrasts must also be zero"
        );

        // x1 (target slot 0) must achieve some hits — sanity that reduced fit ran.
        let x1_hits: usize = result.uncorrected.iter().map(|&b| b as usize).sum();
        assert!(
            x1_hits > 0,
            "x1 (beta=0.5) at N=40 must achieve some power across {n_sims} sims"
        );
    }

    // -----------------------------------------------------------------------
    // Step 7.3 — GLM reduced-model + separation-fallback tests
    // -----------------------------------------------------------------------

    /// Build a logit spec: y ~ x1 + g (binary outcome), g 2-level, with the
    /// given continuous-predictor beta, factor-dummy beta, factor proportions,
    /// and min_level_count. Column layout: [0=intercept, 1=x1, 2=g_dummy].
    fn logit_factor_spec(
        x1_beta: f64,
        g_beta: f64,
        intercept: f64,
        proportions: Vec<f64>,
        factor_min_level_count: u32,
    ) -> SimulationSpec {
        SimulationSpec {
            n_factor_dummies: 1,
            factor_n_levels: vec![2],
            factor_proportions: proportions,
            // intercept is effect_sizes[0] (column 0 = 1.0 for all rows);
            // also stored in spec.intercept for display / LRT reference.
            effect_sizes: vec![intercept, x1_beta, g_beta],
            target_indices: vec![1, 2],
            outcome_kind: OutcomeKind::Binary,
            estimator: EstimatorSpec::Glm,
            intercept,
            factor_min_level_count,
            ..crate::test_support::base_spec()
        }
    }

    /// GLM sparse-factor exclusion: logit y ~ x1 + g, g 2-level with
    /// proportions [0.95, 0.05] at N=60 → minority count ≈ 3 < 5 → excluded
    /// in every sim. The GLM arm must fit the reduced model (drop g_dummy),
    /// so: all sims converge, g[2] target power = 0, x1 has nonzero power.
    #[test]
    fn glm_sparse_factor_excluded_like_ols() {
        // intercept = logit(0.3) gives a reasonable baseline probability.
        let p = 0.3_f64;
        let intercept = (p / (1.0 - p)).ln();
        // proportions [0.95, 0.05]: at N=60, minority count ≈ 3 < 5 → excluded every sim.
        let spec = logit_factor_spec(0.5, 2.0, intercept, vec![0.95, 0.05], 5);
        let n_sims = 200u32;
        let result = run_batch(&spec, &[60], n_sims, 42, None).unwrap();

        // Factor excluded in all sims (code 1 = sparse exclusion).
        assert!(
            result.factor_excluded.iter().all(|&c| c == 1),
            "all sims must have factor_excluded=1 at N=60 with GLM proportions [0.95,0.05]"
        );
        // Every sim must converge (reduced model drops the dummy and fits fine).
        assert!(
            result.converged.iter().all(|&c| c == 1),
            "all GLM sims must converge on the sparse-reduced model"
        );
        // g[2] target (slot 1) never significant; x1 (slot 0) often significant.
        // Layout: uncorrected[sim * n_sample_sizes * n_targets + n_idx * n_targets + target_slot]
        // = uncorrected[sim * 2 + target_slot] (1 sample size, 2 targets).
        let mut x1_hits = 0usize;
        for sim in 0..n_sims as usize {
            assert_eq!(
                result.uncorrected[sim * 2 + 1],
                0,
                "sim {sim}: excluded g[2] target must never be significant in GLM"
            );
            x1_hits += result.uncorrected[sim * 2] as usize;
        }
        assert!(
            x1_hits > 0,
            "x1 (beta=0.5) at N=60 must achieve some GLM power across {n_sims} sims"
        );
    }

    /// GLM separation fallback: factor [0.3, 0.7] at N=100 → majority count=30,
    /// minority count=70 (neither is sparse-excluded with min_count=5). Extreme
    /// baseline p≈0.02 + huge factor effect (β_g=100) → minority cell is all-1
    /// → near-perfect separation (majority is nearly all-0, so ~55% of sims have
    /// exact separation) → IRLS hits BETA_CAP (|β|>30) in many sims.
    /// Fallback sets code 2 for those sims, rescuing convergence.
    ///
    /// Parameters chosen to guarantee ≥5% code-2 rate: P(exact separation per sim)
    /// ≈ P(all 30 majority rows are y=0) = 0.98^30 ≈ 0.55; even imperfect-separation
    /// sims often hit BETA_CAP as β_g grows past 30 before deviance stabilises.
    ///
    /// Asserts: (a) some sims carry code 2; (b) convergence count with
    /// min_count=5 (fallback active) is HIGHER than min_count=0 (no fallback);
    /// (c) sims with code 2 still report x1 significance hits (reduced model ran).
    #[test]
    fn glm_separation_fallback_rescues_sims() {
        // logit(0.02) ≈ -3.892 — extreme baseline, majority cell nearly all-0.
        // β_g = 100: minority P(y=1) ≈ 1.0 → all-1 minority cell in almost every sim.
        // proportions [0.3, 0.7]: majority count=30 ≥ 5, minority count=70 ≥ 5 → neither excluded.
        let p_base = 0.02_f64;
        let intercept = (p_base / (1.0 - p_base)).ln();
        let n_sims = 400u32;
        let seed = 2137u64;
        let sample_sizes = &[100u32];

        // min_count=5: separation fallback active (feature enabled).
        let spec_fallback = logit_factor_spec(0.3, 100.0, intercept, vec![0.3, 0.7], 5);
        // min_count=0: no fallback (today's behaviour — feature disabled).
        let spec_no_fallback = logit_factor_spec(0.3, 100.0, intercept, vec![0.3, 0.7], 0);

        let r_fallback = run_batch(&spec_fallback, sample_sizes, n_sims, seed, None).unwrap();
        let r_no_fallback = run_batch(&spec_no_fallback, sample_sizes, n_sims, seed, None).unwrap();

        // (a) Some sims must have code 2 (separation fallback fired).
        let code2_count = r_fallback
            .factor_excluded
            .iter()
            .filter(|&&c| c == 2)
            .count();
        assert!(
            code2_count > (n_sims as usize / 20), // ≥ 5 % of sims
            "separation fallback must fire in at least 5% of sims; got {code2_count}/{n_sims}"
        );

        // (b) Fallback rescues convergence: more converged sims with fallback than without.
        let conv_fallback: usize = r_fallback.converged.iter().map(|&c| c as usize).sum();
        let conv_no_fallback: usize = r_no_fallback.converged.iter().map(|&c| c as usize).sum();
        assert!(
            conv_fallback > conv_no_fallback,
            "fallback must rescue more sims: fallback={conv_fallback} no_fallback={conv_no_fallback}"
        );

        // (c) Among code-2 sims, x1 should still achieve significance hits
        // (the reduced model — without the factor — ran and detected x1 effect).
        // Layout: uncorrected[sim * n_targets + target_slot], n_targets=2 (x1 at slot 0).
        let mut x1_hits_in_code2 = 0usize;
        for sim in 0..n_sims as usize {
            if r_fallback.factor_excluded[sim] == 2 {
                x1_hits_in_code2 += r_fallback.uncorrected[sim * 2] as usize;
            }
        }
        assert!(
            x1_hits_in_code2 > 0,
            "x1 must achieve some hits among {code2_count} code-2 sims (reduced model ran)"
        );
    }

    /// A GLM fit whose last IRLS solve cannot separate a column (glmm reports
    /// it converged, with `se_unavailable` and every t² NaN) is not a usable
    /// fit: it counts as non-converged and sends the draw to the separation
    /// fallback, as a rank-deficient fit always did.
    ///
    /// Poisson y ~ x1 + A * B at N=26. Fixed allocation gives A's level 2 a
    /// single row, the last one, in the B[2] cell, so A[2]:B[2] repeats the
    /// one-row indicator A[2]: the full design is rank deficient in every sim.
    /// A rare level's row landing last is what a small grid point does to it;
    /// on that shape glmm's QR breaks down at the duplicate in about half the
    /// draws. With `factor_min_level_count = 1` the one-row level is kept and
    /// the fallback is armed, so it must drop A (smallest level count) in
    /// every sim; with 0 there is no fallback and no sim may count as converged.
    #[test]
    fn glm_rank_deficient_fit_without_ses_takes_the_separation_fallback() {
        // Column layout (p = 5): [0=intercept, 1=x1, 2=A[2], 3=B[2], 4=A[2]:B[2]].
        let intercept = 0.3;
        let spec = SimulationSpec {
            n_factor_dummies: 2,
            factor_n_levels: vec![2, 2],
            factor_proportions: vec![0.98, 0.02, 0.4, 0.6],
            effect_sizes: vec![intercept, 0.5, 0.0, 0.3, 0.0],
            target_indices: vec![1, 3],
            interactions: vec![vec![2, 3]],
            outcome_kind: OutcomeKind::Count,
            estimator: EstimatorSpec::Glm,
            intercept,
            factor_min_level_count: 1,
            ..crate::test_support::base_spec()
        };
        let n = 26usize;

        // Premise: one A[2] row, the last, and the interaction repeats it.
        let mut ws = SimWorkspace::new(n, 5, 1, 2, None);
        generate_sim_data(&spec, 0, 2137, &mut ws).unwrap();
        let a: Vec<f32> = (0..n).map(|i| ws.x_full[(i, 2)]).collect();
        let ab: Vec<f32> = (0..n).map(|i| ws.x_full[(i, 4)]).collect();
        assert_eq!(
            a.iter().position(|&v| v == 1.0),
            Some(n - 1),
            "A[2] on the last row"
        );
        assert_eq!(a.iter().filter(|&&v| v == 1.0).count(), 1, "one A[2] row");
        assert_eq!(ab, a, "A[2]:B[2] repeats A[2]");

        let n_sims = 200u32;
        let r = run_batch(&spec, &[n as u32], n_sims, 2137, None).unwrap();
        // factor_excluded layout: sim * n_factors + f (one sample size).
        for sim in 0..n_sims as usize {
            assert_eq!(
                r.factor_excluded[sim * 2],
                2,
                "sim {sim}: the rank-deficient full fit must go to the fallback"
            );
            assert_eq!(
                r.converged[sim], 1,
                "sim {sim}: the fallback refit converges"
            );
        }

        let no_fallback = SimulationSpec {
            factor_min_level_count: 0,
            ..spec
        };
        let r0 = run_batch(&no_fallback, &[n as u32], n_sims, 2137, None).unwrap();
        assert!(
            r0.converged.iter().all(|&c| c == 0),
            "a rank-deficient fit without SEs must not count as converged"
        );

        // The debug fit of the same draws classifies them the same way.
        for sim in 0..50u64 {
            let r = refit_draw(&no_fallback, sim, n, 2137);
            assert!(
                !r.converged,
                "sim {sim}: debug fit must not report converged"
            );
        }
    }

    // -----------------------------------------------------------------------
    // df-correctness tests for the overall crit under sparse-factor exclusion
    // -----------------------------------------------------------------------

    /// Build a 5-level OLS factor spec: y ~ x1 + g(5 levels), x1 β=0 (null),
    /// factor always excluded. Column layout (p=6):
    /// [0=intercept, 1=x1, 2=g_dummy0, 3=g_dummy1, 4=g_dummy2, 5=g_dummy3].
    /// `factor_min_level_count` typically = 5.
    fn factor_5level_spec(
        x1_beta: f64,
        proportions: Vec<f64>,
        factor_min_level_count: u32,
    ) -> SimulationSpec {
        // 5-level factor → 4 dummies; effect_sizes len = 1 + 1 + 4 = 6.
        let n_dummies = 4u32;
        let mut effect_sizes = vec![0.0; 1 + 1 + n_dummies as usize];
        effect_sizes[1] = x1_beta; // x1
        SimulationSpec {
            n_factor_dummies: n_dummies,
            factor_n_levels: vec![5],
            factor_proportions: proportions,
            effect_sizes,
            report_overall: true,
            factor_min_level_count,
            // target_indices stays [1]: x1 only (null β=0 for the FPR test)
            ..crate::test_support::base_spec()
        }
    }

    /// Build a 5-level GLM (logit) factor spec: y ~ x1 + g(5 levels), x1 β=0
    /// (null), factor always excluded. intercept fixes baseline probability.
    fn logit_5level_spec(
        x1_beta: f64,
        intercept: f64,
        proportions: Vec<f64>,
        factor_min_level_count: u32,
    ) -> SimulationSpec {
        let n_dummies = 4u32;
        let mut effect_sizes = vec![0.0; 1 + 1 + n_dummies as usize];
        effect_sizes[0] = intercept;
        effect_sizes[1] = x1_beta;
        SimulationSpec {
            n_factor_dummies: n_dummies,
            factor_n_levels: vec![5],
            factor_proportions: proportions,
            effect_sizes,
            outcome_kind: OutcomeKind::Binary,
            estimator: EstimatorSpec::Glm,
            intercept,
            report_overall: true,
            factor_min_level_count,
            // target_indices stays [1]: x1 only (null for the FPR test)
            ..crate::test_support::base_spec()
        }
    }

    /// GLM (logit) overall LRT under exclusion uses reduced dfs, not full-P dfs.
    ///
    /// 5-level factor (4 dummies) → df gap: bug crit = χ²(5)=11.07 → FPR ≈ 0.001;
    /// correct crit = χ²(1)=3.84 → FPR ≈ 0.05.
    /// Factor always excluded (proportions [0.92, 0.02, 0.02, 0.02, 0.02], N=60,
    /// min_count=5) → reduced model = intercept + x1, x1 β=0 → null FPR ≈ 0.05.
    #[test]
    fn glm_overall_under_exclusion_uses_reduced_df() {
        // Baseline probability 0.5 (intercept=0) — well-behaved logit, no separation risk.
        let spec = logit_5level_spec(0.0, 0.0, vec![0.92, 0.02, 0.02, 0.02, 0.02], 5);
        let n_sims = 400u32;
        let result = run_batch(&spec, &[60], n_sims, 2137, None).unwrap();

        // Sanity: factor excluded in every sim.
        assert!(
            result.factor_excluded.iter().all(|&c| c == 1),
            "factor must be excluded in all sims for the df-correctness test to be valid"
        );

        // overall layout: n_sims × n_sample_sizes = n_sims × 1 (sim-major).
        let hits: usize = result.overall.iter().map(|&b| b as usize).sum();
        let fpr = hits as f64 / n_sims as f64;
        assert!(
            (0.02..=0.10).contains(&fpr),
            "GLM overall null FPR under exclusion must be near α=0.05, got {fpr:.4} ({hits}/{n_sims})"
        );
    }

    // -----------------------------------------------------------------------
    // Step 8.2 — LME (Mle) reduced-model exclusion test
    // -----------------------------------------------------------------------

    /// Build a clustered LME spec with one continuous predictor (x1, col 1) and
    /// a 2-level within-cluster factor (g, col 2). Column layout (p=3):
    ///   col 0: intercept
    ///   col 1: x1 (continuous, β=x1_beta)
    ///   col 2: g dummy (2-level factor, β=g_beta)
    /// Cluster: FixedClusters { n_clusters: 5 }, τ²=0.25.
    /// effect_sizes = [0.0, x1_beta, g_beta].
    /// target_indices = [1, 2] (both x1 and g[2]).
    fn lme_factor_spec(
        x1_beta: f64,
        g_beta: f64,
        proportions: Vec<f64>,
        factor_min_level_count: u32,
    ) -> SimulationSpec {
        SimulationSpec {
            n_factor_dummies: 1,
            factor_n_levels: vec![2],
            factor_proportions: proportions,
            effect_sizes: vec![0.0, x1_beta, g_beta],
            target_indices: vec![1, 2],
            estimator: EstimatorSpec::Mle,
            cluster: Some(crate::spec::ClusterSpec {
                sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 5 },
                tau_squared: 0.25,
                slopes: vec![],
                extra_groupings: vec![],
            }),
            factor_min_level_count,
            ..crate::test_support::base_spec()
        }
    }

    /// LME sparse-factor exclusion: clustered LME y ~ x1 + g, g 2-level with
    /// proportions [0.95, 0.05] at N=60 → minority count ≈ 3 < 5 → excluded in
    /// every sim. Asserts:
    ///   (a) all sims have factor_excluded=1 (sparse-exclusion code)
    ///   (b) g[2] target (slot 1) unc power == 0 in every sim
    ///   (c) x1 (slot 0) achieves nonzero power (reduced model ran and converged)
    ///   (d) convergence count with min_count=5 (reduced fit) is ≥ convergence
    ///       count with min_count=0 (full fit with sparse factor included) — the
    ///       reduced model is at least as stable as the full model
    #[test]
    fn lme_sparse_factor_excluded_and_x1_converges() {
        // proportions [0.95, 0.05]: at N=60, minority count ≈ 3 < 5 → excluded every sim.
        let n_sims = 200u32;
        let seed = 42u64;
        let sample_sizes = &[60u32];

        let spec_min5 = lme_factor_spec(0.5, 1.5, vec![0.95, 0.05], 5);
        // min_count=0: full design (g included even when sparse) — today's baseline.
        let spec_min0 = lme_factor_spec(0.5, 1.5, vec![0.95, 0.05], 0);

        let r_min5 = run_batch(&spec_min5, sample_sizes, n_sims, seed, None).unwrap();
        let r_min0 = run_batch(&spec_min0, sample_sizes, n_sims, seed, None).unwrap();

        // (a) Factor excluded in all sims (code 1 = sparse exclusion).
        assert!(
            r_min5.factor_excluded.iter().all(|&c| c == 1),
            "all sims must have factor_excluded=1 at N=60 with LME proportions [0.95,0.05]"
        );

        // (b) g[2] target (slot 1) never significant when excluded.
        // Layout: uncorrected[sim * n_sample_sizes * n_targets + n_idx * n_targets + slot]
        // = uncorrected[sim * 2 + slot] (1 sample size, 2 targets).
        for sim in 0..n_sims as usize {
            assert_eq!(
                r_min5.uncorrected[sim * 2 + 1],
                0,
                "sim {sim}: excluded g[2] target must never be significant in LME"
            );
        }

        // (c) x1 achieves some power (reduced model ran and was fit correctly).
        let x1_hits: usize = (0..n_sims as usize)
            .map(|sim| r_min5.uncorrected[sim * 2] as usize)
            .sum();
        assert!(
            x1_hits > 0,
            "x1 (beta=0.5) at N=60 must achieve some LME power across {n_sims} sims ({x1_hits} hits)"
        );

        // (d) Reduced model converges at least as often as the full model (sparse
        // factor harms LME convergence; removing it can only help or be neutral).
        let conv_min5: usize = r_min5.converged.iter().map(|&c| c as usize).sum();
        let conv_min0: usize = r_min0.converged.iter().map(|&c| c as usize).sum();
        assert!(
            conv_min5 >= conv_min0,
            "reduced LME model must converge at least as often as full model: \
             min5={conv_min5} min0={conv_min0}"
        );
    }

    /// Regression test: LME joint Wald crit uses k_red df under sparse-factor
    /// exclusion, not the full-k df from the precomputed table.
    ///
    /// **Bug being pinned:** before the fix, `joint_crit` was always
    /// `crit.joint_t_crit_sq[n_idx]` = χ²(0.95, 2) = 5.991, even when the factor
    /// was excluded and the joint test ran over k_red=1 targets.
    ///
    /// **Test design — exact per-sim identity:** with k_red=1 the joint Wald
    /// collapses to x1's marginal Wald z² (see
    /// `joint_wald_collapses_to_wald_z_sq_when_k_eq_1`), and χ²(0.95, 1) equals
    /// the marginal z² crit (3.841). So under the fix, `joint_unc[sim]` must
    /// EQUAL x1's `uncorrected[sim]` bit-for-bit. Under the bug the joint gate
    /// was 5.991 — equality breaks for every sim whose z² lands in
    /// (3.841, 5.991). x1_beta=0.26 puts the z² distribution astride that
    /// window (~50% marginal power), so many sims fall in the gap.
    /// Verified to FAIL against the pre-fix code (full-k crit) on 2026-06-05.
    #[test]
    fn lme_joint_wald_crit_reduced_df_under_exclusion() {
        let n_sims = 400u32;
        let seed = 137u64;

        // y ~ x1 + g, g excluded every sim (sparse [0.95,0.05], min=5) → k_red=1.
        let spec = lme_factor_spec(0.26, 0.0, vec![0.95, 0.05], 5);
        let result = run_batch(&spec, &[60], n_sims, seed, None).unwrap();

        assert!(
            result.factor_excluded.iter().all(|&c| c == 1),
            "all sims must have factor_excluded=1"
        );

        // main_row = 2 targets (x1 slot 0, g[2] slot 1); one sample size.
        let mut joint_hits = 0usize;
        for sim in 0..n_sims as usize {
            let x1_sig = result.uncorrected[sim * 2];
            let joint_sig = result.joint_unc[sim];
            assert_eq!(
                joint_sig, x1_sig,
                "sim {sim}: k_red=1 joint Wald must collapse to x1's marginal \
                 verdict (same z², same 3.841 crit) — mismatch means the joint \
                 gate is still the full-k crit"
            );
            joint_hits += joint_sig as usize;
        }
        // Non-degenerate: the z² distribution must straddle the crit, otherwise
        // the equality assertion could never catch a wrong (higher) gate.
        assert!(
            joint_hits > 0 && joint_hits < n_sims as usize,
            "x1_beta=0.26 must give intermediate joint power, got {joint_hits}/{n_sims}"
        );
    }

    /// Regression test: the OLS marginal t² crit uses the reduced-model df
    /// under sparse-factor exclusion, not the full-model df from the
    /// precomputed table.
    ///
    /// **Test design — exact per-sim identity:** with the factor always
    /// excluded, the reduced model is intercept + x1 (p_red = 2), so the
    /// overall F tests the single slope: F = t², and its crit F(0.95; 1, N−2)
    /// equals the marginal t² crit at df = N−2. Both gates read the same
    /// reduced (N, p_red) table, so `uncorrected[sim]` must equal
    /// `overall[sim]` bit-for-bit. With a full-df marginal read the gates
    /// differ — t²crit(df = N−P = 6) ≈ 5.987 vs F(1, 10) ≈ 4.965 at N=12 —
    /// and every sim whose t² lands in that gap breaks the equality. The same
    /// equality guards the overall F side: a full-P overall crit F(5, N−6)
    /// would break it just the same.
    /// x1_beta=0.65 puts the t² distribution astride the window (~50% power).
    /// Verified to FAIL against the full-df marginal read on 2026-06-05.
    #[test]
    fn ols_marginal_crit_reduced_df_under_exclusion() {
        let n_sims = 400u32;
        // y ~ x1 + g(5 levels, [0.92, 4×0.02]) at N=12 → every rare level gets
        // < 5 rows → excluded every sim; reduced model = intercept + x1.
        let spec = factor_5level_spec(0.65, vec![0.92, 0.02, 0.02, 0.02, 0.02], 5);
        let result = run_batch(&spec, &[12], n_sims, 4242, None).unwrap();

        assert!(
            result.factor_excluded.iter().all(|&c| c == 1),
            "factor must be excluded in all sims"
        );

        // main_row = 1 target (x1), one sample size → unc and overall both
        // index by sim directly.
        let mut hits = 0usize;
        for sim in 0..n_sims as usize {
            assert_eq!(
                result.uncorrected[sim], result.overall[sim],
                "sim {sim}: with p_red=2 the marginal t² IS the overall F and \
                 t²crit(N−2) == F(1, N−2) — a mismatch means the marginal gate \
                 still reads the full-model df"
            );
            hits += result.uncorrected[sim] as usize;
        }
        // Non-degenerate: t² must straddle the crit, otherwise the equality
        // could never catch a wrong (higher) marginal gate.
        assert!(
            hits > 0 && hits < n_sims as usize,
            "x1_beta=0.65 at N=12 must give intermediate power, got {hits}/{n_sims}"
        );
    }

    /// The reduced-model table comes from the same constructor as the full
    /// one; pin its values at (N=12, p_red=2). The marginal t² crit is
    /// t²(0.975; 10 df) ≈ 4.9646027, which equals the overall crit
    /// F(0.95; 1, 10) by the t²(ν) = F(1, ν) identity — the t and F inverse
    /// routines are independent, so agreement is a real cross-check, not an
    /// echo. The GLM overall crit at p_red=2 is χ²(0.95; 1) ≈ 3.8414588.
    #[test]
    fn reduced_crit_table_matches_known_quantiles() {
        let spec = factor_5level_spec(0.0, vec![0.92, 0.02, 0.02, 0.02, 0.02], 5);
        let (red, _, posthoc_rows) = build_crit_tables(&spec, &[12], 2, 1).unwrap();
        let unc = red.t_crit_sq_uncorrected[0][0];
        assert!(
            (unc - 4.964_602_7).abs() < 1e-5,
            "t² crit at df=10: got {unc}"
        );
        assert!(
            (red.overall_crit[0] - unc).abs() < 1e-7,
            "t²(ν) = F(1, ν) identity: t²={unc} F={}",
            red.overall_crit[0]
        );
        // No posthoc blocks → one (empty) per-N row for the single-N build.
        assert_eq!(posthoc_rows.len(), 1);
        assert!(posthoc_rows[0].is_empty());

        let glm = logit_5level_spec(0.0, 0.0, vec![0.92, 0.02, 0.02, 0.02, 0.02], 5);
        let (red_glm, _, _) = build_crit_tables(&glm, &[60], 2, 1).unwrap();
        assert!(
            (red_glm.overall_crit[0] - 3.841_458_8).abs() < 1e-6,
            "χ² crit at df=1: got {}",
            red_glm.overall_crit[0]
        );
    }

    // -----------------------------------------------------------------------
    // M2: the general lmm dispatch path (crossed + nested random intercepts).
    // -----------------------------------------------------------------------

    fn crossed_nested_mle_spec() -> SimulationSpec {
        use crate::spec::{ClusterSizing, ClusterSpec};
        use engine_contract::{GroupingRelation, GroupingSpec};
        // 6 subjects × 4 items + 2 children/subject; atom 48.
        let mut spec = minimal_lme_spec();
        let mut cluster =
            ClusterSpec::intercept_only(ClusterSizing::FixedClusters { n_clusters: 6 }, 0.20);
        cluster.extra_groupings = vec![
            GroupingSpec {
                relation: GroupingRelation::Crossed { n_clusters: 4 },
                tau_squared: 0.15,
                slopes: vec![],
            },
            GroupingSpec {
                relation: GroupingRelation::NestedWithin { n_per_parent: 2 },
                tau_squared: 0.08,
                slopes: vec![],
            },
        ];
        spec.cluster = Some(cluster);
        spec
    }

    /// Crossed+nested specs run end-to-end through the Mle arm on a two-point
    /// grid: each N converges on its own (the second point fits after the
    /// warm-start carry from the first, so pooling the two would hide a
    /// broken carry at N = 192).
    #[test]
    fn general_path_runs_end_to_end() {
        let spec = crossed_nested_mle_spec();
        let r = run_batch_st(&spec, &[96, 192], 200, 2137, None).unwrap();
        assert_eq!(r.boundary_hit.len(), 400);
        // Layout: converged[sim * n_ss + n_idx].
        for (n_idx, n) in [96, 192].iter().enumerate() {
            let conv: u32 = (0..200)
                .map(|sim| u32::from(r.converged[sim * 2 + n_idx]))
                .sum();
            assert!(conv > 180, "N = {n}: convergence {conv}/200");
        }
    }

    /// st ≡ mt on the general path (mirror of the OLS
    /// `run_batch_bit_identical_1_vs_n_threads` gate); also stands for
    /// same-seed reproducibility, which two independent runs imply.
    #[test]
    fn general_path_st_mt_equal() {
        let spec = crossed_nested_mle_spec();
        let st = run_batch_st(&spec, &[96], 100, 2137, None).unwrap();
        let mt = run_batch(&spec, &[96], 100, 2137, None).unwrap();
        assert_eq!(st.uncorrected, mt.uncorrected);
        assert_eq!(st.converged, mt.converged);
        assert_eq!(st.boundary_hit, mt.boundary_hit);
    }

    // -----------------------------------------------------------------------
    // M3: random-slopes dispatch path — (1 + x1 | g).
    // -----------------------------------------------------------------------

    /// y ~ x1 + (1+x1|g): one continuous predictor, random intercept + slope
    /// on x1, 20 clusters. `cluster_slope_design_cols=[1]` maps slope 0 → x_full
    /// column 1 (x1). Effect sizes chosen for non-trivial but sub-1 power at N=240.
    fn slope_power_spec() -> SimulationSpec {
        use crate::spec::{ClusterSizing, ClusterSpec};
        use engine_contract::SlopeTerm;

        let mut spec = minimal_lme_spec();
        spec.cluster = Some(ClusterSpec {
            sizing: ClusterSizing::FixedClusters { n_clusters: 20 },
            tau_squared: 0.25,
            slopes: vec![SlopeTerm {
                column: engine_contract::ColumnId(0), // column 0 = the continuous predictor
                variance: 0.10,
                corr_with_intercept: 0.0,
                corr_with: vec![],
            }],
            extra_groupings: vec![],
        });
        // x_full column 1 = x1 (col 0 = intercept, col 1 = first continuous).
        spec.cluster_slope_design_cols = vec![1];
        spec
    }

    /// A `(1 + x1 | g)` power run produces a well-formed BatchResult:
    ///   - `n_variance_components == 2` (intercept + slope)
    ///   - every pinned_components mask uses only the 2 low bits (bitmask for
    ///     2 components, indexed 0 and 1).
    #[test]
    fn slope_power_run_end_to_end() {
        let spec = slope_power_spec();
        let batch = run_batch(&spec, &[240], 200, 2137, None).unwrap();
        assert_eq!(batch.shape.n_variance_components, 2);
        assert!(
            batch.converged.iter().any(|&c| c != 0),
            "some slope fits must converge"
        );
        assert!(
            batch.pinned_components.iter().any(|&m| m != 0),
            "some slope fits must pin a component, or the mask check below is vacuous"
        );
        // Every converged fit's pinned mask uses only the 2 low bits.
        assert!(batch.pinned_components.iter().all(|&m| m & !0b11 == 0));
    }

    /// `pinned_components` bit k is diagonal variance component k in the order
    /// `[primary intercept, primary slopes…, each extra's intercept, its
    /// slopes…]`, also when an extra grouping has more random-effect columns
    /// than the primary. Primary `(1 | g)` and crossed extra `(1 + x1 | h)`,
    /// with the extra's slope variance 0 and both intercept variances 0.5: only
    /// bit 2 pins often. Any other order puts the frequent pin on another bit.
    #[test]
    fn pinned_components_follow_declaration_order_with_a_wider_extra() {
        use crate::spec::{ClusterSizing, ClusterSpec};
        use engine_contract::{ColumnId, GroupingRelation, GroupingSpec, SlopeTerm};

        let mut spec = minimal_lme_spec();
        spec.cluster = Some(ClusterSpec {
            sizing: ClusterSizing::FixedClusters { n_clusters: 20 },
            tau_squared: 0.5,
            slopes: vec![],
            extra_groupings: vec![GroupingSpec {
                relation: GroupingRelation::Crossed { n_clusters: 20 },
                tau_squared: 0.5,
                slopes: vec![SlopeTerm {
                    column: ColumnId(0),
                    variance: 0.0,
                    corr_with_intercept: 0.0,
                    corr_with: vec![],
                }],
            }],
        });
        // x_full column 1 = x1 (col 0 = intercept).
        spec.extra_slope_cols = vec![vec![1]];
        let batch = run_batch(&spec, &[400], 100, 2137, None).unwrap();
        assert_eq!(batch.shape.n_variance_components, 3);
        let pins = |bit: u32| {
            batch
                .pinned_components
                .iter()
                .filter(|&&m| (m >> bit) & 1 == 1)
                .count()
        };
        assert!(
            pins(2) >= 20,
            "extra slope pinned in {} of 100 fits",
            pins(2)
        );
        assert!(
            pins(0) + pins(1) <= 5,
            "intercept bits pinned {} and {} times",
            pins(0),
            pins(1)
        );
        assert!(batch.pinned_components.iter().all(|&m| m & !0b111 == 0));
    }

    /// A clustered GLMM fit whose endpoint admits no fixed-effect covariance
    /// (glmm reports it converged, with `se_unavailable` and every t² NaN) is
    /// not a usable fit: it counts as non-converged, as the GLM arm counts one.
    ///
    /// Poisson y ~ x1 + A * B with a random intercept over 2 clusters at N=26.
    /// Fixed allocation gives A's level 2 a single row, outside the B[2] cell,
    /// so the A[2]:B[2] column is all zero and the fixed design is rank
    /// deficient in every sim. The GLMM arm has no factor exclusion, so no
    /// fallback refit rescues the draw.
    #[test]
    fn glmm_rank_deficient_fit_without_ses_does_not_count_as_converged() {
        // Column layout (p = 5): [0=intercept, 1=x1, 2=A[2], 3=B[2], 4=A[2]:B[2]].
        let intercept = 0.3;
        let spec = SimulationSpec {
            n_factor_dummies: 2,
            factor_n_levels: vec![2, 2],
            factor_proportions: vec![0.98, 0.02, 0.4, 0.6],
            effect_sizes: vec![intercept, 0.5, 0.0, 0.3, 0.0],
            target_indices: vec![1, 3],
            interactions: vec![vec![2, 3]],
            outcome_kind: OutcomeKind::Count,
            estimator: EstimatorSpec::Glm,
            intercept,
            cluster: Some(crate::spec::ClusterSpec {
                sizing: crate::spec::ClusterSizing::FixedClusters { n_clusters: 2 },
                tau_squared: 0.25,
                slopes: vec![],
                extra_groupings: vec![],
            }),
            ..crate::test_support::base_spec()
        };
        let n = 26usize;

        // Premise: one A[2] row, and the interaction column is empty.
        let mut ws = SimWorkspace::new(n, 5, 1, 2, spec.cluster.as_ref());
        generate_sim_data(&spec, 0, 2137, &mut ws).unwrap();
        let a_rows = (0..n).filter(|&i| ws.x_full[(i, 2)] == 1.0).count();
        assert_eq!(a_rows, 1, "one A[2] row");
        assert!(
            (0..n).all(|i| ws.x_full[(i, 4)] == 0.0),
            "A[2]:B[2] is all zero"
        );

        let n_sims = 50u32;
        let r = run_batch(&spec, &[n as u32], n_sims, 2137, None).unwrap();
        assert!(
            r.converged.iter().all(|&c| c == 0),
            "a rank-deficient GLMM fit without SEs must not count as converged"
        );
        assert!(
            r.uncorrected.iter().all(|&s| s == 0),
            "a fit without SEs is never significant"
        );

        // The debug fit of the same draws classifies them the same way.
        for sim in 0..10u64 {
            let d = refit_draw(&spec, sim, n, 2137);
            assert!(d.se.iter().all(|s| s.is_nan()), "sim {sim}: SEs withheld");
            assert!(
                !d.converged,
                "sim {sim}: debug fit must not report converged"
            );
        }
    }
}
