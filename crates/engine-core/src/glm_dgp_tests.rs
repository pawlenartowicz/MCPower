//! GLM fit tests that depend on engine-core's data-generation layer.
//!
//! These four tests drive `glmm::loop_advanced::glm_irls_fit` on data produced by
//! `data_gen::generate_sim_data` (via a logit `SimulationSpec`). The fit kernel
//! moved to the `glmm` crate in the carve, but `SimulationSpec` /
//! `generate_sim_data` stay here — so these DGP-coupled tests live in
//! engine-core (the other, inline-data GLM tests stay in `glmm`). Bodies are
//! verbatim from the former `glmm/src/glm.rs` test block; only the physical home
//! and the `glm_irls_fit`/`GlmScratch` import path (now `glmm::loop_advanced`) changed.

use crate::data_gen::generate_sim_data;
use crate::spec::{Distribution, EstimatorSpec, OutcomeKind, SimulationSpec};
use crate::workspace::SimWorkspace;
use faer::Mat;
use glmm::loop_advanced::{GlmScratch, MAX_IRLS_ITERS, glm_irls_fit};
use glmm::{BinomialLink, Family};

/// Every fixture in this file is built via `logit_spec` (binomial/logit) —
/// `nb_theta` is NaN-passed per the `glm_irls_fit` doc comment (ignored
/// outside the NB family).
const LOGIT_NB_THETA: f64 = f64::NAN;

/// Build a `GlmScratch` borrowing every IRLS field of `ws`. Used by tests
/// to avoid duplicating the inline struct literal at each call site.
fn glm_scratch(ws: &mut SimWorkspace) -> GlmScratch<'_> {
    GlmScratch {
        irls_eta: &mut ws.irls_eta,
        irls_p: &mut ws.irls_p,
        irls_w: &mut ws.irls_w,
        irls_z: &mut ws.irls_z,
        irls_betas: &mut ws.irls_betas,
        irls_betas_new: &mut ws.irls_betas_new,
        irls_var_diag: &mut ws.irls_var_diag,
        irls_t_sq: &mut ws.irls_t_sq,
        irls_u_scratch: &mut ws.irls_u_scratch,
        irls_broken: &mut ws.irls_broken,
        irls_xtwx: ws.irls_xtwx.as_mut(),
        irls_xtwz: &mut ws.irls_xtwz,
        irls_l: ws.irls_l.as_mut(),
        irls_wx: &mut ws.irls_wx,
    }
}

/// Helper: copy `ws.x_full[..n]` and `ws.y_full[..n]` out into owned
/// `(Mat<f32>, Vec<f32>)` so the caller can re-borrow `ws` mutably for
/// the glm scratch without violating aliasing.
fn copy_xy(ws: &SimWorkspace, n: usize, p: usize) -> (Mat<f64>, Vec<f64>) {
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = ws.x_full[(i, j)] as f64;
        }
    }
    let y: Vec<f64> = ws.y_full[..n].iter().map(|&v| v as f64).collect();
    (x, y)
}

/// Build a Logit spec with `n_non_factor` continuous predictors,
/// `effect_sizes` of length `1 + n_non_factor` (intercept + per-predictor).
fn logit_spec(n_non_factor: u32, effect_sizes: Vec<f64>) -> SimulationSpec {
    let p = (n_non_factor as usize) * (n_non_factor as usize);
    let mut corr = vec![0.0; p];
    for j in 0..(n_non_factor as usize) {
        corr[j * n_non_factor as usize + j] = 1.0;
    }
    let intercept = effect_sizes[0];
    SimulationSpec {
        n_non_factor,
        correlation: corr,
        var_types: vec![Distribution::Normal; n_non_factor as usize],
        var_params: vec![0.0; n_non_factor as usize],
        effect_sizes,
        target_indices: (1..=n_non_factor).collect(),
        outcome_kind: OutcomeKind::Binary,
        estimator: EstimatorSpec::Glm,
        intercept,
        ..crate::test_support::base_spec()
    }
}

/// W1 truth-start: warm (β₀ = spec.effect_sizes) and cold (β = 0) starts
/// on the same bytes converge to the same |Δdev| < DEVIANCE_TOL fixpoint —
/// β̂ within 1e-5 abs, z = √z² within 1e-4 abs (the campaign parity
/// floors) — and the warm path spends no more iterations than the cold
/// one. A warm start that shifted the fixpoint (rather than the path to
/// it) or slowed convergence would fail here.
#[test]
fn glm_truth_start_matches_cold_fixpoint() {
    let intercept = (0.3_f64 / 0.7).ln();
    let spec = logit_spec(3, vec![intercept, 0.5, -0.3, 0.0]);
    let n = 1000;
    let p = 4;
    let mut ws = SimWorkspace::new(n, p, 3, 0, None);
    generate_sim_data(&spec, 1, 42, &mut ws).unwrap();
    let (x, y) = copy_xy(&ws, n, p);
    let targets: Vec<u32> = vec![0, 1, 2, 3];

    let cold = glm_irls_fit(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        LOGIT_NB_THETA,
        x.as_ref(),
        &y,
        &targets,
        None,
        None, // prior_w: MCPower has no prior-observation-weights feature
        None, // offset: no offset feature — byte-identical to the offset-free fit
        glm_scratch(&mut ws),
    );
    assert!(cold.converged, "cold fit must converge");
    let cold_betas = cold.betas.to_vec();
    let cold_t_sq = cold.t_sq.to_vec();
    let cold_iters = cold.n_iter;

    let warm = glm_irls_fit(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        LOGIT_NB_THETA,
        x.as_ref(),
        &y,
        &targets,
        Some(&spec.effect_sizes),
        None, // prior_w: MCPower has no prior-observation-weights feature
        None, // offset: no offset feature — byte-identical to the offset-free fit
        glm_scratch(&mut ws),
    );
    assert!(warm.converged, "warm fit must converge");
    for (j, (&bw, &bc)) in warm.betas.iter().zip(&cold_betas).enumerate() {
        assert!(
            (bw - bc).abs() < 1e-5,
            "β̂[{j}]: warm {bw} vs cold {bc} exceeds 1e-5"
        );
    }
    for (t, (&tw, &tc)) in warm.t_sq.iter().zip(&cold_t_sq).enumerate() {
        assert!(
            (tw.sqrt() - tc.sqrt()).abs() < 1e-4,
            "z[{t}]: warm {} vs cold {} exceeds 1e-4",
            tw.sqrt(),
            tc.sqrt()
        );
    }
    assert!(
        warm.n_iter <= cold_iters,
        "warm n_iter {} must not exceed cold {cold_iters}",
        warm.n_iter
    );
}

/// Warm-path allocation guard for the IRLS fit (mirrors `ols.rs`'s
/// `fit_suff_stats_warm_path_bounded_alloc`). Per fit the allocations are
/// faer's `Llt` internals for the in-place β solve (one per IRLS
/// iteration) plus a single post-loop `.L()` that exposes the cached factor
/// `L`. On faer 0.24 `.L()` returns a borrow (`MatRef`) instead of an owned
/// `Mat`, so that post-loop materialisation no longer allocates: this fixture
/// converges in 3 iterations and now allocates 8 blocks/fit (800 over
/// `N_CALLS`), down from 9/fit on faer 0.20 (itself down from 12/fit before
/// the in-loop deferral).
///
/// `BOUND` locks the measured warm-path block count for this fixture; it is
/// iteration-count-dependent, so a change here flags either a new
/// per-iteration allocation or a shift in convergence behaviour. If a future
/// faer version changes its Cholesky internals, update the bound — do not
/// relax it to whatever passes today.
///
/// `#[ignore]` because `dhat::Profiler` measures process-wide allocations
/// and other concurrent tests in the same binary contaminate the count.
/// Run explicitly with:
///   `cargo test -p engine-core glm_fit_warm_path_bounded_alloc -- --ignored --test-threads=1`
#[test]
#[ignore]
fn glm_fit_warm_path_bounded_alloc() {
    const N: usize = 1000;
    const P: usize = 4;
    const N_CALLS: usize = 100;
    // 8 blocks/fit × 100 calls on faer 0.24 (was 9/fit on 0.20; the `.L()`
    // borrow dropped the post-loop factor materialisation). Re-measured
    // after the truth start landed: this well-signalled fixture converges
    // in the same iteration count warm as cold, so the count is unchanged
    // — the warm start pays off on slow-converging (e.g. rare-events)
    // fits, not here.
    const BOUND: u64 = 800;

    let intercept = (0.3_f64 / 0.7).ln();
    let spec = logit_spec(3, vec![intercept, 0.5, -0.3, 0.0]);
    let mut ws = SimWorkspace::new(N, P, 3, 0, None);
    generate_sim_data(&spec, 1, 42, &mut ws).unwrap();
    let (x, y) = copy_xy(&ws, N, P);
    let targets: Vec<u32> = vec![1, 2, 3];

    // Warmup outside the profiler window; assert convergence so the bench
    // measures the converged path (the only one that caches L). Truth-
    // started like the shipped hot loop — the bound is iteration-count-
    // dependent, so the fixture must walk the same warm path.
    let warm = glm_irls_fit(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        LOGIT_NB_THETA,
        x.as_ref(),
        &y,
        &targets,
        Some(&spec.effect_sizes),
        None, // prior_w: MCPower has no prior-observation-weights feature
        None, // offset: no offset feature — byte-identical to the offset-free fit
        glm_scratch(&mut ws),
    );
    assert!(warm.converged, "bench fixture must converge");

    let profiler = dhat::Profiler::builder().testing().build();
    for _ in 0..N_CALLS {
        let _ = glm_irls_fit(
            Family::Binomial {
                link: BinomialLink::Logit,
            },
            LOGIT_NB_THETA,
            x.as_ref(),
            &y,
            &targets,
            Some(&spec.effect_sizes),
            None, // prior_w: MCPower has no prior-observation-weights feature
            None, // offset: no offset feature — byte-identical to the offset-free fit
            glm_scratch(&mut ws),
        );
    }
    let stats = dhat::HeapStats::get();
    drop(profiler);
    assert!(
        stats.total_blocks <= BOUND,
        "glm_irls_fit allocated {} blocks across {} warm-path calls (BOUND = {})",
        stats.total_blocks,
        N_CALLS,
        BOUND
    );
}

/// C11 — GLM Wald z² direction and ballpark (n=5000, β₁=0.5); EST-15 — IRLS
/// converges within MAX_IRLS_ITERS on well-behaved binary data with finite
/// β̂ / z² throughout.
#[test]
fn glm_wald_z_sq_direction_and_ballpark() {
    // At n=5000 with β₁=0.5, β₂=-0.3, β₃=0.0, seed=42 (deterministic), the
    // fitted β̂ should be in the correct direction and the Wald z² for β₁ should
    // be in a realistic range (analytic SE ≈ 0.028 → z² ≈ 300 at n=5000).
    let intercept = (0.3_f64 / 0.7).ln();
    let spec = logit_spec(3, vec![intercept, 0.5, -0.3, 0.0]);
    let n = 5000;
    let p = 4;
    let mut ws = SimWorkspace::new(n, p, 3, 0, None);
    generate_sim_data(&spec, 1, 42, &mut ws).unwrap();
    let (x, y) = copy_xy(&ws, n, p);
    let targets: Vec<u32> = vec![0, 1, 2, 3];
    let fit = glm_irls_fit(
        Family::Binomial {
            link: BinomialLink::Logit,
        },
        LOGIT_NB_THETA,
        x.as_ref(),
        &y,
        &targets,
        None,
        None, // prior_w: MCPower has no prior-observation-weights feature
        None, // offset: no offset feature — byte-identical to the offset-free fit
        glm_scratch(&mut ws),
    );
    assert!(fit.converged, "IRLS should converge on well-behaved data");
    assert!(
        fit.n_iter > 0 && fit.n_iter <= MAX_IRLS_ITERS,
        "n_iter {} must be in (0, MAX_IRLS_ITERS={}]",
        fit.n_iter,
        MAX_IRLS_ITERS
    );
    assert!(fit.betas.iter().all(|b| b.is_finite()), "β̂ must be finite");
    assert!(fit.t_sq.iter().all(|t| t.is_finite()), "z² must be finite");

    // β̂₁ should be near +0.5 (positive direction).
    assert!(
        fit.betas[1] > 0.35 && fit.betas[1] < 0.65,
        "β̂₁ = {} expected near 0.5",
        fit.betas[1]
    );
    // β̂₂ should be near -0.3 (negative direction).
    assert!(
        fit.betas[2] > -0.45 && fit.betas[2] < -0.15,
        "β̂₂ = {} expected near -0.3",
        fit.betas[2]
    );
    // Wald z² for target 1 (β₁): at n=5000 with β₁=0.5, z² should be substantial.
    // A biased IRLS returning z²≈0 or z²>1e6 would fail this bound.
    assert!(
        fit.t_sq[1] > 50.0 && fit.t_sq[1] < 2000.0,
        "z²[β₁] = {} expected in (50, 2000) at n=5000",
        fit.t_sq[1]
    );
}

/// `(Xᵀ W X)⁻¹` by Gauss-Jordan with partial pivoting, `W = diag(w)`: an
/// inverse independent of glmm's Cholesky factor, for the contrast checks.
fn inv_xtwx(x: &Mat<f64>, w: &[f64]) -> Vec<f64> {
    let (n, p) = (x.nrows(), x.ncols());
    let mut a = vec![0.0; p * 2 * p];
    for r in 0..p {
        for c in 0..p {
            a[r * 2 * p + c] = (0..n).map(|i| x[(i, r)] * w[i] * x[(i, c)]).sum();
        }
        a[r * 2 * p + p + r] = 1.0;
    }
    for col in 0..p {
        let piv = (col..p)
            .max_by(|&i, &j| {
                a[i * 2 * p + col]
                    .abs()
                    .total_cmp(&a[j * 2 * p + col].abs())
            })
            .unwrap();
        for k in 0..2 * p {
            a.swap(col * 2 * p + k, piv * 2 * p + k);
        }
        let d = a[col * 2 * p + col];
        for k in 0..2 * p {
            a[col * 2 * p + k] /= d;
        }
        for r in (0..p).filter(|&r| r != col) {
            let f = a[r * 2 * p + col];
            for k in 0..2 * p {
                a[r * 2 * p + k] -= f * a[col * 2 * p + k];
            }
        }
    }
    (0..p * p).map(|k| a[(k / p) * 2 * p + p + k % p]).collect()
}

/// Wald z² of `β_a − β_b` from the GLM fixpoint `beta` on design `x`:
/// `V = (XᵀWX)⁻¹` with `W = μ(1 − μ)` (logit) or `W = μ` (Poisson log), and
/// `z² = (β̂_a − β̂_b)² / (V_aa + V_bb − 2 V_ab)`.
fn wald_contrast_t_sq(x: &Mat<f64>, beta: &[f64], poisson: bool, a: usize, b: usize) -> f64 {
    let p = x.ncols();
    let w: Vec<f64> = (0..x.nrows())
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            if poisson {
                eta.exp()
            } else {
                let mu = 1.0 / (1.0 + (-eta).exp());
                mu * (1.0 - mu)
            }
        })
        .collect();
    let v = inv_xtwx(x, &w);
    let d = beta[a] - beta[b];
    d * d / (v[a * p + a] + v[b * p + b] - 2.0 * v[a * p + b])
}

/// `y ~ x1 + f`, `f` three levels (dummies at columns 2 and 3), unclustered.
fn glm_factor_spec(poisson: bool) -> SimulationSpec {
    let intercept = if poisson { 0.5 } else { (0.3_f64 / 0.7).ln() };
    SimulationSpec {
        n_factor_dummies: 2,
        factor_n_levels: vec![3],
        factor_proportions: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        effect_sizes: vec![intercept, 0.4, 0.3, 0.8],
        target_indices: vec![1],
        contrast_pairs: vec![(3, 2)],
        outcome_kind: if poisson {
            OutcomeKind::Count
        } else {
            OutcomeKind::Binary
        },
        estimator: EstimatorSpec::Glm,
        intercept,
        ..crate::test_support::base_spec()
    }
}

/// The GLM run's contrast slot is the Wald z² of `β_f3 − β_f2` at the fit's
/// fixpoint, on logit and on Poisson: the same draw refitted from the run's
/// start, with the variance from an independent dense inverse of `XᵀWX`.
#[test]
fn glm_contrast_slot_matches_the_wald_formula() {
    for poisson in [false, true] {
        let spec = glm_factor_spec(poisson);
        let (n, p) = (200usize, 4usize);
        let (_, stat) = crate::batch::run_batch_st_capture(&spec, &[n as u32], 1, 2137).unwrap();
        assert_eq!(stat.len(), 2, "one marginal + one contrast slot");

        let mut ws = SimWorkspace::new(n, p, 1, 1, None);
        generate_sim_data(&spec, 0, 2137, &mut ws).unwrap();
        let (x, y) = copy_xy(&ws, n, p);
        let fit = glm_irls_fit(
            crate::mixed_workspace::glmm_family(spec.outcome_kind, spec.link),
            f64::NAN,
            x.as_ref(),
            &y,
            &spec.target_indices,
            Some(&spec.effect_sizes),
            None,
            None,
            glm_scratch(&mut ws),
        );
        assert!(fit.converged, "poisson {poisson}: fit must converge");
        let beta = fit.betas.to_vec();
        let want = wald_contrast_t_sq(&x, &beta, poisson, 3, 2);
        assert!(want.is_finite() && want > 0.0);
        assert!(
            (stat[1] - want).abs() <= 1e-9 * want,
            "poisson {poisson}: slot {} vs formula {want}",
            stat[1]
        );
    }
}

/// Under sparse-factor exclusion the contrast follows the final attempt's
/// column remap. `y ~ x1 + g + f`: `g` (dummies 2, 3) has a level at 2% of
/// N = 60, under `factor_min_level_count = 5`, so it is dropped; `f`
/// (dummies 4, 5) stays and its contrast moves to reduced columns (3, 2).
/// Every such sim's slot equals the Wald formula on the reduced design, and
/// a contrast that names one of `g`'s dummies is NaN.
#[test]
fn glm_contrast_follows_the_final_attempt() {
    let intercept = (0.3_f64 / 0.7).ln();
    let spec = SimulationSpec {
        n_factor_dummies: 4,
        factor_n_levels: vec![3, 3],
        factor_proportions: vec![0.49, 0.49, 0.02, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        effect_sizes: vec![intercept, 0.4, 0.2, 0.2, 0.3, 0.8],
        target_indices: vec![1],
        contrast_pairs: vec![(5, 4), (3, 4)],
        factor_min_level_count: 5,
        outcome_kind: OutcomeKind::Binary,
        estimator: EstimatorSpec::Glm,
        intercept,
        ..crate::test_support::base_spec()
    };
    let (n, p, n_sims) = (60usize, 6usize, 20u32);
    let (batch, stat) =
        crate::batch::run_batch_st_capture(&spec, &[n as u32], n_sims, 2137).unwrap();
    let kept = [0usize, 1, 4, 5];
    let mut checked = 0;
    for sim in 0..n_sims as usize {
        let (code_g, code_f) = (
            batch.factor_excluded[sim * 2],
            batch.factor_excluded[sim * 2 + 1],
        );
        if code_g == 0 || code_f != 0 || batch.converged[sim] == 0 {
            continue;
        }
        let row = &stat[sim * 3..sim * 3 + 3];
        assert!(
            row[2].is_nan(),
            "sim {sim}: a contrast on a dropped dummy is NaN"
        );

        let mut ws = SimWorkspace::new(n, p, 1, 2, None);
        generate_sim_data(&spec, sim as u64, 2137, &mut ws).unwrap();
        let (x_full, y) = copy_xy(&ws, n, p);
        let mut x = Mat::<f64>::zeros(n, kept.len());
        for (rj, &cj) in kept.iter().enumerate() {
            for i in 0..n {
                x[(i, rj)] = x_full[(i, cj)];
            }
        }
        // Attempt 0 (sparse exclusion) starts at the kept truth; the
        // separation-fallback attempt starts cold.
        let start: Vec<f64> = kept.iter().map(|&c| spec.effect_sizes[c]).collect();
        // Fit scratch sized to the reduced design.
        let mut ws_red = SimWorkspace::new(n, kept.len(), 1, 0, None);
        let fit = glm_irls_fit(
            crate::mixed_workspace::glmm_family(spec.outcome_kind, spec.link),
            f64::NAN,
            x.as_ref(),
            &y,
            &[1],
            (code_g == 1).then_some(&start[..]),
            None,
            None,
            glm_scratch(&mut ws_red),
        );
        // The run's slot is glmm's contrast on this refit, through the remap.
        let mut u = vec![0.0; kept.len()];
        let kernel = glmm::loop_advanced::glm_contrast_t_sq(&fit, 3, 2, &mut u);
        assert_eq!(
            row[1].to_bits(),
            kernel.to_bits(),
            "sim {sim} (g code {code_g})"
        );
        // And it is the Wald z² of the reduced model. glmm's factor is `XᵀWX`
        // at the weights of the last solve, one IRLS step before β̂; at the
        // 1e-12 deviance tolerance that step moves β by about 1e-6 relative, so
        // the two variances agree to about that.
        let beta = fit.betas.to_vec();
        let want = wald_contrast_t_sq(&x, &beta, false, 3, 2);
        assert!(
            row[1].is_finite() && (row[1] - want).abs() <= 1e-6 * want,
            "sim {sim} (g code {code_g}): slot {} vs formula {want}",
            row[1]
        );
        checked += 1;
    }
    assert!(
        checked >= 1,
        "no sim dropped g with f kept; the check is vacuous"
    );
}
