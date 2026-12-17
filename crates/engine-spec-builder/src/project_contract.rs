//! Projects a validated `LinearSpec` into `Vec<SimulationContract>`; the single
//! source of truth for the `LinearSpec → contract` mapping across all ports.

use engine_contract::{
    ColumnId, ColumnSpec, Correlations, DesignSpec, DesignTerm, EstimatorSpec, GenerationSpec,
    LmeScenarioPerturbations, OutcomeKind, OutcomeSpec, PosthocSpec, ResidualDist,
    ResidualSpec as ContractResidual, ScenarioPerturbations as ContractScenario,
    SimulationContract, SyntheticKind, TestSpec, TestTarget,
};

use crate::correlation::build_correlation_matrix;
use crate::error::SpecError;
use crate::formula::{first_random_effect_term, parse_formula};
use crate::input::{
    HeteroskedasticityInput, LinearSpec, PosthocRequest, ScenarioInput, UploadMode,
};
use crate::skeleton::{EffectDescriptor, EffectSkeleton};
use crate::targets::resolve_targets;
use crate::upload::{apply_upload, measure_correlations};
use crate::validate::{validate_effect_assignments, validate_pre_projection};
use crate::variables::{PredictorTable, build_model_table};

/// Project a validated `LinearSpec` into `Vec<SimulationContract>` **and** the
/// `EffectSkeleton` (β-column-aligned, single source of the result-naming
/// layout). The skeleton is built from the test design when a `test_formula`
/// trims the model — the same table `build_target_terms` resolves against — so
/// `skeleton[target_indices[i]]` names the right effect.
///
/// # Errors
/// Propagates errors from validation, formula parsing, effect/target/correlation resolution,
/// a random-effect term in `test_formula` (`TestFormulaRandomEffect`), and template
/// validation (`ContractRule` or `InternalContractValidate`).
pub fn build_linear_contract_with_skeleton(
    spec: &LinearSpec,
) -> Result<(Vec<SimulationContract>, EffectSkeleton), SpecError> {
    validate_pre_projection(spec)?;
    let parsed = parse_formula(&spec.formula)?;
    let table = build_model_table(&parsed, &spec.predictors)?;
    validate_effect_assignments(spec, &table.effect_names[..table.n_formula_effects])?;

    let columns = build_columns(&table);
    let cluster_level_columns = resolve_cluster_level_columns(&table, &spec.cluster_level_vars)?;
    let correlations = build_contract_correlations(&table, spec)?;
    let design = build_design(&table)?;
    let coefficients = build_coefficients(&table, spec)?;
    let (design_test, test_table) = build_design_test(spec, &table, &design)?;
    // design_test here is the generation-design clone when test_table is None;
    // the contract field is set to None separately at the struct literal.
    let target_terms = build_target_terms(spec, &table, test_table.as_ref(), &design_test)?;
    let posthoc = build_posthoc_specs(&spec.posthoc_requests, &table, &design_test)?;
    let heteroskedasticity_driver =
        build_contract_heteroskedasticity_driver(&spec.heteroskedasticity, &table)?;
    let residual = build_contract_residual(&spec.residual)?;

    let scenarios: Vec<ContractScenario> = if spec.scenarios.is_empty() {
        vec![ContractScenario {
            name: "optimistic".into(),
            ..Default::default()
        }]
    } else {
        spec.scenarios
            .iter()
            .map(scenario_to_contract)
            .collect::<Result<Vec<_>, SpecError>>()?
    };

    let predictor_names: Vec<String> = table
        .non_factor_names
        .iter()
        .chain(table.factor_names.iter())
        .cloned()
        .collect();

    let mut generation = GenerationSpec {
        columns,
        correlations,
        cluster: None,
        uploaded_frame: None,
        cluster_level_columns,
    };

    // Apply uploaded frame data when present.
    if let Some(upload) = &spec.upload {
        let non_factor_std = apply_upload(&mut generation, &table, upload)?;
        // An upload-bound column is resampled from the frame, so it cannot be
        // reclassified as drawn once per cluster.
        for &ColumnId(c) in &generation.cluster_level_columns {
            if !matches!(
                generation.columns[c as usize],
                ColumnSpec::Synthetic { .. } | ColumnSpec::FactorSynthetic { .. }
            ) {
                return Err(SpecError::ClusterLevelUploaded {
                    name: predictor_names[c as usize].clone(),
                });
            }
        }
        // Partial mode: measure empirical Spearman rank correlations (converted to
        // the latent-Gaussian scale), then overlay explicit pairs.
        // Strict mode flows through as a bootstrap frame (apply_upload sets
        // `uploaded_frame.bootstrap = true`); it intentionally skips correlation
        // measurement — whole-row resampling preserves the joint distribution
        // directly, so a measured copula is neither needed nor applied.
        if matches!(upload.mode, UploadMode::Partial) {
            measure_correlations(
                &mut generation,
                &table.non_factor_names,
                &spec.correlations,
                &non_factor_std,
            )?;
        }
    }

    let template = SimulationContract {
        generation,
        design_generation: design,
        outcome: OutcomeSpec {
            kind: OutcomeKind::Continuous, // overwritten by build_contract
            intercept: 0.0,                // overwritten by build_contract
            coefficients,
            residual,
            heteroskedasticity_driver,
            link: None,
        },
        design_test: test_table.is_some().then_some(design_test),
        estimator: EstimatorSpec::Ols, // overwritten by build_contract
        wald_se: spec.wald_se,
        df_method: spec.df_method,
        nagq: spec.nagq,
        test: TestSpec {
            targets: target_terms,
            correction: spec.correction,
            alpha: spec.alpha,
        },
        posthoc,
        scenario: ContractScenario::default(),
        max_failed_fraction: spec.max_failed_fraction,
        curvature_hints: None,
    };

    let mut out = Vec::with_capacity(scenarios.len());
    for sc in scenarios {
        let mut c = template.clone();
        c.scenario = sc;
        c.validate_template().map_err(contract_validation_error)?;
        out.push(c);
    }
    // The skeleton aligns with `target_indices` (which index `design_test`), so
    // build it from the test table when there is one (a `test_formula`, or a
    // predictor with no main-effect term), else the generation table — exactly
    // what `build_target_terms` resolves against.
    let skeleton = build_effect_skeleton(test_table.as_ref().unwrap_or(&table));
    Ok((out, skeleton))
}

/// Build `Vec<SimulationContract>` from a project input + per-call
/// outcome_kind, optional estimator (None = default coupling), intercept,
/// and (optional) clusters. Single source of truth for the contract surface;
/// no post-hoc patching from any host.
///
/// Default coupling (when `estimator` is None):
/// - `outcome_kind == Binary | Count` ⇒ `Glm`
/// - `!clusters.is_empty()`           ⇒ `Mle`
/// - else                             ⇒ `Ols`
///
/// Invariants:
/// - `estimator == Mle` ⇒ `clusters.len() == 1`.
/// - At most one ClusterSpec (random intercept only; random slopes are rejected).
///
/// Thin wrapper that drops the `EffectSkeleton` for callers that only need the
/// contracts. The lowering lives once in `build_contract_with_skeleton`.
///
/// # Errors
/// Same as [`build_contract_with_skeleton`].
pub fn build_contract(
    spec: &LinearSpec,
    outcome_kind: engine_contract::OutcomeKind,
    link: Option<engine_contract::LinkKind>,
    estimator: Option<engine_contract::EstimatorSpec>,
    intercept: f64,
    clusters: Vec<engine_contract::ClusterSpec>,
) -> Result<Vec<engine_contract::SimulationContract>, SpecError> {
    Ok(build_contract_with_skeleton(spec, outcome_kind, link, estimator, intercept, clusters)?.0)
}

/// As [`build_contract`], but also returns the `EffectSkeleton` so a host can
/// name results without re-deriving the factor-expansion layout. The skeleton
/// is identical across the returned contracts (one design per analysis).
///
/// # Errors
/// Propagates from validation, formula parsing, cluster/estimator coupling (`ClusterFamilyMismatch`),
/// random-slope rejection (`RandomSlopesUnsupported`), post-hoc requests on a model that
/// is not OLS (`PosthocRequiresOls`), named contrasts on a mixed model
/// (`ContrastOnMixedModel`), and contract
/// validation (`ContractRule` for a rule the user's input broke, `InternalContractValidate`
/// otherwise).
pub fn build_contract_with_skeleton(
    spec: &LinearSpec,
    outcome_kind: engine_contract::OutcomeKind,
    link: Option<engine_contract::LinkKind>,
    estimator: Option<engine_contract::EstimatorSpec>,
    intercept: f64,
    clusters: Vec<engine_contract::ClusterSpec>,
) -> Result<(Vec<engine_contract::SimulationContract>, EffectSkeleton), SpecError> {
    use engine_contract::{EstimatorSpec, OutcomeKind};
    // Cluster cap: at most one cluster spec.
    if clusters.len() > 1 {
        return Err(SpecError::ClusterFamilyMismatch);
    }
    // Default coupling: derive the matching estimator when the caller didn't state one.
    // Binary (logit/probit) and Count (Poisson) fit via GLM/GLMM (Glm + cluster ⇒
    // GLMM by invariant_12_estimator_outcome_matrix); Continuous stays Mle (clustered LMM) or Ols.
    let estimator = estimator.unwrap_or(
        if matches!(outcome_kind, OutcomeKind::Binary | OutcomeKind::Count) {
            EstimatorSpec::Glm
        } else if !clusters.is_empty() {
            EstimatorSpec::Mle
        } else {
            EstimatorSpec::Ols
        },
    );
    // Mle must have exactly one cluster; everything else is gated by validate().
    if estimator == EstimatorSpec::Mle && clusters.len() != 1 {
        return Err(SpecError::ClusterFamilyMismatch);
    }
    let (mut contracts, skeleton) = build_linear_contract_with_skeleton(spec)?;

    // A random slope reaches the contract through `ClusterSpec::slopes`, and the
    // ports strip random-effect terms from `spec.formula`. A slope term still
    // here would be dropped silently, so it is refused.
    // formula is re-parsed here for the random-effect walk; the template builder's parse result is not returned.
    let parsed = parse_formula(&spec.formula)?;
    for re in &parsed.random_effects {
        if let crate::formula::RandomEffect::Slope { .. } = re {
            return Err(SpecError::RandomSlopesUnsupported);
        }
    }
    let table = build_model_table(&parsed, &spec.predictors)?;
    check_posthoc_needs_ols(spec, &table, estimator, !clusters.is_empty())?;

    // A random slope is fitted on its variable's column of the fitted design,
    // so a mixed model must keep every slope variable as a main effect, in the
    // formula and in any test_formula (only OLS fits no random effects). The
    // contract refuses such a design too; this check runs first to name the
    // variable.
    let design_test = contracts
        .first()
        .filter(|_| estimator != EstimatorSpec::Ols)
        .and_then(|c| c.design_test.as_ref());
    if let (Some(cluster), Some(design_test)) = (clusters.first(), design_test) {
        let slopes = cluster
            .slopes
            .iter()
            .chain(cluster.extra_groupings.iter().flat_map(|g| &g.slopes));
        for slope in slopes {
            let kept = design_test
                .terms
                .iter()
                .any(|t| matches!(t, DesignTerm::Direct { column } if *column == slope.column));
            // Ports resolve slope names to non-factor generation columns, so the
            // lookup always hits; any other column is left to the contract check.
            let name = table.non_factor_names.get(slope.column.0 as usize);
            debug_assert!(name.is_some(), "slope column is a non-factor predictor");
            if let (false, Some(name)) = (kept, name) {
                return Err(if table.has_main_term(name) {
                    SpecError::TestFormulaDropsSlopeVariable { name: name.clone() }
                } else {
                    SpecError::SlopeVariableNoMainEffect { name: name.clone() }
                });
            }
        }
    }

    // A named df_method test the design does not admit is a user error, not an
    // internal one; the contract refuses it too.
    let cluster = clusters.first();
    spec.df_method
        .resolve(
            estimator,
            cluster,
            cluster.is_some_and(|c| !c.slopes.is_empty()),
        )
        .map_err(SpecError::DfMethodNotDefined)?;

    for c in &mut contracts {
        c.outcome.kind = outcome_kind;
        c.outcome.link = link;
        c.outcome.intercept = intercept;
        c.estimator = estimator;
        c.generation.cluster = clusters.first().cloned();
        c.validate().map_err(contract_validation_error)?;
    }
    Ok((contracts, skeleton))
}

/// A contract validation failure as a spec error: a rule the user's input
/// broke keeps the contract's message as a user error
/// ([`SpecError::ContractRule`]); a wiring fault is internal.
fn contract_validation_error(e: engine_contract::ContractError) -> SpecError {
    if e.is_user_input() {
        SpecError::ContractRule(e)
    } else {
        SpecError::InternalContractValidate(e.to_string())
    }
}

/// Refuse post-hoc requests on a model that is not OLS, and named contrasts on
/// a mixed model (the unclustered GLM tests them), naming the request and the
/// factor's dummies to test instead. The contract (`PosthocRequiresOls`) and
/// the batch keep their own checks as backstops.
fn check_posthoc_needs_ols(
    spec: &LinearSpec,
    table: &PredictorTable,
    estimator: EstimatorSpec,
    clustered: bool,
) -> Result<(), SpecError> {
    if estimator == EstimatorSpec::Ols {
        return Ok(());
    }
    let model = if clustered {
        "a mixed model"
    } else {
        "a binary or count model"
    }
    .to_string();
    // The dummies of a factor, comma-separated as target_test takes them.
    let dummies = |factor: &str| -> Option<String> {
        let fi = table.factor_names.iter().position(|n| n == factor)?;
        Some(
            table.factor_levels[fi]
                .iter()
                .map(|lvl| format!("{factor}[{lvl}]"))
                .collect::<Vec<_>>()
                .join(", "),
        )
    };
    if let Some(req) = spec.posthoc_requests.first() {
        return Err(SpecError::PosthocRequiresOls {
            model,
            example: dummies(&req.factor).unwrap_or_else(|| req.factor.clone()),
        });
    }
    if !clustered {
        return Ok(());
    }
    if let Some((pos, neg)) = spec.contrast_pairs.first() {
        let factor = pos.split_once('[').map_or(pos.as_str(), |(f, _)| f);
        // A contrast between two non-factor effects (the app allows one)
        // names the two effects themselves.
        return Err(SpecError::ContrastOnMixedModel {
            contrast: format!("{pos} vs {neg}"),
            example: dummies(factor).unwrap_or_else(|| format!("{pos}, {neg}")),
        });
    }
    Ok(())
}

/// Resolve cluster-level predictor *names* to `ColumnId`s against the predictor
/// table. Non-factor names map to their 0-based position, factor names to
/// `n_non_factor + factor_index`, per the column-ordering invariant owned by
/// `variables.rs`. Mirrors the name resolution used by
/// `build_contract_heteroskedasticity` / `build_posthoc_specs`.
fn resolve_cluster_level_columns(
    table: &PredictorTable,
    names: &[String],
) -> Result<Vec<ColumnId>, SpecError> {
    let n_non_factor = table.non_factor_names.len() as u32;
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        if let Some(i) = table.non_factor_names.iter().position(|n| n == name) {
            out.push(ColumnId(i as u32));
        } else if let Some(fi) = table.factor_names.iter().position(|n| n == name) {
            out.push(ColumnId(n_non_factor + fi as u32));
        } else {
            return Err(SpecError::UnknownPredictor { name: name.clone() });
        }
    }
    Ok(out)
}

fn build_columns(table: &PredictorTable) -> Vec<ColumnSpec> {
    let mut cols: Vec<ColumnSpec> = Vec::new();
    for i in 0..table.non_factor_names.len() {
        let kind = match table.var_types[i] {
            0 => SyntheticKind::Normal,
            1 => SyntheticKind::Binary {
                p: table.var_params[i],
            },
            2 => SyntheticKind::RightSkewed,
            3 => SyntheticKind::LeftSkewed,
            4 => SyntheticKind::HighKurtosis,
            5 => SyntheticKind::Uniform,
            other => panic!("unhandled synthetic var_type code {other}"),
        };
        cols.push(ColumnSpec::Synthetic {
            kind,
            pinned: table.var_pinned.get(i).copied().unwrap_or(false),
        });
    }
    let mut prop_off = 0usize;
    for (factor_idx, &nl) in table.factor_n_levels.iter().enumerate() {
        let n_levels = nl.max(0) as u32;
        let take = n_levels as usize;
        let props = table.factor_proportions[prop_off..prop_off + take].to_vec();
        prop_off += take;
        cols.push(ColumnSpec::FactorSynthetic {
            n_levels,
            proportions: props,
            sampled_proportions: table.factor_sampled.get(factor_idx).copied().flatten(),
        });
    }
    cols
}

fn build_contract_correlations(
    table: &PredictorTable,
    spec: &LinearSpec,
) -> Result<Correlations, SpecError> {
    if spec.correlations.is_empty() {
        return Ok(Correlations::Identity);
    }
    // Correlation is continuous-only by design: reject any pair naming a binary
    // predictor (var_type code 1). Binary/factor variables are generated from
    // their marginals; their joint dependence is preserved only by strict-mode
    // data upload, not the synthetic/partial copula path. (Factors are not in
    // `non_factor_names` and already error as CorrelationUnknownVar.)
    for pair in &spec.correlations {
        for name in [&pair.a, &pair.b] {
            if let Some(idx) = table.non_factor_names.iter().position(|p| p == name) {
                if table.var_types[idx] == 1 {
                    return Err(SpecError::CorrelationNonContinuous { name: name.clone() });
                }
            }
        }
    }
    let flat = build_correlation_matrix(&table.non_factor_names, &spec.correlations)?;
    let n = table.non_factor_names.len();
    let continuous_columns: Vec<ColumnId> = (0..n as u32).map(ColumnId).collect();
    Ok(Correlations::Matrix {
        continuous_columns,
        values: flat,
    })
}

/// Resolve one interaction component `(predictor_name, level)` to a contract
/// `DesignTerm`, against the **generation** table's columns. Used by both
/// `build_design` (gen table == self) and `build_design_test` (remap by name).
fn component_to_design_term(
    gen_table: &PredictorTable,
    name: &str,
    level: &Option<String>,
) -> Result<DesignTerm, SpecError> {
    match level {
        None => {
            let idx = gen_table
                .non_factor_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| SpecError::UnknownPredictor {
                    name: name.to_string(),
                })?;
            Ok(DesignTerm::Direct {
                column: ColumnId(idx as u32),
            })
        }
        Some(lvl) => {
            let gen_fi = gen_table
                .factor_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| SpecError::UnknownPredictor {
                    name: name.to_string(),
                })?;
            let gen_column = ColumnId(gen_table.non_factor_names.len() as u32 + gen_fi as u32);
            let level_index = gen_table.factor_levels[gen_fi]
                .iter()
                .position(|l| l == lvl)
                .ok_or_else(|| SpecError::UnknownPredictor {
                    name: format!("{name}[{lvl}]"),
                })? as u32
                + 1;
            Ok(DesignTerm::DummyOf {
                column: gen_column,
                level_index,
            })
        }
    }
}

fn build_design(table: &PredictorTable) -> Result<DesignSpec, SpecError> {
    let mut terms = vec![DesignTerm::Const];
    for i in 0..table.non_factor_names.len() {
        terms.push(DesignTerm::Direct {
            column: ColumnId(i as u32),
        });
    }
    let factor_offset = table.non_factor_names.len() as u32;
    for (fi, &nl) in table.factor_n_levels.iter().enumerate() {
        let col = ColumnId(factor_offset + fi as u32);
        for level_index in 1..(nl.max(0) as u32) {
            terms.push(DesignTerm::DummyOf {
                column: col,
                level_index,
            });
        }
    }
    // Append one Interaction term per interaction effect, in effect order —
    // matching the order build_coefficients places betas.
    for comps in &table.interaction_components {
        if comps.is_empty() {
            continue;
        }
        let components = comps
            .iter()
            .map(|(name, level)| component_to_design_term(table, name, level))
            .collect::<Result<Vec<_>, _>>()?;
        terms.push(DesignTerm::Interaction { components });
    }
    Ok(DesignSpec { terms })
}

fn build_coefficients(table: &PredictorTable, spec: &LinearSpec) -> Result<Vec<f64>, SpecError> {
    let n_dummies: u32 = table
        .factor_n_levels
        .iter()
        .map(|n| (*n - 1).max(0) as u32)
        .sum();
    let n_main = 1 + table.non_factor_names.len() as u32 + n_dummies;
    let n_interactions = table
        .interaction_components
        .iter()
        .filter(|c| !c.is_empty())
        .count() as u32;
    let n_total = n_main + n_interactions;
    let mut coeffs = vec![0.0; n_total as usize];
    let assignment_by_name: std::collections::HashMap<&str, f64> = spec
        .effects
        .iter()
        .map(|e| (e.name.as_str(), e.size))
        .collect();
    let mut interaction_rank = 0u32;
    for (i, ((name, cols), comps)) in table
        .effect_names
        .iter()
        .zip(table.effect_columns.iter())
        .zip(table.interaction_components.iter())
        .enumerate()
    {
        // Terms added for R's factor coding carry no effect.
        let value = if i < table.n_formula_effects {
            *assignment_by_name
                .get(name.as_str())
                .expect("validate_effect_assignments ensured presence")
        } else {
            0.0
        };
        let col = if comps.is_empty() {
            cols[0] as usize
        } else {
            let c = (n_main + interaction_rank) as usize;
            interaction_rank += 1;
            c
        };
        if col >= coeffs.len() {
            return Err(SpecError::UnknownPredictor {
                name: format!("{name} (column {col} out of range)"),
            });
        }
        coeffs[col] = value;
    }
    Ok(coeffs)
}

/// Build `design_test` and return the test-side `PredictorTable`. The table is
/// `None` when the fitted design is the generation design (no `test_formula`
/// and every predictor has a main-effect term); the caller then uses the
/// generation table for target resolution.
///
/// When a table is returned, `design_test.terms` reference the SAME
/// `generation.columns` entries as `design_generation` — no columns are
/// re-emitted; each test term resolves to its generation column ID by name.
fn build_design_test(
    spec: &LinearSpec,
    gen_table: &PredictorTable,
    gen_design: &DesignSpec,
) -> Result<(DesignSpec, Option<PredictorTable>), SpecError> {
    // Without a test_formula the fitted design is the generation design minus
    // the predictors that only appear inside interactions.
    let Some(formula) = &spec.test_formula else {
        return Ok(match gen_table.fitted() {
            None => (gen_design.clone(), None),
            Some(fitted) => (test_design_terms(gen_table, &fitted)?, Some(fitted)),
        });
    };
    // The test model keeps the model's random effects; test_formula names
    // fixed effects only, so any random-effect term in it is refused rather
    // than dropped.
    if let Some(term) = first_random_effect_term(formula) {
        return Err(SpecError::TestFormulaRandomEffect {
            term: term.to_string(),
        });
    }
    let parsed = parse_formula(formula)?;
    // An unknown predictor surfaced while building the TEST table is a
    // test_formula term that isn't in the model — re-tag it so the user is
    // told to add it to the model formula (effect may be 0), not just "unknown".
    let test_table = build_model_table(&parsed, &spec.predictors).map_err(|e| match e {
        SpecError::UnknownPredictor { name } => SpecError::TestFormulaPredictorMissing { name },
        other => other,
    })?;
    let test_table = test_table.fitted().unwrap_or(test_table);
    Ok((test_design_terms(gen_table, &test_table)?, Some(test_table)))
}

/// The fitted design of `test_table`, with every term pointing at its
/// generation column (resolved by name against `gen_table`).
fn test_design_terms(
    gen_table: &PredictorTable,
    test_table: &PredictorTable,
) -> Result<DesignSpec, SpecError> {
    let n_gen_non_factor = gen_table.non_factor_names.len() as u32;
    let mut terms = vec![DesignTerm::Const];
    for name in &test_table.non_factor_names {
        let pos = gen_table
            .non_factor_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| SpecError::TestFormulaPredictorMissing { name: name.clone() })?;
        terms.push(DesignTerm::Direct {
            column: ColumnId(pos as u32),
        });
    }
    // Walk the test table's factors in test-formula declaration order; for
    // each one, locate its corresponding generation-factor index and emit a
    // DummyOf per non-reference level (in generation declaration order so
    // level_index matches what the engine expects).
    for (test_fi, fname) in test_table.factor_names.iter().enumerate() {
        let gen_fi = gen_table
            .factor_names
            .iter()
            .position(|n| n == fname)
            .ok_or_else(|| SpecError::TestFormulaPredictorMissing {
                name: fname.clone(),
            })?;
        let gen_column = ColumnId(n_gen_non_factor + gen_fi as u32);
        let gen_levels = &gen_table.factor_levels[gen_fi];
        let test_levels = &test_table.factor_levels[test_fi];
        for lvl in test_levels {
            let level_index = gen_levels.iter().position(|l| l == lvl).ok_or_else(|| {
                SpecError::UnknownPredictor {
                    name: format!("{fname}[{lvl}]"),
                }
            })? as u32
                + 1;
            terms.push(DesignTerm::DummyOf {
                column: gen_column,
                level_index,
            });
        }
    }
    // Interaction terms: resolve each test-formula interaction's components to
    // GENERATION column ids by name (mirrors the dummy remap above), in the
    // test table's effect order so target term positions line up.
    for comps in &test_table.interaction_components {
        if comps.is_empty() {
            continue;
        }
        let components = comps
            .iter()
            .map(|(name, level)| component_to_design_term(gen_table, name, level))
            .collect::<Result<Vec<_>, _>>()?;
        terms.push(DesignTerm::Interaction { components });
    }
    Ok(DesignSpec { terms })
}

/// Design-test term position for every effect in `table`, interaction-aware.
/// Main effect → its design-matrix column (== term index, since
/// `effect_columns[i][0]` equals the term's position in the design spec for
/// Const/Direct/DummyOf terms). Interaction → its appended term index
/// `1 + n_non_factor + n_dummies + rank`, matching the emission order in
/// `build_design` / `build_design_test`.
fn effect_term_positions(table: &PredictorTable) -> Vec<u32> {
    let n_non_factor = table.non_factor_names.len() as u32;
    let n_dummies: u32 = table
        .factor_n_levels
        .iter()
        .map(|n| (*n - 1).max(0) as u32)
        .sum();
    let base = 1 + n_non_factor + n_dummies;
    let mut positions = Vec::with_capacity(table.effect_names.len());
    let mut interaction_rank = 0u32;
    for comps in &table.interaction_components {
        if comps.is_empty() {
            // Main effect or factor dummy: position IS the design-matrix column.
            let i = positions.len();
            positions.push(table.effect_columns[i][0]);
        } else {
            // Interaction: appended after all main-effect and dummy terms.
            positions.push(base + interaction_rank);
            interaction_rank += 1;
        }
    }
    positions
}

/// The [`EffectSkeleton`] of the generation design (the model formula),
/// whatever `test_formula` says: index 0 is the intercept and the rest follow
/// `design_generation` term order. Hosts name `design_generation`-ordered
/// values (the standardized effects) with it; the skeleton that
/// [`build_contract_with_skeleton`] returns follows `design_test` instead.
///
/// # Errors
/// Formula parsing and predictor-table errors, as in
/// [`build_linear_contract_with_skeleton`].
pub fn generation_skeleton(spec: &LinearSpec) -> Result<EffectSkeleton, SpecError> {
    let parsed = parse_formula(&spec.formula)?;
    let table = build_model_table(&parsed, &spec.predictors)?;
    Ok(build_effect_skeleton(&table))
}

/// Assemble the β-column-aligned [`EffectSkeleton`] for `table`: index 0 is the
/// intercept and every other effect is placed at its `design_test` term
/// position, matching `target_indices`' 1-based space. The per-effect
/// descriptors are computed once during factor expansion
/// (`PredictorTable::effect_descriptors`); this only reorders them from
/// formula-term order into β-column order.
pub(crate) fn build_effect_skeleton(table: &PredictorTable) -> EffectSkeleton {
    let n_dummies: usize = table
        .factor_n_levels
        .iter()
        .map(|n| (*n - 1).max(0) as usize)
        .sum();
    let n_interactions = table
        .interaction_components
        .iter()
        .filter(|c| !c.is_empty())
        .count();
    let n_terms = 1 + table.non_factor_names.len() + n_dummies + n_interactions;
    let positions = effect_term_positions(table);
    // Index 0 is the intercept. Every other slot starts as its own column's
    // descriptor, so a column with no effect (x and z in the generation design
    // of `y ~ x:z`) is still named; slots with an effect are overwritten below.
    let mut skeleton: EffectSkeleton = Vec::with_capacity(n_terms);
    skeleton.push(EffectDescriptor::Intercept);
    skeleton.extend(
        table
            .non_factor_names
            .iter()
            .map(|p| EffectDescriptor::Continuous {
                predictor: p.clone(),
            }),
    );
    for (f, factor) in table.factor_names.iter().enumerate() {
        for lvl in &table.factor_levels[f] {
            let level = table.factor_declared_levels[f]
                .iter()
                .position(|l| l == lvl)
                .expect("dummy level is a declared level") as u32;
            skeleton.push(EffectDescriptor::FactorLevel {
                factor: factor.clone(),
                level,
            });
        }
    }
    skeleton.resize(n_terms, EffectDescriptor::Intercept);
    for (i, &pos) in positions.iter().enumerate() {
        skeleton[pos as usize] = table.effect_descriptors[i].clone();
    }
    skeleton
}

fn build_target_terms(
    spec: &LinearSpec,
    gen_table: &PredictorTable,
    test_table: Option<&PredictorTable>,
    design_test: &engine_contract::DesignSpec,
) -> Result<Vec<TestTarget>, SpecError> {
    // `TestTarget::Marginal { term }` indexes into `design_test.terms`, not
    // into `generation.columns`. When there is a test table, names resolve
    // against the test table's effect_names (so users can't ask for power
    // on terms the test model doesn't fit) and the column index comes from
    // the test table's `effect_columns` — which mirror the test design's
    // term layout by construction (intercept at 0, non-factors next, then
    // dummies in declaration order). In the standard case (no test table)
    // `gen_table.effect_columns[i][0]` is identical to the term position
    // because `design_test == design_generation`.
    let table = test_table.unwrap_or(gen_table);
    // Only the formula's own effects can be tested; the terms added for R's
    // factor coding follow them, so the resolved indices are unchanged.
    let resolver_indices = resolve_targets(
        &spec.targets,
        &table.effect_names[..table.n_formula_effects],
    )?;
    let term_positions_by_effect = effect_term_positions(table);
    use std::collections::BTreeSet;
    let mut term_positions: BTreeSet<u32> = BTreeSet::new();
    for ti in &resolver_indices {
        let idx = (*ti as usize).saturating_sub(1);
        if let Some(&pos) = term_positions_by_effect.get(idx) {
            term_positions.insert(pos);
        }
    }
    // The "at least one target" check lives at the end of this function, after
    // the omnibus Joint is appended — checking only `overall` (no marginals, no
    // contrasts) is a legitimate analysis, so an empty `term_positions` here is
    // not yet an error.
    // `term_positions` is a set, so these marginals are already mutually unique;
    // seed the dedup tracker with them so a reference-collapsing contrast below
    // can't re-emit a marginal a coefficient test already requested.
    let mut seen_marginal: BTreeSet<u32> = term_positions.iter().copied().collect();
    let mut seen_contrast: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut out: Vec<TestTarget> = term_positions
        .into_iter()
        .map(|term| TestTarget::Marginal { term })
        .collect();

    // ── Contrast pairs ────────────────────────────────────────────────────────
    // Route (positive_name, negative_name) pairs.
    //
    // Resolution rules:
    //   - Name found in effect_names → term index (== effect_columns[i][0]).
    //   - Name not found but matches a known factor reference label
    //     (e.g. "group[A]" where "A" was the reference) → marks as the
    //     reference level; the pair collapses to Marginal on the other side.
    //   - Name not recognised at all → UnknownContrastName error.
    //
    // A reference level for factor F is any dummy name `F[r]` where `F[r]` is
    // NOT in effect_names but `F` IS in factor_names. All non-reference dummies
    // for F are in effect_names by construction; anything else is unknown.
    //
    // Dedup as we go (mirrors the contract invariant in engine-contract
    // `validate.rs::invariant_03`, but silently drops the redundant target
    // instead of erroring): ANOVA auto-populates every pairwise contrast, and a
    // reference-level pair collapses to the same Marginal a checked coefficient
    // test already produced — that overlap is a no-op duplication, not an error.
    for (pos_name, neg_name) in &spec.contrast_pairs {
        let pos_idx = resolve_contrast_name(pos_name, table)?;
        let neg_idx = resolve_contrast_name(neg_name, table)?;
        match (pos_idx, neg_idx) {
            // Both non-reference: emit a Contrast (canonical key dedups reversed pairs).
            (Some(p), Some(n)) => {
                if seen_contrast.insert((p.min(n), p.max(n))) {
                    out.push(TestTarget::Contrast {
                        positive: p,
                        negative: n,
                    });
                }
            }
            // One side is the reference (β=0); the contrast reduces to a Marginal
            // on the other side (t² is symmetric).
            (None, Some(term)) | (Some(term), None) => {
                if seen_marginal.insert(term) {
                    out.push(TestTarget::Marginal { term });
                }
            }
            // Both reference — degenerate pair, treat as a no-op (0 − 0 = 0).
            (None, None) => {}
        }
    }

    // Omnibus: emit one Joint covering every non-intercept position in
    // `design_test`. The contract adapter routes this to
    // `SimulationSpec.report_overall = true`. The omnibus is a first-class
    // target — a run that checks only `overall` (no marginals/contrasts) is
    // valid and lands here with an otherwise-empty `out`.
    if spec.report_overall {
        let joint_terms: Vec<u32> = design_test
            .terms
            .iter()
            .enumerate()
            .filter_map(|(i, t)| match t {
                engine_contract::DesignTerm::Const => None,
                _ => Some(i as u32),
            })
            .collect();
        if !joint_terms.is_empty() {
            out.push(TestTarget::Joint { terms: joint_terms });
        }
    }

    // Single "at least one target" gate, after every kind of target (marginal,
    // contrast, omnibus) has had its chance to populate `out`. Posthoc requests
    // are carried separately on the spec, so they also satisfy it.
    if out.is_empty() && spec.posthoc_requests.is_empty() {
        return Err(SpecError::UnknownTarget {
            name: "(empty)".into(),
        });
    }
    Ok(out)
}

/// Resolve a contrast name to its term position in `design_test.terms`.
///
/// Returns `Some(term_idx)` if the name is a non-reference effect,
/// `None` if it is the factor's reference level (β=0 in dummy coding),
/// or an `UnknownContrastName` error if the name is not recognised at all.
///
/// Reference detection: a name `F[r]` where `F` is a known factor and `r`
/// equals that factor's declared reference level is treated as the reference.
/// Any other `F[x]` where x is not in the factor's level list → unknown name.
fn resolve_contrast_name(name: &str, table: &PredictorTable) -> Result<Option<u32>, SpecError> {
    // Check if it's a non-reference effect.
    if let Some(idx) = table.effect_names[..table.n_formula_effects]
        .iter()
        .position(|n| n == name)
    {
        let term = effect_term_positions(table)[idx];
        return Ok(Some(term));
    }
    // Not a non-reference effect. Check if it is a reference-level dummy:
    // name must have shape `F[r]` where `F` is a known factor and `r` equals
    // that factor's declared reference level.
    if let Some(bracket_pos) = name.find('[') {
        if name.ends_with(']') {
            let factor_part = &name[..bracket_pos];
            let level_part = &name[bracket_pos + 1..name.len() - 1];
            if let Some(fi) = table.factor_names.iter().position(|f| f == factor_part) {
                if table.factor_references[fi] == level_part {
                    // Confirmed: this is the reference level for factor `fi`.
                    return Ok(None);
                }
                // Factor name matched but level is neither reference nor a
                // non-reference dummy → unrecognised level name.
                return Err(SpecError::UnknownContrastName {
                    name: name.to_owned(),
                });
            }
        }
    }
    Err(SpecError::UnknownContrastName {
        name: name.to_owned(),
    })
}

fn build_contract_heteroskedasticity_driver(
    h: &HeteroskedasticityInput,
    table: &PredictorTable,
) -> Result<Option<ColumnId>, SpecError> {
    if let Some(var_index) = h.driver_var_index {
        if (var_index as usize) >= table.non_factor_names.len() {
            return Err(SpecError::UnknownPredictor {
                name: format!("var_index={var_index}"),
            });
        }
    }
    // `driver_var_index` is a non-factor 0-based index; non-factors occupy the
    // first generation columns (formula order, factors after), so it maps
    // directly to the contract `ColumnId`. λ is scenario-only — no ratio here.
    Ok(h.driver_var_index.map(ColumnId))
}

fn build_contract_residual(r: &crate::input::ResidualSpec) -> Result<ContractResidual, SpecError> {
    // Canonical names only — the RESIDUAL_CODES table is the single source;
    // the v1 aliases (heavy_tailed/skewed/t) are gone (pre-1.0 break).
    let distribution = match r.distribution.as_str() {
        "normal" => ResidualDist::Normal,
        "right_skewed" => ResidualDist::RightSkewed,
        "left_skewed" => ResidualDist::LeftSkewed,
        "high_kurtosis" => ResidualDist::HighKurtosis,
        "uniform" => ResidualDist::Uniform,
        other => return Err(SpecError::UnknownResidualDist { name: other.into() }),
    };
    Ok(ContractResidual { distribution })
}

/// Project `spec.posthoc_requests` into `Vec<PosthocSpec>` for the contract.
///
/// For each `PosthocRequest`:
/// 1. Looks up the named predictor in `table.factor_names` — errors if not a factor.
/// 2. Collects the `DummyOf` term indices for all non-reference levels of that
///    factor from `design_test.terms` (level_index 1..n_levels, in level order).
/// 3. Passes `posthoc_alpha` through unchanged.
fn build_posthoc_specs(
    requests: &[PosthocRequest],
    table: &PredictorTable,
    design_test: &DesignSpec,
) -> Result<Vec<PosthocSpec>, SpecError> {
    if requests.is_empty() {
        return Ok(vec![]);
    }
    let n_non_factor = table.non_factor_names.len() as u32;
    let mut out = Vec::with_capacity(requests.len());
    for req in requests {
        // Resolve the factor name → factor index and column id.
        let fi = table
            .factor_names
            .iter()
            .position(|n| n == &req.factor)
            .ok_or_else(|| {
                // Distinguish "valid continuous predictor" from "name doesn't exist at all".
                if table.non_factor_names.iter().any(|n| n == &req.factor) {
                    SpecError::NotAFactorPredictor {
                        name: req.factor.clone(),
                    }
                } else {
                    SpecError::UnknownPredictor {
                        name: req.factor.clone(),
                    }
                }
            })?;
        let factor_column = ColumnId(n_non_factor + fi as u32);
        // Collect term indices: walk design_test.terms looking for
        // DummyOf { column == factor_column }, in term order (= level order).
        let target_term_indices: Vec<u32> = design_test
            .terms
            .iter()
            .enumerate()
            .filter_map(|(i, term)| match term {
                DesignTerm::DummyOf { column, .. } if *column == factor_column => Some(i as u32),
                _ => None,
            })
            .collect();
        if target_term_indices.is_empty() {
            return Err(SpecError::PosthocFactorNotFitted {
                name: req.factor.clone(),
            });
        }
        out.push(PosthocSpec {
            factor_column,
            target_term_indices,
            posthoc_alpha: req.posthoc_alpha,
        });
    }
    Ok(out)
}

/// FULL synthetic-distribution name → integer code table — the single source
/// the Python and R ports read (via the `dist_codes` host bridge) so neither
/// keeps a hand-maintained copy. Codes 0–5 are the [`SyntheticKind`] decode arms
/// in [`scenario_to_contract`] (kept in sync there; code 1 `binary` is a reject
/// arm for scenario pools — a swapped binary column would be degenerate — but
/// stays in the table for variable-type name lookups); 97/98/99 are the
/// uploaded-data sentinels routed through the host frame path (no decode arm,
/// so they cannot be derived from the arms — they live only here).
pub const DIST_CODES: &[(&str, i32)] = &[
    ("normal", 0),
    ("binary", 1),
    ("right_skewed", 2),
    ("left_skewed", 3),
    ("high_kurtosis", 4),
    ("uniform", 5),
    ("uploaded_factor", 97),
    ("uploaded_binary", 98),
    ("uploaded_data", 99),
];

/// FULL residual-distribution name → integer code table — the canonical five
/// parameterless shapes, sharing codes with [`DIST_CODES`] (one code space;
/// code 1 `binary` has no residual meaning and is absent). The hosts validate
/// residual names against this table, so its names must match the arms of
/// `build_contract_residual`. The v1 aliases (`heavy_tailed`/`skewed`/`t`) are
/// dropped (pre-1.0 break, accepted).
pub const RESIDUAL_CODES: &[(&str, i32)] = &[
    ("normal", 0),
    ("right_skewed", 2),
    ("left_skewed", 3),
    ("high_kurtosis", 4),
    ("uniform", 5),
];

/// Random-effect distribution name → code table. The RE knob keeps its own
/// `normal`/`heavy_tailed`/`right_skewed` vocabulary (it is not the
/// [`RESIDUAL_CODES`] space); `heavy_tailed` realizes the t kernel. Matches
/// [`re_dist_from_code`].
pub const RE_DIST_CODES: &[(&str, i32)] =
    &[("normal", 0), ("heavy_tailed", 1), ("right_skewed", 2)];

fn codes_to_json(table: &[(&str, i32)]) -> String {
    let map: std::collections::BTreeMap<&str, i32> = table.iter().copied().collect();
    serde_json::to_string(&map).expect("static code table serializes to JSON")
}

/// JSON object `{name: code}` of [`DIST_CODES`] for the host bridges (Python
/// `json.loads`, R `jsonlite::fromJSON`). Object key order is irrelevant — hosts
/// look up by name.
pub fn dist_codes_json() -> String {
    codes_to_json(DIST_CODES)
}

/// JSON object `{name: code}` of [`RESIDUAL_CODES`] — see [`dist_codes_json`].
pub fn residual_codes_json() -> String {
    codes_to_json(RESIDUAL_CODES)
}

/// JSON object `{name: code}` of [`RE_DIST_CODES`] — see [`dist_codes_json`].
pub fn re_dist_codes_json() -> String {
    codes_to_json(RE_DIST_CODES)
}

/// Decode a random-effect distribution code (the `RE_DIST_CODES` space:
/// 0=normal, 1=heavy_tailed, 2=right_skewed) into a `ResidualDist`.
/// `heavy_tailed` realizes the t kernel (`HighKurtosis`).
fn re_dist_from_code(code: i32) -> Result<ResidualDist, SpecError> {
    match code {
        0 => Ok(ResidualDist::Normal),
        1 => Ok(ResidualDist::HighKurtosis),
        2 => Ok(ResidualDist::RightSkewed),
        other => Err(SpecError::UnknownResidualDist {
            name: format!("re_dist_code={other}"),
        }),
    }
}

/// Decode integer-coded scenario fields into typed contract values.
///
/// The `new_distributions` decode arms here must stay in sync with [`DIST_CODES`]
/// (synthetic codes 0–5).
fn scenario_to_contract(s: &ScenarioInput) -> Result<ContractScenario, SpecError> {
    let new_distributions = s
        .new_distributions
        .iter()
        .map(|&code| match code {
            0 => Ok(SyntheticKind::Normal),
            // `binary` (code 1) is rejected: the swap path carries no p, so a
            // swapped column would degenerate to a constant (singular X'X).
            // `normal` stays allowed — swap-to-normal is the identity, a
            // legitimate way to dilute the effective swap probability.
            1 => Err(SpecError::ScenarioBinarySwapUnsupported {
                name: s.name.clone(),
            }),
            2 => Ok(SyntheticKind::RightSkewed),
            3 => Ok(SyntheticKind::LeftSkewed),
            4 => Ok(SyntheticKind::HighKurtosis),
            5 => Ok(SyntheticKind::Uniform),
            other => Err(SpecError::UnknownResidualDist {
                name: format!("synthetic_code={other}"),
            }),
        })
        .collect::<Result<Vec<_>, _>>()?;
    // LME RE knobs: emit only when a non-default knob is present, so an
    // all-Gaussian/zero-jitter scenario stays `lme: None` (and thus
    // optimistic-eligible). The RE code lives in the RE_DIST_CODES space
    // (normal/heavy_tailed), not the RESIDUAL_CODES space.
    let lme = if s.random_effect_dist != 0 || s.icc_noise_sd != 0.0 {
        Some(LmeScenarioPerturbations {
            random_effect_dist: re_dist_from_code(s.random_effect_dist)?,
            random_effect_df: s.random_effect_df,
            icc_noise_sd: s.icc_noise_sd,
        })
    } else {
        None
    };
    Ok(ContractScenario {
        name: s.name.clone(),
        heterogeneity: s.heterogeneity,
        heteroskedasticity_ratio: s.heteroskedasticity_ratio,
        correlation_noise_sd: s.correlation_noise_sd,
        distribution_change_prob: s.distribution_change_prob,
        new_distributions,
        sampled_factor_proportions: s.sampled_factor_proportions,
        truth_start: s.truth_start,
        lme,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::*;
    use engine_contract::{EstimatorSpec, OutcomeKind};

    /// Production entry point with the plain continuous / OLS / unclustered
    /// arguments.
    fn build_ols_contracts(spec: &LinearSpec) -> Result<Vec<SimulationContract>, SpecError> {
        build_contract(spec, OutcomeKind::Continuous, None, None, 0.0, vec![])
    }

    /// scenario_to_contract decodes the RE-distribution code and emits
    /// `lme: Some(..)` only when a non-default RE knob is present (non-Normal
    /// dist OR non-zero ICC jitter); else `lme: None`.
    #[test]
    fn scenario_to_contract_wires_lme_knobs() {
        // Heavy-tailed REs + ICC jitter → Some, with code 1 (t) decoded.
        let sc = ScenarioInput {
            name: "realistic".into(),
            heterogeneity: 0.1,
            heteroskedasticity_ratio: 1.0,
            correlation_noise_sd: 0.0,
            distribution_change_prob: 0.0,
            new_distributions: vec![],
            sampled_factor_proportions: false,
            truth_start: false,
            random_effect_dist: 1, // t / heavy-tailed
            random_effect_df: 5.0,
            icc_noise_sd: 0.15,
        };
        let c = scenario_to_contract(&sc).unwrap();
        let lme = c.lme.expect("lme Some when RE knobs are non-default");
        assert_eq!(lme.random_effect_dist, ResidualDist::HighKurtosis);
        assert_eq!(lme.random_effect_df, 5.0);
        assert_eq!(lme.icc_noise_sd, 0.15);

        // Gaussian REs, zero ICC → None (keeps the run optimistic-eligible).
        let sc0 = ScenarioInput {
            name: "optimistic".into(),
            heterogeneity: 0.0,
            heteroskedasticity_ratio: 1.0,
            correlation_noise_sd: 0.0,
            distribution_change_prob: 0.0,
            new_distributions: vec![],
            sampled_factor_proportions: false,
            truth_start: false,
            random_effect_dist: 0,
            random_effect_df: 0.0,
            icc_noise_sd: 0.0,
        };
        assert!(scenario_to_contract(&sc0).unwrap().lme.is_none());
    }

    fn simple_spec() -> LinearSpec {
        LinearSpec {
            formula: "y = x1 + x2".into(),
            predictors: vec![
                PredictorSpec {
                    name: "x1".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
                PredictorSpec {
                    name: "x2".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
            ],
            effects: vec![
                EffectAssignment {
                    name: "x1".into(),
                    size: 0.5,
                },
                EffectAssignment {
                    name: "x2".into(),
                    size: 0.3,
                },
            ],
            correlations: vec![],
            alpha: 0.05,
            correction: Correction::None,
            targets: vec!["overall".into()],
            heteroskedasticity: HeteroskedasticityInput::default(),
            residual: ResidualSpec::default(),
            max_failed_fraction: 0.1,
            scenarios: vec![],
            test_formula: None,
            report_overall: false,
            contrast_pairs: vec![],
            posthoc_requests: vec![],
            upload: None,
            cluster_level_vars: vec![],
            wald_se: Default::default(),
            df_method: Default::default(),
            nagq: 1,
        }
    }

    #[test]
    fn df_method_threads_from_input_to_contract() {
        // Threads the non-default value, so a builder that ignored the field
        // and emitted the default would fail here.
        let mut spec = simple_spec();
        spec.df_method = engine_contract::DfMethod::Asymptotic;
        let mut contracts = build_ols_contracts(&spec).unwrap();
        let c = contracts.pop().unwrap();
        assert_eq!(c.df_method, engine_contract::DfMethod::Asymptotic);
    }

    #[test]
    fn report_overall_appends_joint_with_all_non_intercept_terms() {
        let mut spec = simple_spec();
        spec.report_overall = true;
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        // design_test has 3 terms (Const, x1, x2), so non-intercept positions
        // are {1, 2}. We expect: 2 Marginals + 1 Joint.
        assert_eq!(c.test.targets.len(), 3);
        let joint = c
            .test
            .targets
            .iter()
            .find_map(|t| match t {
                TestTarget::Joint { terms } => Some(terms.clone()),
                _ => None,
            })
            .expect("Joint emitted for report_overall");
        assert_eq!(joint, vec![1, 2]);
        c.validate().unwrap();
    }

    #[test]
    fn report_overall_alone_is_valid_with_no_marginals() {
        // Regression: checking only "overall" (empty per-effect target list, as the
        // app sends when only the omnibus box is ticked) used to be rejected with
        // `target '(empty)'` because the empty-target guard fired before the Joint
        // was appended. The omnibus is a first-class target — the run is valid and
        // emits a lone Joint.
        let mut spec = simple_spec();
        spec.targets = vec![]; // no per-effect/marginal/contrast tests
        spec.report_overall = true;
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        assert_eq!(c.test.targets.len(), 1);
        assert!(matches!(
            c.test.targets.first(),
            Some(TestTarget::Joint { .. })
        ));
        c.validate().unwrap();
    }

    #[test]
    fn report_overall_alone_on_one_predictor_emits_one_term_joint() {
        // A one-predictor overall test is a one-term Joint (the overall F, equal
        // to the marginal t²), not an empty target list.
        let mut spec = simple_spec();
        spec.formula = "y = x1".into();
        spec.predictors.truncate(1);
        spec.effects.truncate(1);
        spec.targets = vec![];
        spec.report_overall = true;
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        assert!(matches!(
            c.test.targets.as_slice(),
            [TestTarget::Joint { terms }] if terms.len() == 1
        ));
        c.validate().unwrap();
    }

    #[test]
    fn no_targets_and_no_overall_still_errors_empty() {
        // The single end-of-function guard must still reject a run with nothing to
        // test: no marginals, no contrasts, no posthoc, and no omnibus.
        let mut spec = simple_spec();
        spec.targets = vec![];
        spec.report_overall = false;
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(
            matches!(&err, SpecError::UnknownTarget { name } if name == "(empty)"),
            "expected UnknownTarget '(empty)', got {err:?}"
        );
    }

    #[test]
    fn report_overall_with_test_formula_uses_design_test_terms() {
        // When test_formula trims the model, the omnibus Joint must cover the
        // *test* design's non-intercept positions, not the generation design's.
        let mut spec = simple_spec();
        spec.formula = "y = x1 + x2 + x3".into();
        spec.predictors.push(PredictorSpec {
            name: "x3".into(),
            pinned: false,
            kind: VarKind::Normal,
        });
        spec.effects.push(EffectAssignment {
            name: "x3".into(),
            size: 0.2,
        });
        spec.report_overall = true;
        spec.test_formula = Some("y = x1 + x2".into());
        spec.targets = vec!["x1".into()];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        // design_test is (Const, x1, x2) → Joint over {1, 2}, not the
        // generation design's {1, 2, 3}.
        assert_eq!(
            c.test.targets,
            vec![
                TestTarget::Marginal { term: 1 },
                TestTarget::Joint { terms: vec![1, 2] },
            ]
        );

        // A test design with one non-intercept term emits a one-term Joint.
        spec.test_formula = Some("y = x1".into());
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        assert_eq!(
            c.test.targets,
            vec![
                TestTarget::Marginal { term: 1 },
                TestTarget::Joint { terms: vec![1] },
            ]
        );
    }

    #[test]
    fn test_formula_drops_term_from_design_test_but_not_design_generation() {
        let mut spec = simple_spec();
        // Generation = "y = x1 + x2", test_formula = "y = x1" → design_test
        // has Const + Direct{0}; design_generation still has all three terms.
        spec.test_formula = Some("y = x1".into());
        spec.targets = vec!["x1".into()];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        assert_eq!(c.design_generation.terms.len(), 3);
        let dt = c
            .design_test
            .as_ref()
            .expect("design_test Some when test_formula set");
        assert_eq!(dt.terms.len(), 2);
        assert!(matches!(dt.terms[0], DesignTerm::Const));
        assert!(matches!(
            dt.terms[1],
            DesignTerm::Direct { column } if column == ColumnId(0)
        ));
        // β layout unchanged — coefficients still reference the full design.
        assert_eq!(c.outcome.coefficients, vec![0.0, 0.5, 0.3]);
    }

    #[test]
    fn test_formula_rejects_predictor_not_in_generation() {
        let mut spec = simple_spec();
        spec.test_formula = Some("y = z".into()); // z is not in spec.predictors
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(matches!(err, SpecError::TestFormulaPredictorMissing { .. }));
    }

    #[test]
    fn test_formula_with_factor_remaps_to_generation_column_ids() {
        let mut spec = simple_spec();
        spec.formula = "y = x1 + group".into();
        spec.predictors = vec![
            PredictorSpec {
                name: "x1".into(),
                pinned: false,
                kind: VarKind::Normal,
            },
            PredictorSpec {
                name: "group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    proportions: vec![0.4, 0.3, 0.3],
                    reference: "A".into(),
                    sampled_proportions: None,
                },
            },
        ];
        spec.effects = vec![
            EffectAssignment {
                name: "x1".into(),
                size: 0.5,
            },
            EffectAssignment {
                name: "group[B]".into(),
                size: 0.2,
            },
            EffectAssignment {
                name: "group[C]".into(),
                size: 0.4,
            },
        ];
        spec.targets = vec!["group[B]".into(), "group[C]".into()];
        spec.test_formula = Some("y = group".into());
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        // design_test: Const + DummyOf{group, 1} + DummyOf{group, 2}
        let dt = c
            .design_test
            .as_ref()
            .expect("design_test Some when test_formula set");
        assert_eq!(dt.terms.len(), 3);
        assert!(matches!(
            dt.terms[1],
            DesignTerm::DummyOf { column, level_index: 1 } if column == ColumnId(1)
        ));
        assert!(matches!(
            dt.terms[2],
            DesignTerm::DummyOf { column, level_index: 2 } if column == ColumnId(1)
        ));
        // Targets index into design_test.terms. For the test design
        // [Const, DummyOf{group,1}, DummyOf{group,2}], the dummies sit at
        // positions 1 and 2.
        let targets: Vec<_> = c
            .test
            .targets
            .iter()
            .map(|t| match t {
                TestTarget::Marginal { term } => *term,
                _ => panic!("unexpected joint"),
            })
            .collect();
        assert_eq!(targets, vec![1, 2]);
    }

    #[test]
    fn build_contract_accepts_outcome_kind_intercept_clusters() {
        use engine_contract::{ClusterSizing, ClusterSpec};
        let lspec = simple_spec();
        let c = build_contract(&lspec, OutcomeKind::Binary, None, None, -0.5, vec![])
            .expect("build_contract")
            .pop()
            .unwrap();
        assert_eq!(c.outcome.kind, OutcomeKind::Binary);
        assert_eq!(c.estimator, EstimatorSpec::Glm);
        assert!((c.outcome.intercept - (-0.5)).abs() < 1e-12);
        assert!(c.generation.cluster.is_none());

        let c_mle = build_contract(
            &lspec,
            OutcomeKind::Continuous,
            None,
            Some(EstimatorSpec::Mle),
            0.0,
            vec![ClusterSpec {
                sizing: ClusterSizing::FixedClusters { n_clusters: 20 },
                tau_squared: 0.3,
                slopes: vec![],
                extra_groupings: vec![],
            }],
        )
        .expect("build_contract mle")
        .pop()
        .unwrap();
        assert_eq!(c_mle.estimator, EstimatorSpec::Mle);
        assert_eq!(
            c_mle.generation.cluster.as_ref().unwrap().sizing,
            ClusterSizing::FixedClusters { n_clusters: 20 }
        );
    }

    #[test]
    fn build_contract_rejects_cluster_count_gt_one() {
        use engine_contract::{ClusterSizing, ClusterSpec};
        let lspec = simple_spec();
        let err = build_contract(
            &lspec,
            OutcomeKind::Continuous,
            None,
            Some(EstimatorSpec::Mle),
            0.0,
            vec![
                ClusterSpec {
                    sizing: ClusterSizing::FixedClusters { n_clusters: 20 },
                    tau_squared: 0.3,
                    slopes: vec![],
                    extra_groupings: vec![],
                },
                ClusterSpec {
                    sizing: ClusterSizing::FixedClusters { n_clusters: 30 },
                    tau_squared: 0.2,
                    slopes: vec![],
                    extra_groupings: vec![],
                },
            ],
        )
        .unwrap_err();
        assert!(matches!(err, SpecError::ClusterFamilyMismatch));
    }

    #[test]
    fn build_contract_rejects_mle_without_cluster() {
        let lspec = simple_spec();
        let err = build_contract(
            &lspec,
            OutcomeKind::Continuous,
            None,
            Some(EstimatorSpec::Mle),
            0.0,
            vec![],
        )
        .unwrap_err();
        assert!(matches!(err, SpecError::ClusterFamilyMismatch));
    }

    #[test]
    fn build_contract_accepts_logit_with_scenario_heterogeneity() {
        // Gate-removal regression: binary + heterogeneity (β-jitter as
        // log-odds heterogeneity) is a supported combination. Heterogeneity
        // is scenario-only — assert the scenario knob lands on the wire.
        let mut spec = simple_spec();
        spec.scenarios = vec![ScenarioInput {
            name: "het".into(),
            heterogeneity: 0.2,
            heteroskedasticity_ratio: 1.0,
            correlation_noise_sd: 0.0,
            distribution_change_prob: 0.0,
            new_distributions: vec![],
            sampled_factor_proportions: false,
            truth_start: false,
            random_effect_dist: 0,
            random_effect_df: 0.0,
            icc_noise_sd: 0.0,
        }];
        let contracts = build_contract(&spec, OutcomeKind::Binary, None, None, -0.5, vec![])
            .expect("binary with scenario heterogeneity>0 should validate");
        assert_eq!(contracts[0].scenario.heterogeneity, 0.2);
    }

    #[test]
    fn build_contract_rejects_random_slopes() {
        // The implicit-intercept form (x1|g) parses to a Slope too, so the
        // builder rejects it identically (not earlier as a FormulaSyntax error).
        for formula in ["y ~ x1 + x2 + (1+x1|g)", "y ~ x1 + x2 + (x1|g)"] {
            let mut spec = simple_spec();
            spec.formula = formula.into();
            let err = build_contract(&spec, OutcomeKind::Continuous, None, None, 0.0, vec![])
                .unwrap_err();
            assert!(
                matches!(err, SpecError::RandomSlopesUnsupported),
                "{formula}: {err:?}"
            );
        }
    }

    #[test]
    fn build_contract_accepts_random_intercept() {
        let mut spec = simple_spec();
        spec.formula = "y ~ x1 + x2 + (1|g)".into();
        let c = build_contract(
            &spec,
            OutcomeKind::Continuous,
            None,
            Some(EstimatorSpec::Mle),
            0.0,
            vec![engine_contract::ClusterSpec {
                sizing: engine_contract::ClusterSizing::FixedClusters { n_clusters: 20 },
                tau_squared: 0.3,
                slopes: vec![],
                extra_groupings: vec![],
            }],
        )
        .expect("intercept-only RE should be accepted")
        .pop()
        .unwrap();
        // Cluster survived onto the generation spec — a mutation that drops it
        // from `build_contract_with_skeleton` would pass the `expect` but fail here.
        assert!(
            c.generation.cluster.is_some(),
            "cluster must be set on generation"
        );
        // Estimator coupling: Mle was stated explicitly and must land on the wire.
        assert_eq!(c.estimator, EstimatorSpec::Mle);
    }

    /// A clustered GLM fits random slopes, so its test_formula is held to the
    /// same rule as a linear mixed model's.
    #[test]
    fn build_contract_rejects_glmm_test_formula_dropping_slope_variable() {
        let cluster = engine_contract::ClusterSpec {
            sizing: engine_contract::ClusterSizing::FixedClusters { n_clusters: 20 },
            tau_squared: 0.3,
            slopes: vec![engine_contract::SlopeTerm {
                column: ColumnId(1),
                variance: 0.2,
                corr_with_intercept: 0.0,
                corr_with: vec![],
            }],
            extra_groupings: vec![],
        };
        let mut spec = simple_spec();
        spec.test_formula = Some("y = x1".into());
        spec.targets = vec!["x1".into()];
        let err = build_contract(
            &spec,
            OutcomeKind::Binary,
            None,
            Some(EstimatorSpec::Glm),
            0.0,
            vec![cluster],
        )
        .unwrap_err();
        assert!(
            matches!(&err, SpecError::TestFormulaDropsSlopeVariable { name } if name == "x2"),
            "{err:?}"
        );
    }

    /// A random slope on a predictor that only enters through an interaction
    /// has no fitted column to sit on, and is refused with its name.
    #[test]
    fn build_contract_rejects_slope_on_interaction_only_predictor() {
        let cluster = engine_contract::ClusterSpec {
            sizing: engine_contract::ClusterSizing::FixedClusters { n_clusters: 20 },
            tau_squared: 0.3,
            slopes: vec![engine_contract::SlopeTerm {
                column: ColumnId(1),
                variance: 0.2,
                corr_with_intercept: 0.0,
                corr_with: vec![],
            }],
            extra_groupings: vec![],
        };
        let mut spec = simple_spec();
        spec.formula = "y = x1 + x1:x2".into();
        spec.effects[1].name = "x1:x2".into();
        spec.targets = vec!["x1".into()];
        let err = build_contract(
            &spec,
            OutcomeKind::Continuous,
            None,
            Some(EstimatorSpec::Mle),
            0.0,
            vec![cluster],
        )
        .unwrap_err();
        assert!(
            matches!(&err, SpecError::SlopeVariableNoMainEffect { name } if name == "x2"),
            "{err:?}"
        );
    }

    /// A test_formula that leaves out a random-slope variable is refused with
    /// the variable's name, for a slope on the primary grouping and on an extra
    /// grouping alike; one that keeps it builds.
    #[test]
    fn build_contract_rejects_test_formula_dropping_slope_variable() {
        let slope_on_x2 = || engine_contract::SlopeTerm {
            column: ColumnId(1),
            variance: 0.2,
            corr_with_intercept: 0.0,
            corr_with: vec![],
        };
        let primary = engine_contract::ClusterSpec {
            sizing: engine_contract::ClusterSizing::FixedClusters { n_clusters: 20 },
            tau_squared: 0.3,
            slopes: vec![slope_on_x2()],
            extra_groupings: vec![],
        };
        let mut on_extra = primary.clone();
        on_extra.slopes = vec![];
        on_extra.extra_groupings = vec![engine_contract::GroupingSpec {
            relation: engine_contract::GroupingRelation::Crossed { n_clusters: 8 },
            tau_squared: 0.1,
            slopes: vec![slope_on_x2()],
        }];
        let build = |test_formula: &str, cluster: &engine_contract::ClusterSpec| {
            let mut spec = simple_spec();
            spec.test_formula = Some(test_formula.into());
            spec.targets = vec!["x1".into()];
            build_contract(
                &spec,
                OutcomeKind::Continuous,
                None,
                Some(EstimatorSpec::Mle),
                0.0,
                vec![cluster.clone()],
            )
        };
        for cluster in [&primary, &on_extra] {
            let err = build("y = x1", cluster).unwrap_err();
            assert!(
                matches!(&err, SpecError::TestFormulaDropsSlopeVariable { name } if name == "x2"),
                "{err:?}"
            );
            assert!(
                err.to_string().contains("keep 'x2' in test_formula"),
                "{err}"
            );
            let mut keep = simple_spec();
            keep.test_formula = Some("y = x2".into());
            keep.targets = vec!["x2".into()];
            build_contract(
                &keep,
                OutcomeKind::Continuous,
                None,
                Some(EstimatorSpec::Mle),
                0.0,
                vec![cluster.clone()],
            )
            .expect("a test_formula that keeps the slope variable builds");
        }
    }

    /// A named df_method test the design does not admit stops with a user
    /// error naming `auto`, for every port alike: `between_within` with a
    /// crossed grouping (LMM and GLMM), `satterthwaite` on a GLMM. `auto`
    /// builds both designs.
    #[test]
    fn build_contract_rejects_df_method_not_defined_on_design() {
        use engine_contract::{ContractError, DfMethod};
        let single = engine_contract::ClusterSpec::intercept_only(
            engine_contract::ClusterSizing::FixedClusters { n_clusters: 20 },
            0.3,
        );
        let mut crossed = single.clone();
        crossed.extra_groupings = vec![engine_contract::GroupingSpec {
            relation: engine_contract::GroupingRelation::Crossed { n_clusters: 8 },
            tau_squared: 0.1,
            slopes: vec![],
        }];
        let build =
            |df_method: DfMethod, kind: OutcomeKind, cluster: &engine_contract::ClusterSpec| {
                let mut spec = simple_spec();
                spec.df_method = df_method;
                build_contract(&spec, kind, None, None, 0.0, vec![cluster.clone()])
            };
        for (kind, lmm) in [
            (OutcomeKind::Continuous, true),
            (OutcomeKind::Binary, false),
        ] {
            let err = build(DfMethod::BetweenWithin, kind, &crossed).unwrap_err();
            assert!(
                matches!(
                    &err,
                    SpecError::DfMethodNotDefined(ContractError::BetweenWithinNeedsSingleGrouping {
                        lmm: l
                    }) if *l == lmm
                ),
                "{kind:?}: {err:?}"
            );
            assert!(err.to_string().contains("auto"), "{err}");
            build(DfMethod::Auto, kind, &crossed).expect("auto builds a crossed design");
        }
        let err = build(DfMethod::Satterthwaite, OutcomeKind::Binary, &single).unwrap_err();
        assert!(
            matches!(
                &err,
                SpecError::DfMethodNotDefined(ContractError::SatterthwaiteNeedsLmm)
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("auto"), "{err}");
        build(DfMethod::Satterthwaite, OutcomeKind::Continuous, &single)
            .expect("satterthwaite builds an LMM");
    }

    fn intercept_cluster() -> engine_contract::ClusterSpec {
        engine_contract::ClusterSpec::intercept_only(
            engine_contract::ClusterSizing::FixedClusters { n_clusters: 20 },
            0.3,
        )
    }

    /// test_formula takes fixed effects only: a random intercept, a random
    /// slope and a nested term are each refused with the term as written; a
    /// fixed-only test_formula builds.
    #[test]
    fn build_contract_refuses_random_effect_in_test_formula() {
        let build = |test_formula: &str| {
            let mut spec = simple_spec();
            spec.test_formula = Some(test_formula.into());
            spec.targets = vec!["x1".into()];
            build_contract(
                &spec,
                OutcomeKind::Continuous,
                None,
                None,
                0.0,
                vec![intercept_cluster()],
            )
        };
        for (test_formula, term) in [
            ("y = x1 + (1|g)", "(1|g)"),
            ("y = x1 + (1 + x1|g)", "(1 + x1|g)"),
            ("y = x1 + (1|a/b)", "(1|a/b)"),
        ] {
            let err = build(test_formula).unwrap_err();
            assert!(
                matches!(&err, SpecError::TestFormulaRandomEffect { term: t } if t == term),
                "{test_formula}: {err:?}"
            );
            assert_eq!(
                err.to_string(),
                format!(
                    "test_formula sets the fixed effects of the test model only; the test model \
                     keeps the model's random effects. Remove '{term}' from test_formula"
                )
            );
        }
        build("y = x1").expect("a fixed-only test_formula builds");
    }

    /// Post-hoc requests are refused on an LMM, a GLMM and an unclustered GLM,
    /// and named contrasts on an LMM and a GLMM, with a message naming the
    /// request and the factor's dummies. OLS builds both; the unclustered GLM
    /// builds the contrast.
    #[test]
    fn build_contract_refuses_posthoc_and_contrast_outside_ols() {
        let mut contrast = anova_3level_spec();
        contrast.posthoc_requests = vec![];
        contrast.contrast_pairs = vec![("dose_group[mid]".into(), "dose_group[high]".into())];
        let dummies = "dose_group[mid], dose_group[high]";
        let cases = [
            (
                OutcomeKind::Continuous,
                vec![intercept_cluster()],
                "a mixed model",
            ),
            (
                OutcomeKind::Binary,
                vec![intercept_cluster()],
                "a mixed model",
            ),
            (OutcomeKind::Binary, vec![], "a binary or count model"),
        ];
        for (kind, clusters, model) in cases {
            let err = build_contract(
                &anova_3level_spec(),
                kind,
                None,
                None,
                0.0,
                clusters.clone(),
            )
            .unwrap_err();
            assert!(
                matches!(&err, SpecError::PosthocRequiresOls { model: m, example }
                    if m == model && example == dummies),
                "{kind:?}: {err:?}"
            );
            assert_eq!(
                err.to_string(),
                format!(
                    "post-hoc comparisons ('all-contrasts') are available for OLS models only; \
                     this model is {model}. Test the factor's dummies instead, e.g. \
                     target_test = '{dummies}'"
                )
            );
            if clusters.is_empty() {
                build_contract(&contrast, kind, None, None, 0.0, clusters)
                    .expect("an unclustered GLM builds a named contrast");
                continue;
            }
            let err = build_contract(&contrast, kind, None, None, 0.0, clusters).unwrap_err();
            assert!(
                matches!(&err, SpecError::ContrastOnMixedModel { contrast: c, example }
                    if c == "dose_group[mid] vs dose_group[high]" && example == dummies),
                "{kind:?}: {err:?}"
            );
            assert!(
                err.to_string().starts_with(
                    "contrasts ('dose_group[mid] vs dose_group[high]') are available for \
                     linear, binary and count models, not for mixed models"
                ),
                "{err}"
            );
        }
        build_ols_contracts(&anova_3level_spec()).expect("OLS builds a post-hoc request");
        build_ols_contracts(&contrast).expect("OLS builds a named contrast");
    }

    /// A contract rule the user's input broke reaches the host as a user
    /// error with the contract's own message; a wiring fault stays internal.
    #[test]
    fn contract_validation_failure_is_classified() {
        use engine_contract::{ContractError, SlopeTerm};
        let slope = |column: u32, corr_with: Vec<f64>| SlopeTerm {
            column: ColumnId(column),
            variance: 0.2,
            corr_with_intercept: 0.9,
            corr_with,
        };
        let build = |slopes: Vec<SlopeTerm>| {
            let mut cluster = intercept_cluster();
            cluster.slopes = slopes;
            build_contract(
                &simple_spec(),
                OutcomeKind::Continuous,
                None,
                None,
                0.0,
                vec![cluster],
            )
        };
        // Intercept correlation 0.9 with two uncorrelated slopes: not PSD.
        let err = build(vec![slope(0, vec![]), slope(1, vec![0.0])]).unwrap_err();
        assert!(
            matches!(
                &err,
                SpecError::ContractRule(ContractError::SlopeCovarianceNotPSD)
            ),
            "{err:?}"
        );
        assert_eq!(
            err.to_string(),
            ContractError::SlopeCovarianceNotPSD.to_string()
        );
        assert!(!err.to_string().contains("internal"), "{err}");
        // A slope on a column the design does not have is a port bug.
        let err = build(vec![slope(99, vec![])]).unwrap_err();
        assert!(
            matches!(&err, SpecError::InternalContractValidate(msg)
                if msg.contains("ColumnId(99) out of range")),
            "{err:?}"
        );
    }

    // ── Contrast routing tests ────────────────────────────────────────────────

    /// Build a 3-level factor spec for contrast routing tests.
    /// Factor "group" has levels ["A", "B", "C"], reference "A".
    /// Effect names: ["group[B]", "group[C]"].
    fn contrast_spec_base() -> LinearSpec {
        LinearSpec {
            formula: "y = group".into(),
            predictors: vec![PredictorSpec {
                name: "group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    proportions: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                    reference: "A".into(),
                    sampled_proportions: None,
                },
            }],
            effects: vec![
                EffectAssignment {
                    name: "group[B]".into(),
                    size: 0.3,
                },
                EffectAssignment {
                    name: "group[C]".into(),
                    size: 0.5,
                },
            ],
            correlations: vec![],
            alpha: 0.05,
            correction: Correction::None,
            targets: vec!["overall".into()],
            heteroskedasticity: HeteroskedasticityInput::default(),
            residual: ResidualSpec::default(),
            max_failed_fraction: 0.1,
            scenarios: vec![],
            test_formula: None,
            report_overall: false,
            contrast_pairs: vec![],
            posthoc_requests: vec![],
            upload: None,
            cluster_level_vars: vec![],
            wald_se: Default::default(),
            df_method: Default::default(),
            nagq: 1,
        }
    }

    /// An unrecognised name in a contrast pair must produce an
    /// UnknownContrastName error.
    #[test]
    fn unknown_contrast_name_errors() {
        let mut spec = contrast_spec_base();
        spec.targets = vec![];
        spec.contrast_pairs = vec![("group[B]".into(), "group[NONEXISTENT]".into())];
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(
            matches!(err, SpecError::UnknownContrastName { .. }),
            "expected UnknownContrastName, got: {err:?}"
        );
    }

    // Empty correlation pairs yield Correlations::Identity; non-empty pairs
    // yield Correlations::Matrix whose continuous_columns list the non-factor
    // column IDs.
    #[test]
    fn empty_corr_is_identity_nonempty_is_matrix() {
        let c = build_ols_contracts(&simple_spec()).unwrap().pop().unwrap();
        assert!(matches!(c.generation.correlations, Correlations::Identity));

        let mut spec = simple_spec();
        spec.correlations = vec![CorrelationPair {
            a: "x1".into(),
            b: "x2".into(),
            value: 0.3,
        }];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        match c.generation.correlations {
            Correlations::Matrix {
                continuous_columns, ..
            } => {
                assert_eq!(continuous_columns, vec![ColumnId(0), ColumnId(1)]);
            }
            other => panic!("expected Matrix, got {other:?}"),
        }
    }

    /// The engine codes a factor's reference as level 0: a non-first declared
    /// reference moves to the front of the proportions, and the remaining levels
    /// keep their declared order as dummies 1, 2, ….
    #[test]
    fn non_first_reference_is_engine_level_zero() {
        let mut spec = contrast_spec_base();
        let VarKind::Factor {
            proportions,
            reference,
            ..
        } = &mut spec.predictors[0].kind
        else {
            unreachable!()
        };
        *proportions = vec![0.6, 0.2, 0.2];
        *reference = "B".into();
        spec.effects = vec![
            EffectAssignment {
                name: "group[A]".into(),
                size: 0.3,
            },
            EffectAssignment {
                name: "group[C]".into(),
                size: 0.5,
            },
        ];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        match &c.generation.columns[0] {
            ColumnSpec::FactorSynthetic { proportions, .. } => {
                assert_eq!(proportions, &vec![0.2, 0.6, 0.2])
            }
            other => panic!("expected FactorSynthetic, got {other:?}"),
        }
        // group[A] is dummy level 1, group[C] dummy level 2.
        assert_eq!(
            c.design_generation.terms[1],
            DesignTerm::DummyOf {
                column: ColumnId(0),
                level_index: 1
            }
        );
        assert_eq!(c.outcome.coefficients, vec![0.0, 0.3, 0.5]);
    }

    /// An uploaded factor's frame codes (which index its labels) are rewritten
    /// to engine codes, so the declared reference B becomes code 0.
    #[test]
    fn uploaded_factor_codes_follow_declared_reference() {
        let mut spec = contrast_spec_base();
        let VarKind::Factor { reference, .. } = &mut spec.predictors[0].kind else {
            unreachable!()
        };
        *reference = "B".into();
        spec.effects = vec![
            EffectAssignment {
                name: "group[A]".into(),
                size: 0.3,
            },
            EffectAssignment {
                name: "group[C]".into(),
                size: 0.5,
            },
        ];
        spec.upload = Some(UploadInput {
            mode: UploadMode::Partial,
            n_rows: 4,
            columns: vec![UploadColumn {
                name: "group".into(),
                col_type: UploadColumnType::Factor,
                // Frame codes index labels: A, A, B, C.
                values: vec![0.0, 0.0, 1.0, 2.0],
                labels: vec!["A".into(), "B".into(), "C".into()],
            }],
        });
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        match &c.generation.columns[0] {
            ColumnSpec::FactorFromFrame { proportions, .. } => {
                assert_eq!(proportions, &vec![0.25, 0.5, 0.25])
            }
            other => panic!("expected FactorFromFrame, got {other:?}"),
        }
        // Engine codes: B = 0, A = 1, C = 2.
        let frame = c.generation.uploaded_frame.as_ref().unwrap();
        assert_eq!(frame.data, vec![1.0, 1.0, 0.0, 2.0]);
    }

    // A contrast pair where both sides are the reference level is a degenerate
    // no-op and emits no target entry.
    #[test]
    fn contrast_pair_both_reference_emits_no_target() {
        let mut spec = contrast_spec_base();
        // Keep one ordinary target so the build doesn't fail on empty targets,
        // then confirm the both-reference contrast adds nothing of its own.
        spec.targets = vec!["group[B]".into()];
        spec.contrast_pairs = vec![("group[A]".into(), "group[A]".into())];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        // Only the single marginal from `targets`; the both-reference contrast
        // contributed no target.
        assert_eq!(c.test.targets.len(), 1);
        assert!(matches!(c.test.targets[0], TestTarget::Marginal { .. }));
    }

    // Contrast pairs and `targets` are additive — both are emitted into
    // test.targets, not mutually exclusive.
    #[test]
    fn contrast_pairs_and_targets_are_additive() {
        let mut spec = contrast_spec_base();
        spec.targets = vec!["group[B]".into()];
        spec.contrast_pairs = vec![("group[B]".into(), "group[C]".into())];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        // The marginal from `targets` (group[B] → term 1) plus the contrast from
        // `contrast_pairs` (group[B] → positive 1, group[C] → negative 2).
        assert_eq!(
            c.test.targets,
            vec![
                TestTarget::Marginal { term: 1 },
                TestTarget::Contrast {
                    positive: 1,
                    negative: 2
                },
            ]
        );
    }

    // The skeleton is β-column-aligned, NOT effect/formula-term order: a factor
    // sandwiched between two continuous predictors must have its dummies placed
    // AFTER both continuous columns (intercept, x1, x2, group[B], group[C]),
    // even though the formula order is x1, group, x2. Length must equal the
    // design's term count so `skeleton[target_index]` is always in range.
    #[test]
    fn build_effect_skeleton_is_beta_column_aligned() {
        let spec = LinearSpec {
            formula: "y = x1 + group + x2".into(),
            predictors: vec![
                PredictorSpec {
                    name: "x1".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
                PredictorSpec {
                    name: "group".into(),
                    pinned: false,
                    kind: VarKind::Factor {
                        levels: vec!["A".into(), "B".into(), "C".into()],
                        proportions: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                        reference: "A".into(),
                        sampled_proportions: None,
                    },
                },
                PredictorSpec {
                    name: "x2".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
            ],
            effects: vec![
                EffectAssignment {
                    name: "x1".into(),
                    size: 0.5,
                },
                EffectAssignment {
                    name: "group[B]".into(),
                    size: 0.3,
                },
                EffectAssignment {
                    name: "group[C]".into(),
                    size: 0.4,
                },
                EffectAssignment {
                    name: "x2".into(),
                    size: 0.2,
                },
            ],
            targets: vec!["overall".into()],
            ..simple_spec()
        };
        let (contracts, skeleton) = build_linear_contract_with_skeleton(&spec).unwrap();
        assert_eq!(
            skeleton,
            vec![
                EffectDescriptor::Intercept,
                EffectDescriptor::Continuous {
                    predictor: "x1".into()
                },
                EffectDescriptor::Continuous {
                    predictor: "x2".into()
                },
                EffectDescriptor::FactorLevel {
                    factor: "group".into(),
                    level: 1
                },
                EffectDescriptor::FactorLevel {
                    factor: "group".into(),
                    level: 2
                },
            ]
        );
        // One descriptor per β-column / design term.
        assert_eq!(skeleton.len(), contracts[0].design_generation.terms.len());
    }

    // When a test_formula trims the model, the skeleton is built from the TEST
    // design, so `skeleton[target_term]` names the fitted effect. Here the test
    // model keeps only `group`, so the skeleton is [Intercept, group[B], group[C]]
    // and the marginal targets (terms 1, 2) index straight into it.
    #[test]
    fn build_effect_skeleton_follows_test_formula_design() {
        let mut spec = simple_spec();
        spec.formula = "y = x1 + group".into();
        spec.predictors = vec![
            PredictorSpec {
                name: "x1".into(),
                pinned: false,
                kind: VarKind::Normal,
            },
            PredictorSpec {
                name: "group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    proportions: vec![0.4, 0.3, 0.3],
                    reference: "A".into(),
                    sampled_proportions: None,
                },
            },
        ];
        spec.effects = vec![
            EffectAssignment {
                name: "x1".into(),
                size: 0.5,
            },
            EffectAssignment {
                name: "group[B]".into(),
                size: 0.2,
            },
            EffectAssignment {
                name: "group[C]".into(),
                size: 0.4,
            },
        ];
        spec.targets = vec!["group[B]".into(), "group[C]".into()];
        spec.test_formula = Some("y = group".into());
        let (contracts, skeleton) = build_linear_contract_with_skeleton(&spec).unwrap();
        // The generation skeleton still names every generated term, in
        // design_generation order: [Const, Direct x1, group[B], group[C]].
        let generation = generation_skeleton(&spec).unwrap();
        assert_eq!(generation.len(), contracts[0].design_generation.terms.len());
        assert_eq!(
            generation[1],
            EffectDescriptor::Continuous {
                predictor: "x1".into()
            }
        );
        assert!(matches!(
            contracts[0].design_generation.terms[1],
            DesignTerm::Direct { .. }
        ));
        assert_eq!(
            skeleton,
            vec![
                EffectDescriptor::Intercept,
                EffectDescriptor::FactorLevel {
                    factor: "group".into(),
                    level: 1
                },
                EffectDescriptor::FactorLevel {
                    factor: "group".into(),
                    level: 2
                },
            ]
        );
        // Marginal targets index design_test.terms == skeleton positions.
        for t in &contracts[0].test.targets {
            if let TestTarget::Marginal { term } = t {
                assert!((*term as usize) < skeleton.len());
                assert!(matches!(
                    skeleton[*term as usize],
                    EffectDescriptor::FactorLevel { .. }
                ));
            }
        }
    }

    // `y ~ x:z` generates x and z but fits only the interaction, as R's
    // `lm(y ~ x:z)` does: the fitted design and its skeleton hold the intercept
    // and x:z, so the omnibus test has 1 numerator df. The generation skeleton
    // still names the effectless x and z columns after themselves.
    #[test]
    fn interaction_only_predictors_are_generated_but_not_fitted() {
        let mut spec = simple_spec();
        spec.formula = "y = x:z".into();
        spec.predictors = ["x", "z"]
            .iter()
            .map(|n| PredictorSpec {
                name: (*n).into(),
                pinned: false,
                kind: VarKind::Normal,
            })
            .collect();
        spec.effects = vec![EffectAssignment {
            name: "x:z".into(),
            size: 0.3,
        }];
        spec.targets = vec!["x:z".into()];
        spec.report_overall = true;
        let (contracts, skeleton) = build_linear_contract_with_skeleton(&spec).unwrap();
        let c = &contracts[0];
        assert_eq!(c.design_generation.terms.len(), 4);
        assert_eq!(c.outcome.coefficients, vec![0.0, 0.0, 0.0, 0.3]);
        let fitted = c
            .design_test
            .as_ref()
            .expect("x and z are left out of the fit");
        assert_eq!(
            fitted.terms,
            vec![
                DesignTerm::Const,
                DesignTerm::Interaction {
                    components: vec![
                        DesignTerm::Direct {
                            column: ColumnId(0)
                        },
                        DesignTerm::Direct {
                            column: ColumnId(1)
                        },
                    ]
                },
            ]
        );
        assert_eq!(
            c.test.targets,
            vec![
                TestTarget::Marginal { term: 1 },
                TestTarget::Joint { terms: vec![1] },
            ]
        );
        let cont = |p: &str| EffectDescriptor::Continuous {
            predictor: p.into(),
        };
        let xz = EffectDescriptor::Interaction {
            components: vec![cont("x"), cont("z")],
        };
        assert_eq!(skeleton, vec![EffectDescriptor::Intercept, xz.clone()]);
        assert_eq!(
            generation_skeleton(&spec).unwrap(),
            vec![EffectDescriptor::Intercept, cont("x"), cont("z"), xz]
        );
    }

    // A predictor kept as a main effect stays fitted next to its interaction:
    // in `y ~ x + x:z` only z is left out.
    #[test]
    fn main_effect_partner_stays_fitted() {
        let mut spec = simple_spec();
        spec.formula = "y = x + x:z".into();
        spec.predictors = ["x", "z"]
            .iter()
            .map(|n| PredictorSpec {
                name: (*n).into(),
                pinned: false,
                kind: VarKind::Normal,
            })
            .collect();
        spec.effects = vec![
            EffectAssignment {
                name: "x".into(),
                size: 0.2,
            },
            EffectAssignment {
                name: "x:z".into(),
                size: 0.3,
            },
        ];
        spec.targets = vec!["x".into(), "x:z".into()];
        let (contracts, _) = build_linear_contract_with_skeleton(&spec).unwrap();
        let fitted = contracts[0].design_test.as_ref().unwrap();
        assert_eq!(fitted.terms.len(), 3);
        assert_eq!(
            fitted.terms[1],
            DesignTerm::Direct {
                column: ColumnId(0)
            }
        );
        assert_eq!(
            contracts[0].test.targets,
            vec![
                TestTarget::Marginal { term: 1 },
                TestTarget::Marginal { term: 2 },
            ]
        );
    }

    #[test]
    fn build_coefficients_places_interaction_on_appended_column() {
        let spec = LinearSpec {
            formula: "y = x1 + x2 + x1:x2".into(),
            predictors: vec![
                PredictorSpec {
                    name: "x1".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
                PredictorSpec {
                    name: "x2".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
            ],
            effects: vec![
                EffectAssignment {
                    name: "x1".into(),
                    size: 0.5,
                },
                EffectAssignment {
                    name: "x2".into(),
                    size: 0.3,
                },
                EffectAssignment {
                    name: "x1:x2".into(),
                    size: 0.2,
                },
            ],
            targets: vec!["x1:x2".into()],
            ..simple_spec()
        };
        let table =
            build_model_table(&parse_formula(&spec.formula).unwrap(), &spec.predictors).unwrap();
        let coeffs = build_coefficients(&table, &spec).unwrap();
        // [intercept, x1, x2, x1:x2]
        assert_eq!(coeffs, vec![0.0, 0.5, 0.3, 0.2]);
        // coefficients length must match design_generation.terms length
        assert_eq!(coeffs.len(), build_design(&table).unwrap().terms.len());
    }

    #[test]
    fn interaction_target_resolves_to_appended_term_position() {
        let spec = LinearSpec {
            formula: "y = x1 + x2 + x1:x2".into(),
            predictors: vec![
                PredictorSpec {
                    name: "x1".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
                PredictorSpec {
                    name: "x2".into(),
                    pinned: false,
                    kind: VarKind::Normal,
                },
            ],
            effects: vec![
                EffectAssignment {
                    name: "x1".into(),
                    size: 0.5,
                },
                EffectAssignment {
                    name: "x2".into(),
                    size: 0.3,
                },
                EffectAssignment {
                    name: "x1:x2".into(),
                    size: 0.2,
                },
            ],
            targets: vec!["x1:x2".into()],
            ..simple_spec()
        };
        let contracts = build_ols_contracts(&spec).unwrap();
        let c = &contracts[0];
        // design_test is None (no test_formula); design_generation has 4 terms:
        // [Const(0), Direct(x1)=1, Direct(x2)=2, Interaction(x1:x2)=3]
        assert!(
            c.test
                .targets
                .iter()
                .any(|t| matches!(t, TestTarget::Marginal { term: 3 })),
            "x1:x2 target must resolve to term 3 (the appended Interaction term), got: {:?}",
            c.test.targets
        );
        // Confirm term 3 in design_generation is indeed an Interaction term.
        let dt = c.design_test.as_ref().unwrap_or(&c.design_generation);
        assert!(
            matches!(dt.terms[3], DesignTerm::Interaction { .. }),
            "term 3 must be an Interaction, got: {:?}",
            dt.terms[3]
        );
    }

    /// Default coupling: estimator None + a cluster spec must yield Mle.
    #[test]
    fn build_contract_none_estimator_with_cluster_defaults_to_mle() {
        use engine_contract::{ClusterSizing, ClusterSpec};
        let lspec = simple_spec();
        let c = build_contract(
            &lspec,
            OutcomeKind::Continuous,
            None,
            None,
            0.0,
            vec![ClusterSpec {
                sizing: ClusterSizing::FixedClusters { n_clusters: 20 },
                tau_squared: 0.3,
                slopes: vec![],
                extra_groupings: vec![],
            }],
        )
        .expect("build_contract with None estimator + cluster")
        .pop()
        .unwrap();
        assert_eq!(
            c.estimator,
            EstimatorSpec::Mle,
            "expected Mle from default coupling when estimator is None and cluster is provided"
        );
    }

    // `y ~ dose_group:x` fits x as well, as R's `lm` does (R codes dose_group
    // with all three levels there, which spans the same columns). x is
    // generated with effect 0, is not an effect the user sets, and is not
    // tested; the overall test covers all three fitted columns.
    #[test]
    fn factor_interaction_fits_the_r_margin() {
        let mut spec = anova_3level_spec();
        spec.formula = "y = dose_group:x".into();
        spec.predictors.push(PredictorSpec {
            name: "x".into(),
            pinned: false,
            kind: VarKind::Normal,
        });
        for e in &mut spec.effects {
            e.name.push_str(":x");
        }
        spec.posthoc_requests.clear();
        spec.targets = vec!["dose_group[high]:x".into()];
        spec.report_overall = true;
        let (contracts, skeleton) = build_linear_contract_with_skeleton(&spec).unwrap();
        let c = &contracts[0];
        // Generation: [Const, x, dose_group[mid], dose_group[high], mid:x, high:x].
        assert_eq!(c.outcome.coefficients[..4], [0.0; 4]);
        let x = DesignTerm::Direct {
            column: ColumnId(0),
        };
        let fitted = c.design_test.as_ref().expect("the dummies are left out");
        assert_eq!(fitted.terms.len(), 4);
        assert_eq!(fitted.terms[..2], [DesignTerm::Const, x]);
        assert_eq!(
            c.test.targets,
            vec![
                TestTarget::Marginal { term: 3 },
                TestTarget::Joint {
                    terms: vec![1, 2, 3]
                },
            ]
        );
        assert_eq!(
            skeleton[1],
            EffectDescriptor::Continuous {
                predictor: "x".into()
            }
        );
        // x is not an effect: assigning or testing it is refused.
        let mut tested = spec.clone();
        tested.targets = vec!["x".into()];
        assert!(build_linear_contract_with_skeleton(&tested).is_err());
    }

    // ── posthoc_requests projection tests ─────────────────────────────────────

    /// Build a one-way ANOVA spec for `y ~ dose_group` with 3 levels.
    /// Factor "dose_group" has levels ["low", "mid", "high"], reference "low".
    /// Effect names: ["dose_group[mid]", "dose_group[high]"].
    fn anova_3level_spec() -> LinearSpec {
        LinearSpec {
            formula: "y = dose_group".into(),
            predictors: vec![PredictorSpec {
                name: "dose_group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["low".into(), "mid".into(), "high".into()],
                    proportions: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                    reference: "low".into(),
                    sampled_proportions: None,
                },
            }],
            effects: vec![
                EffectAssignment {
                    name: "dose_group[mid]".into(),
                    size: 0.3,
                },
                EffectAssignment {
                    name: "dose_group[high]".into(),
                    size: 0.5,
                },
            ],
            correlations: vec![],
            alpha: 0.05,
            correction: Correction::None,
            targets: vec!["overall".into()],
            heteroskedasticity: HeteroskedasticityInput::default(),
            residual: ResidualSpec::default(),
            max_failed_fraction: 0.1,
            scenarios: vec![],
            test_formula: None,
            report_overall: false,
            contrast_pairs: vec![],
            posthoc_requests: vec![PosthocRequest {
                factor: "dose_group".into(),
                posthoc_alpha: None,
            }],
            upload: None,
            cluster_level_vars: vec![],
            wald_se: Default::default(),
            df_method: Default::default(),
            nagq: 1,
        }
    }

    #[test]
    fn posthoc_requests_project_to_contract_posthoc() {
        let spec = anova_3level_spec();
        let contracts = build_ols_contracts(&spec).unwrap();
        assert_eq!(
            contracts[0].posthoc.len(),
            1,
            "one block per requested factor"
        );
        // The factor is the sole generation column, and its k-1 = 2 dummies sit at
        // design terms 1 and 2 (level order); the block points exactly there.
        let ph = &contracts[0].posthoc[0];
        assert_eq!(ph.factor_column, ColumnId(0));
        assert_eq!(ph.target_term_indices, vec![1, 2]);
        assert_eq!(
            contracts[0].design_generation.terms[1..],
            [
                DesignTerm::DummyOf {
                    column: ColumnId(0),
                    level_index: 1
                },
                DesignTerm::DummyOf {
                    column: ColumnId(0),
                    level_index: 2
                },
            ]
        );
        // The posthoc_alpha flows through as None.
        assert_eq!(ph.posthoc_alpha, None);
        // Contract must also self-validate (invariant_17).
        contracts[0]
            .validate()
            .expect("posthoc contract must validate");
    }

    #[test]
    fn posthoc_empty_requests_keeps_posthoc_empty() {
        // No posthoc_requests → contract.posthoc must remain empty.
        let spec = contrast_spec_base(); // has posthoc_requests: vec![]
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        assert!(c.posthoc.is_empty());
    }

    /// `y ~ dose_group:x` fits no dose_group dummies, so there is nothing for a
    /// post-hoc comparison to test.
    #[test]
    fn posthoc_request_for_interaction_only_factor_errors() {
        let mut spec = anova_3level_spec();
        spec.formula = "y = dose_group:x".into();
        spec.predictors.push(PredictorSpec {
            name: "x".into(),
            pinned: false,
            kind: VarKind::Normal,
        });
        for e in &mut spec.effects {
            e.name.push_str(":x");
        }
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(
            matches!(&err, SpecError::PosthocFactorNotFitted { name } if name == "dose_group"),
            "{err:?}"
        );
    }

    #[test]
    fn posthoc_request_for_non_factor_errors() {
        // Requesting posthoc on a continuous predictor must produce NotAFactorPredictor,
        // not UnknownPredictor — the name is valid, it's just not a factor.
        let mut spec = simple_spec(); // x1, x2 are Normal (non-factor)
        spec.posthoc_requests = vec![PosthocRequest {
            factor: "x1".into(),
            posthoc_alpha: None,
        }];
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(
            matches!(err, SpecError::NotAFactorPredictor { ref name } if name == "x1"),
            "expected NotAFactorPredictor {{name: \"x1\"}}, got: {err:?}"
        );
        assert!(
            format!("{err}").contains("not a factor"),
            "error message must mention 'not a factor', got: {err}"
        );
    }

    #[test]
    fn posthoc_request_for_unknown_predictor_errors() {
        // A name that doesn't exist at all → UnknownPredictor.
        let mut spec = anova_3level_spec();
        spec.posthoc_requests = vec![PosthocRequest {
            factor: "nonexistent".into(),
            posthoc_alpha: None,
        }];
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(
            matches!(err, SpecError::UnknownPredictor { ref name } if name == "nonexistent"),
            "expected UnknownPredictor {{name: \"nonexistent\"}}, got: {err:?}"
        );
    }

    /// `cluster_level_vars` resolve to `generation.cluster_level_columns`:
    /// a non-factor name → its ColumnId (position in the non-factor block); a
    /// factor name → ColumnId(n_non_factor + factor_index). The factor comes
    /// FIRST in the formula ("y = group + x1") so positional resolution would
    /// yield the reversed ids — the assertion pins the non-factors-first layout.
    #[test]
    fn cluster_level_vars_resolve_to_columns() {
        let mut spec = simple_spec();
        spec.formula = "y = group + x1".into();
        spec.predictors = vec![
            PredictorSpec {
                name: "group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    proportions: vec![0.4, 0.3, 0.3],
                    reference: "A".into(),
                    sampled_proportions: None,
                },
            },
            PredictorSpec {
                name: "x1".into(),
                kind: VarKind::Normal,
                pinned: false,
            },
        ];
        spec.effects = vec![
            EffectAssignment {
                name: "group[B]".into(),
                size: 0.2,
            },
            EffectAssignment {
                name: "group[C]".into(),
                size: 0.4,
            },
            EffectAssignment {
                name: "x1".into(),
                size: 0.5,
            },
        ];
        spec.targets = vec!["x1".into()];
        spec.cluster_level_vars = vec!["x1".into(), "group".into()];
        let c = build_ols_contracts(&spec).unwrap().pop().unwrap();
        // Pins the build_columns ordering the resolver mirrors: non-factors
        // first ⇒ columns[0] is the continuous x1, columns[1] the factor.
        assert!(matches!(
            c.generation.columns[0],
            ColumnSpec::Synthetic { .. }
        ));
        assert!(matches!(
            c.generation.columns[1],
            ColumnSpec::FactorSynthetic { .. }
        ));
        assert_eq!(
            c.generation.cluster_level_columns,
            vec![ColumnId(0), ColumnId(1)]
        );
        c.validate().unwrap();
    }

    /// An unknown cluster-level name surfaces UnknownPredictor.
    #[test]
    fn cluster_level_vars_unknown_name_errors() {
        let mut spec = simple_spec();
        spec.cluster_level_vars = vec!["nope".into()];
        let err = build_ols_contracts(&spec).unwrap_err();
        assert!(matches!(err, SpecError::UnknownPredictor { ref name } if name == "nope"));
    }

    /// Every code the hosts read from `DIST_CODES` and `RE_DIST_CODES` decodes,
    /// through the real decode arms, to the variant its name says; every
    /// `RESIDUAL_CODES` name builds, through `build_contract_residual`, to the
    /// variant it names; and every code a decode arm accepts is in its table. A
    /// table edit without the matching arm edit (or the reverse) fails here.
    #[test]
    fn code_tables_match_decode_arms() {
        let synthetic_named = |name: &str| match name {
            "normal" => SyntheticKind::Normal,
            "right_skewed" => SyntheticKind::RightSkewed,
            "left_skewed" => SyntheticKind::LeftSkewed,
            "high_kurtosis" => SyntheticKind::HighKurtosis,
            "uniform" => SyntheticKind::Uniform,
            other => panic!("no synthetic kind named {other:?}"),
        };
        let residual_named = |name: &str| match name {
            "normal" => ResidualDist::Normal,
            "right_skewed" => ResidualDist::RightSkewed,
            "left_skewed" => ResidualDist::LeftSkewed,
            "high_kurtosis" => ResidualDist::HighKurtosis,
            "uniform" => ResidualDist::Uniform,
            other => panic!("no residual dist named {other:?}"),
        };
        let decode_synthetic = |code: i32| {
            scenario_to_contract(&ScenarioInput {
                name: "codes".into(),
                heterogeneity: 0.0,
                heteroskedasticity_ratio: 1.0,
                correlation_noise_sd: 0.0,
                distribution_change_prob: 0.0,
                new_distributions: vec![code],
                sampled_factor_proportions: false,
                truth_start: false,
                random_effect_dist: 0,
                random_effect_df: 0.0,
                icc_noise_sd: 0.0,
            })
            .map(|sc| sc.new_distributions)
        };

        // Uploaded sentinels have no decode arm (host frame path) but must
        // survive in the table.
        let dist_lookup = |name: &str| DIST_CODES.iter().find(|(n, _)| *n == name).map(|(_, c)| *c);
        assert_eq!(dist_lookup("uploaded_data"), Some(99));
        for &(name, code) in DIST_CODES {
            match name {
                "uploaded_factor" | "uploaded_binary" | "uploaded_data" => {}
                // A swapped binary column would be a degenerate constant.
                "binary" => assert!(
                    matches!(
                        decode_synthetic(code),
                        Err(SpecError::ScenarioBinarySwapUnsupported { .. })
                    ),
                    "binary code {code} must decode to the binary-swap reject"
                ),
                _ => assert_eq!(
                    decode_synthetic(code).unwrap(),
                    vec![synthetic_named(name)],
                    "DIST_CODES {name}={code}"
                ),
            }
        }
        for &(name, _) in RESIDUAL_CODES {
            assert_eq!(
                build_contract_residual(&ResidualSpec {
                    distribution: name.into(),
                })
                .unwrap()
                .distribution,
                residual_named(name),
                "RESIDUAL_CODES {name}"
            );
        }
        for &(name, code) in RE_DIST_CODES {
            let expected = match name {
                "normal" => ResidualDist::Normal,
                "heavy_tailed" => ResidualDist::HighKurtosis,
                "right_skewed" => ResidualDist::RightSkewed,
                other => panic!("no RE dist named {other:?}"),
            };
            assert_eq!(
                re_dist_from_code(code).unwrap(),
                expected,
                "RE_DIST_CODES {name}={code}"
            );
        }
        // Reverse direction: a code an arm accepts must have a table entry.
        let in_table = |table: &[(&str, i32)], code: i32| table.iter().any(|(_, c)| *c == code);
        for code in -1..=100 {
            if decode_synthetic(code).is_ok() {
                assert!(
                    in_table(DIST_CODES, code),
                    "synthetic arm {code} not in DIST_CODES"
                );
            }
            if re_dist_from_code(code).is_ok() {
                assert!(
                    in_table(RE_DIST_CODES, code),
                    "RE arm {code} not in RE_DIST_CODES"
                );
            }
        }

        let resid_lookup = |name: &str| {
            RESIDUAL_CODES
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, c)| *c)
        };
        // The v1 aliases are gone — the table must NOT resolve them.
        for alias in ["t", "heavy_tailed", "skewed"] {
            assert_eq!(resid_lookup(alias), None, "alias {alias} must be dropped");
        }
        // JSON bridge round-trips every entry. The residual / RE-dist serializers
        // are exercised only by the Python/R bridges (invisible to Rust tests), so
        // pin them here too: each must emit its full table, not "" / a wrong string.
        let parse =
            |s: &str| serde_json::from_str::<std::collections::BTreeMap<String, i32>>(s).unwrap();
        assert_eq!(parse(&dist_codes_json()).len(), DIST_CODES.len());
        assert_eq!(parse(&residual_codes_json()), {
            RESIDUAL_CODES
                .iter()
                .map(|(n, c)| (n.to_string(), *c))
                .collect::<std::collections::BTreeMap<_, _>>()
        });
        assert_eq!(parse(&re_dist_codes_json()), {
            RE_DIST_CODES
                .iter()
                .map(|(n, c)| (n.to_string(), *c))
                .collect::<std::collections::BTreeMap<_, _>>()
        });
    }

    /// The per-factor `sampled_proportions` override (explicit true / false, or
    /// absent to inherit the scenario knob) reaches the generation column
    /// unchanged, through the predictor table.
    #[test]
    fn build_columns_carries_sampled_proportions() {
        use crate::formula::parse_formula;
        use crate::variables::build_predictor_table;

        let f = parse_formula("y = group").unwrap();
        for sampled in [Some(true), Some(false), None] {
            let preds = vec![PredictorSpec {
                name: "group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    proportions: vec![0.4, 0.3, 0.3],
                    reference: "A".into(),
                    sampled_proportions: sampled,
                },
            }];
            let table = build_predictor_table(&f, &preds).unwrap();
            let cols = build_columns(&table);
            assert!(
                matches!(
                    &cols[..],
                    [ColumnSpec::FactorSynthetic { n_levels: 3, sampled_proportions, .. }]
                        if *sampled_proportions == sampled
                ),
                "sampled={sampled:?}: {cols:?}"
            );
        }
    }

    #[test]
    fn lme_scenario_knob_accepted_through_build_contract_with_skeleton() {
        // An LME spec whose scenario has random_effect_dist != 0 must succeed
        // through build_contract_with_skeleton (the outer pass sets Mle and
        // re-validates). Before this fix, the inner Ols template pre-validate
        // fires invariant_13 (LmeScenarioRequiresMle) and erroneously rejects it.
        use engine_contract::{ClusterSizing, ClusterSpec, OutcomeKind};

        let mut spec = simple_spec();
        spec.scenarios = vec![ScenarioInput {
            name: "lme_scenario".into(),
            heterogeneity: 0.0,
            heteroskedasticity_ratio: 1.0,
            correlation_noise_sd: 0.0,
            distribution_change_prob: 0.0,
            new_distributions: vec![],
            sampled_factor_proportions: false,
            truth_start: false,
            random_effect_dist: 1, // t — triggers lme = Some(...)
            random_effect_df: 5.0,
            icc_noise_sd: 0.0,
        }];
        let cluster =
            ClusterSpec::intercept_only(ClusterSizing::FixedClusters { n_clusters: 10 }, 0.25);
        let (contracts, _skeleton) = build_contract_with_skeleton(
            &spec,
            OutcomeKind::Continuous,
            None,
            None, // default coupling → Mle (because clusters non-empty)
            0.0,
            vec![cluster],
        )
        .expect("LME scenario knob must succeed through build_contract_with_skeleton");
        let c = &contracts[0];
        assert_eq!(c.estimator, EstimatorSpec::Mle);
        assert_eq!(
            c.scenario.lme,
            Some(LmeScenarioPerturbations {
                random_effect_dist: ResidualDist::HighKurtosis,
                random_effect_df: 5.0,
                icc_noise_sd: 0.0,
            })
        );
    }

    /// A 4-level factor in a factor-only formula (`y = group`) produces 3 non-reference
    /// dummies (k−1 = 3) plus the intercept = 4 design terms. The factor is the only
    /// predictor, so it lands at generation column id 0; the dummies carry level_index
    /// 1, 2, 3 (reference level 0 is suppressed). Pinning this prevents a dropped or
    /// duplicated dummy from silently passing downstream validation.
    #[test]
    fn four_level_factor_emits_4_design_terms() {
        let spec = LinearSpec {
            formula: "y = group".into(),
            predictors: vec![PredictorSpec {
                name: "group".into(),
                pinned: false,
                kind: VarKind::Factor {
                    levels: vec!["A".into(), "B".into(), "C".into(), "D".into()],
                    proportions: vec![0.25, 0.25, 0.25, 0.25],
                    reference: "A".into(),
                    sampled_proportions: None,
                },
            }],
            effects: vec![
                EffectAssignment {
                    name: "group[B]".into(),
                    size: 0.2,
                },
                EffectAssignment {
                    name: "group[C]".into(),
                    size: 0.3,
                },
                EffectAssignment {
                    name: "group[D]".into(),
                    size: 0.4,
                },
            ],
            correlations: vec![],
            alpha: 0.05,
            correction: Correction::None,
            targets: vec!["overall".into()],
            heteroskedasticity: HeteroskedasticityInput::default(),
            residual: ResidualSpec::default(),
            max_failed_fraction: 0.1,
            scenarios: vec![],
            test_formula: None,
            report_overall: false,
            contrast_pairs: vec![],
            posthoc_requests: vec![],
            upload: None,
            cluster_level_vars: vec![],
            wald_se: Default::default(),
            df_method: Default::default(),
            nagq: 1,
        };
        let contracts = build_ols_contracts(&spec).unwrap();
        let c = &contracts[0];
        // Factor-only: the factor is the sole generation column → ColumnId(0).
        let factor_col = c.generation.columns[0].clone();
        assert!(
            matches!(factor_col, ColumnSpec::FactorSynthetic { n_levels: 4, .. }),
            "expected FactorSynthetic{{n_levels:4}}, got {factor_col:?}"
        );
        // Const + (k−1) dummies = 1 + 3 = 4 terms.
        let terms = &c.design_generation.terms;
        assert_eq!(terms.len(), 4, "terms={terms:?}");
        // Read the actual column id from the contract rather than hardcoding.
        let factor_col_id = match &c.generation.columns[0] {
            ColumnSpec::FactorSynthetic { .. } => engine_contract::ids::ColumnId(0),
            other => panic!("unexpected column kind: {other:?}"),
        };
        // Collect the three non-reference DummyOf terms and check level indices.
        let dummies: Vec<_> = terms
            .iter()
            .filter_map(|t| match t {
                DesignTerm::DummyOf {
                    column,
                    level_index,
                } => Some((column, level_index)),
                _ => None,
            })
            .collect();
        assert_eq!(dummies.len(), 3, "expected 3 dummies, terms={terms:?}");
        for (col, _) in &dummies {
            assert_eq!(**col, factor_col_id, "dummy column id mismatch");
        }
        let mut indices: Vec<u32> = dummies.iter().map(|&(_, &li)| li).collect();
        indices.sort_unstable();
        assert_eq!(indices, vec![1, 2, 3], "dummy level_indices={indices:?}");
    }
}
