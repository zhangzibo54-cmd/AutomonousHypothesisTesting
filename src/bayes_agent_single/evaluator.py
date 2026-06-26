"""Model fitting and evidence scoring for candidate nodes.

This module implements:
- _make_design_matrix: expand raw features according to the selected probabilistic model family.
- _fit_ols / _fit_ridge / _fit_sklearn_penalized: fit Gaussian models and compute residual diagnostics.
- evaluate_linear_gaussian: calculate likelihood, BIC-style evidence, walk-forward error, and diagnostics for one feature set.
- evaluate_node: dispatch a ModelNode to the appropriate evaluator.

The evaluator is deterministic: it does not use LLM judgment when computing likelihood, BIC, or posterior evidence inputs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .schemas import EvaluationResult, ModelNode


SUPPORTED_MODEL_FAMILIES = {
    "linear_gaussian",
    "ridge_gaussian",
    "quadratic_gaussian",
    "interaction_gaussian",
    "lasso_gaussian",
    "elastic_net_gaussian",
    "regime_linear_gaussian",
}


def _chi2_sf_approx(x: float, df: int) -> float:
    """Approximate chi-square survival probability P(Chi2_df >= x).

    SciPy is intentionally optional in this project. If it is available, use its
    implementation. Otherwise use the Wilson-Hilferty normal approximation,
    which is adequate here because the p-value is only a diagnostic for
    walk-forward predictive calibration, not a formal proof.
    """
    if df <= 0 or not math.isfinite(x):
        return float("nan")
    if x <= 0:
        return 1.0
    try:
        from scipy.stats import chi2  # type: ignore

        return float(chi2.sf(x, df))
    except Exception:
        z = ((x / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
        return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _make_design_matrix(features: list[str], X: np.ndarray, model_family: str) -> tuple[list[str], np.ndarray, list[str]]:
    """Build deterministic design matrix for a node model family.

    The LLM may propose the family, but this function defines the actual
    mathematical model that is fitted/evaluated.
    """
    warnings: list[str] = []
    names = list(features)
    cols = [X[:, i] for i in range(X.shape[1])]

    if model_family in {"linear_gaussian", "ridge_gaussian", "lasso_gaussian", "elastic_net_gaussian"}:
        pass
    elif model_family == "quadratic_gaussian":
        for i, name in enumerate(features):
            names.append(f"{name}^2")
            cols.append(X[:, i] ** 2)
    elif model_family == "interaction_gaussian":
        if len(features) < 2:
            warnings.append("interaction_gaussian has fewer than two features; it reduces to a linear model.")
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                names.append(f"{features[i]}*{features[j]}")
                cols.append(X[:, i] * X[:, j])
    elif model_family == "regime_linear_gaussian":
        if len(features) < 2:
            warnings.append("regime_linear_gaussian has fewer than two features; it may be unstable.")
        # Deterministic threshold regime model. Prefer a risk/rate variable if present.
        regime_idx = 0
        for key in ["vix", "risk", "dxy", "rate", "spread", "oil"]:
            matches = [i for i, name in enumerate(features) if key in name.lower()]
            if matches:
                regime_idx = matches[0]
                break
        regime_feature = features[regime_idx] if features else "feature"
        threshold = float(np.nanmedian(X[:, regime_idx])) if X.shape[1] else 0.0
        indicator = (X[:, regime_idx] > threshold).astype(float) if X.shape[1] else np.zeros(len(X))
        names.append(f"high_{regime_feature}_regime")
        cols.append(indicator)
        for i, name in enumerate(features):
            names.append(f"high_{regime_feature}_regime*{name}")
            cols.append(indicator * X[:, i])
        warnings.append(
            f"regime_linear_gaussian uses median threshold on {regime_feature}; "
            "treat p-values and coefficients as exploratory."
        )
    else:
        raise NotImplementedError(f"Unsupported model family: {model_family}")

    Z = np.column_stack(cols) if cols else np.empty((len(X), 0))
    if Z.shape[1] >= max(20, len(X) // 10):
        warnings.append("design matrix is large relative to sample size; BIC penalty may dominate and overfitting risk is higher.")
    return names, Z, warnings


def _fit_ols(y: np.ndarray, X: np.ndarray):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    pred = X1 @ beta
    resid = y - pred
    n = len(y)
    k = X1.shape[1] + 1  # coefficients plus sigma^2
    sigma2 = max(float(np.mean(resid ** 2)), 1e-12)
    log_likelihood = float(-0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0))
    bic = float(-2.0 * log_likelihood + k * math.log(n))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return beta, pred, resid, log_likelihood, bic, rmse, k, sigma2


def _fit_ridge(y: np.ndarray, X: np.ndarray, alpha: float = 1.0):
    """Ridge Gaussian fit with deterministic alpha and effective-df BIC.

    Features are standardized internally so the ridge penalty is scale-stable.
    Reported coefficients are converted back to the original feature scale.
    """
    n = len(y)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    Xs = (X - mean) / std
    X1 = np.column_stack([np.ones(n), Xs])
    penalty = np.eye(X1.shape[1]) * alpha
    penalty[0, 0] = 0.0  # do not penalize intercept
    xtx = X1.T @ X1
    A = xtx + penalty
    try:
        beta_scaled = np.linalg.solve(A, X1.T @ y)
    except np.linalg.LinAlgError:
        beta_scaled = np.linalg.pinv(A) @ X1.T @ y
    pred = X1 @ beta_scaled
    resid = y - pred
    sigma2 = max(float(np.mean(resid ** 2)), 1e-12)
    log_likelihood = float(-0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0))
    try:
        effective_df = float(np.trace(np.linalg.solve(A, xtx)))
    except np.linalg.LinAlgError:
        effective_df = float(np.trace(np.linalg.pinv(A) @ xtx))
    k_for_bic = effective_df + 1.0  # plus sigma^2
    bic = float(-2.0 * log_likelihood + k_for_bic * math.log(n))
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    beta_original = np.empty_like(beta_scaled)
    beta_original[1:] = beta_scaled[1:] / std
    beta_original[0] = beta_scaled[0] - float(np.sum(beta_scaled[1:] * mean / std))
    return beta_original, pred, resid, log_likelihood, bic, rmse, k_for_bic, sigma2, effective_df


def _fit_sklearn_penalized(
    y: np.ndarray,
    X: np.ndarray,
    *,
    model_family: str,
    alpha: float = 1e-5,
    l1_ratio: float = 0.5,
):
    """Lasso/ElasticNet Gaussian fit with deterministic hyperparameters.

    The LLM chooses the family only.  Coefficients are fitted by deterministic
    optimization.  If scikit-learn is unavailable, fall back to ridge so the
    experiment remains runnable, and mark that in fitted parameters.
    """
    try:
        from sklearn.linear_model import ElasticNet, Lasso  # type: ignore
    except Exception:
        beta, pred, resid, ll, bic, rmse, k, sigma2, edf = _fit_ridge(y, X, alpha=1.0)
        return beta, pred, resid, ll, bic, rmse, k, sigma2, edf, "ridge_fallback_no_sklearn"

    n = len(y)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    Xs = (X - mean) / std
    if model_family == "lasso_gaussian":
        model = Lasso(alpha=alpha, fit_intercept=True, max_iter=20000, tol=1e-8, random_state=0)
    else:
        model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            fit_intercept=True,
            max_iter=20000,
            tol=1e-8,
            random_state=0,
        )
    model.fit(Xs, y)
    pred = model.predict(Xs)
    resid = y - pred
    sigma2 = max(float(np.mean(resid ** 2)), 1e-12)
    log_likelihood = float(-0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0))
    nonzero = int(np.sum(np.abs(model.coef_) > 1e-10))
    effective_df = float(nonzero + 1)  # nonzero slopes plus intercept
    k_for_bic = effective_df + 1.0  # plus sigma^2
    bic = float(-2.0 * log_likelihood + k_for_bic * math.log(n))
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    beta_original = np.empty(X.shape[1] + 1, dtype=float)
    beta_original[1:] = model.coef_ / std
    beta_original[0] = float(model.intercept_ - np.sum(model.coef_ * mean / std))
    return beta_original, pred, resid, log_likelihood, bic, rmse, k_for_bic, sigma2, effective_df, model_family


def evaluate_linear_gaussian(node: ModelNode, df: pd.DataFrame, min_train_size: int | None = None) -> EvaluationResult:
    """Fit one Gaussian-family node and compute evidence/generalization diagnostics.

    The function builds the design matrix implied by ``node.model_family``,
    fits the model on the aligned data, computes a BIC-style in-sample score,
    and reports a chronological holdout log predictive likelihood/RMSE as the
    main generalization diagnostic used by posterior weighting.
    """
    features = node.feature_set
    y = df["target"].to_numpy(dtype=float)
    X_raw = df[features].to_numpy(dtype=float)
    n = len(df)
    if min_train_size is None:
        # Daily financial runs still use about 200 observations.  Monthly
        # agricultural/macroeconomic tasks often have far fewer rows, so use a
        # stable expanding-window split that leaves enough out-of-sample points.
        min_train_size = min(200, max(24, int(n * 0.6)))
    if n <= min_train_size + 20:
        raise ValueError(f"Not enough observations for node {node.node_id}: {n}")

    design_names, X, design_warnings = _make_design_matrix(features, X_raw, node.model_family)
    penalized_method = None
    if node.model_family == "ridge_gaussian":
        beta, pred, resid, ll, bic, train_rmse, k, sigma2, effective_df = _fit_ridge(y, X, alpha=1.0)
    elif node.model_family in {"lasso_gaussian", "elastic_net_gaussian"}:
        beta, pred, resid, ll, bic, train_rmse, k, sigma2, effective_df, penalized_method = _fit_sklearn_penalized(
            y,
            X,
            model_family=node.model_family,
        )
    else:
        beta, pred, resid, ll, bic, train_rmse, k, sigma2 = _fit_ols(y, X)
        effective_df = float(len(beta))

    # Fixed chronological holdout generalization diagnostic.
    # BIC and fitted parameters above are still computed on the full aligned
    # sample, but the reported training/generalization RMSE below is computed
    # from a strict past-to-future split: fit on the earlier block, evaluate on
    # the later block.  This is easier to interpret than the older expanding
    # walk-forward RMSE label and avoids mixing many tiny one-step refits into
    # the headline "generalization error".
    split_idx = min(max(min_train_size, int(n * 0.7)), n - 5)
    y_tr = y[:split_idx]
    X_tr = X[:split_idx]
    y_te = y[split_idx:]
    X_te = X[split_idx:]
    if node.model_family == "ridge_gaussian":
        b_holdout, _pred_tr, _resid_tr, _ll_tr, _bic_tr, split_train_rmse, _k_tr, sigma2_tr, _edf_tr = _fit_ridge(
            y_tr, X_tr, alpha=1.0
        )
    elif node.model_family in {"lasso_gaussian", "elastic_net_gaussian"}:
        (
            b_holdout,
            _pred_tr,
            _resid_tr,
            _ll_tr,
            _bic_tr,
            split_train_rmse,
            _k_tr,
            sigma2_tr,
            _edf_tr,
            _method_tr,
        ) = _fit_sklearn_penalized(y_tr, X_tr, model_family=node.model_family)
    else:
        b_holdout, _pred_tr, _resid_tr, _ll_tr, _bic_tr, split_train_rmse, _k_tr, sigma2_tr = _fit_ols(y_tr, X_tr)

    X_te1 = np.column_stack([np.ones(len(X_te)), X_te])
    holdout_pred = X_te1 @ b_holdout
    holdout_resid = y_te - holdout_pred
    sigma2_pred = max(float(sigma2_tr), 1e-12)
    generalization_rmse = float(np.sqrt(np.mean(holdout_resid ** 2))) if len(y_te) else float("nan")
    holdout_log_pred_lik = float(
        np.sum(-0.5 * (np.log(2 * math.pi * sigma2_pred) + (holdout_resid ** 2) / sigma2_pred))
    )
    holdout_chi2_stat = float(np.sum((holdout_resid ** 2) / sigma2_pred))
    holdout_count = int(len(y_te))
    holdout_chi2_p_value = _chi2_sf_approx(holdout_chi2_stat, holdout_count)

    residual_summary = {
        "mean": float(np.mean(resid)),
        "std": float(np.std(resid)),
        "abs_mean": float(np.mean(np.abs(resid))),
        "max_abs": float(np.max(np.abs(resid))),
    }
    warnings = list(design_warnings)
    if generalization_rmse > split_train_rmse * 1.5:
        warnings.append("generalization RMSE is much worse than train RMSE on the chronological holdout split; possible overfitting or instability")
    fitted_parameters = {name: float(value) for name, value in zip(["intercept"] + design_names, beta)}
    fitted_parameters["sigma2_mle"] = float(sigma2)
    fitted_parameters["generalization_metric"] = "fixed_chronological_holdout_rmse"
    fitted_parameters["holdout_train_obs"] = float(split_idx)
    fitted_parameters["holdout_test_obs"] = float(holdout_count)
    if node.model_family == "ridge_gaussian":
        fitted_parameters["ridge_alpha"] = 1.0
        fitted_parameters["ridge_effective_df"] = float(effective_df)
    if node.model_family in {"lasso_gaussian", "elastic_net_gaussian"}:
        fitted_parameters["penalized_alpha"] = 1e-5
        if node.model_family == "elastic_net_gaussian":
            fitted_parameters["elastic_net_l1_ratio"] = 0.5
        fitted_parameters["penalized_effective_df_nonzero_plus_intercept"] = float(effective_df)
        if penalized_method:
            fitted_parameters["penalized_method"] = penalized_method
    return EvaluationResult(
        node_id=node.node_id,
        n_obs=n,
        parameter_count=int(math.ceil(k)),
        log_likelihood=ll,
        bic=bic,
        evidence_score=float(holdout_log_pred_lik),
        train_rmse=float(split_train_rmse),
        walk_forward_rmse=generalization_rmse,
        train_test_gap=generalization_rmse - float(split_train_rmse),
        residual_summary=residual_summary,
        walk_forward_log_predictive_likelihood=float(holdout_log_pred_lik),
        walk_forward_chi2_stat=float(holdout_chi2_stat),
        walk_forward_chi2_df=int(holdout_count),
        walk_forward_chi2_p_value=float(holdout_chi2_p_value),
        fitted_parameters=fitted_parameters,
        warnings=warnings,
    )


def evaluate_node(node: ModelNode, df: pd.DataFrame) -> EvaluationResult:
    """Evaluate a ModelNode with the supported deterministic evaluator."""
    if node.model_family in SUPPORTED_MODEL_FAMILIES:
        return evaluate_linear_gaussian(node, df)
    raise NotImplementedError(f"Unsupported model family: {node.model_family}")


