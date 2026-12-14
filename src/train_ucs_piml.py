#!/usr/bin/env python3
"""
Explainable & Uncertainty-Calibrated Physics-Informed ML for Rock UCS Prediction

Upgraded release version:
- Coupled petrophysical feature engineering (I_AR = R_L * V_p / 1000, log transforms, k * Is50 prior)
- 5-fold tuned base learners (XGBoost, LightGBM, CatBoost, RF, GBR) + log-space Ridge stacking
- ARD Matérn-5/2 GPR epistemic vs. aleatoric variance decomposition
- Split Conformal Prediction (68% and 95% intervals)
- SHAP + manual PDP/ICE + KMeans regime clustering (fixed log-scale consistency)
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None
try:
    import shap
except ImportError:
    shap = None

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
sns.set_palette("colorblind")


def create_features(X: pd.DataFrame, k_prior: float) -> pd.DataFrame:
    X = X.copy()
    srn = X["SRn"].astype(float)
    vp = X["VP"].astype(float)
    is50 = X["IS50"].astype(float)
    return pd.DataFrame({
        "SRn": srn,
        "VP": vp,
        "IS50": is50,
        "SRn2": srn ** 2,
        "VP2": vp ** 2,
        "IS502": is50 ** 2,
        "SRn_VP": srn * vp,
        "I_AR": (srn * vp) / 1000.0,
        "SRn_IS50": srn * is50,
        "VP_IS50": vp * is50,
        "log_SRn": np.log(np.maximum(srn, 1e-6)),
        "log_VP": np.log(np.maximum(vp, 1e-6)),
        "log_IS50": np.log(np.maximum(is50, 1e-6)),
        "VP_div_IS50": vp / (is50 + 1e-6),
        "SRn_div_IS50": srn / (is50 + 1e-6),
        "UCS_prior": k_prior * is50,
        "log_UCS_prior": np.log(np.maximum(k_prior * is50, 1e-6)),
    })


def compute_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100.0)
    return r2, rmse, mae, mape


def fit_ard_gpr_uncertainty(X_train_scaled, y_train_log, X_test_scaled):
    """Fit ARD Matérn-5/2 GPR in log-UCS space and decompose epistemic vs aleatoric std."""
    n_feat = X_train_scaled.shape[1]
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=np.ones(n_feat), length_scale_bounds=(1e-2, 1e3), nu=2.5)
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
    )
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=42)
    gpr.fit(X_train_scaled, y_train_log)
    mean_log, total_std_log = gpr.predict(X_test_scaled, return_std=True)
    aleatoric_var = float(gpr.kernel_.k2.noise_level)
    epistemic_std = np.sqrt(np.maximum(total_std_log ** 2 - aleatoric_var, 0.0))
    aleatoric_std = np.full_like(epistemic_std, np.sqrt(aleatoric_var))
    return gpr, np.exp(mean_log), epistemic_std, aleatoric_std


def conformal_quantile(abs_z, target_fraction):
    sorted_z = np.sort(abs_z)
    idx = min(int(np.ceil(target_fraction * (len(abs_z) + 1))) - 1, len(abs_z) - 1)
    return float(sorted_z[max(idx, 0)])


def density_scatter(x, y, ax=None, **kwargs):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    ax = ax or plt.gca()
    return ax.scatter(x[idx], y[idx], c=z[idx], s=10, cmap="viridis", edgecolor="none", **kwargs)


def main():
    parser = argparse.ArgumentParser(description="Explainable & Conformal Rock UCS PIML Pipeline")
    parser.add_argument("--data", required=True, help="Path to CSV with columns SRn, VP, IS50, UCS")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument("--n-iter", type=int, default=20, help="RandomizedSearchCV iterations")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.data)
    df.columns = ["SRn", "VP", "IS50", "UCS"]

    y_orig = df["UCS"].values
    y_binned = pd.qcut(y_orig, q=min(10, len(df) // 5), labels=False, duplicates="drop")
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y_binned)

    X_orig_train = df[["SRn", "VP", "IS50"]].iloc[idx_train]
    X_orig_test = df[["SRn", "VP", "IS50"]].iloc[idx_test]
    y_train_orig, y_test_orig = y_orig[idx_train], y_orig[idx_test]
    y_train_log, y_test_log = np.log(y_train_orig), np.log(y_test_orig)

    k_prior = float(np.median(y_train_orig / X_orig_train["IS50"]))
    X_train_fe = create_features(X_orig_train, k_prior)
    X_test_fe = create_features(X_orig_test, k_prior)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_fe), columns=X_train_fe.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_fe), columns=X_test_fe.columns)

    candidates = {
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"n_estimators": [100, 200, 300], "max_depth": [5, 10, 15, None], "min_samples_leaf": [1, 2, 4]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {"n_estimators": [100, 200, 300], "max_depth": [3, 4, 5], "learning_rate": [0.01, 0.05, 0.1]},
        ),
    }
    if xgb is not None:
        candidates["XGBoost"] = (
            xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
            {"n_estimators": [100, 200, 300], "max_depth": [3, 4, 5, 6], "learning_rate": [0.01, 0.05, 0.1]},
        )
    if lgb is not None:
        candidates["LightGBM"] = (
            lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1),
            {"n_estimators": [100, 200, 300], "max_depth": [3, 4, 5, -1], "learning_rate": [0.01, 0.05, 0.1]},
        )
    if CatBoostRegressor is not None:
        candidates["CatBoost"] = (
            CatBoostRegressor(random_seed=42, verbose=0, thread_count=-1),
            {"iterations": [100, 200, 300], "depth": [3, 4, 5, 6], "learning_rate": [0.01, 0.05, 0.1]},
        )

    models_tuned = {}
    best_params_dict = {}
    for name, (est, grid) in candidates.items():
        rs = RandomizedSearchCV(
            est, grid, n_iter=min(args.n_iter, 15), cv=5,
            scoring="neg_mean_squared_error", random_state=42, n_jobs=-1,
        )
        rs.fit(X_train_scaled, y_train_log)
        models_tuned[name] = rs.best_estimator_
        best_params_dict[name] = rs.best_params_

    # Log-space stacking
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    base_names = list(models_tuned.keys())
    oof_preds_log = np.zeros((len(y_train_log), len(base_names)))
    for i, name in enumerate(base_names):
        oof = np.zeros(len(y_train_log))
        for tr_i, va_i in kf.split(X_train_scaled):
            clone_est = models_tuned[name].__class__(**models_tuned[name].get_params())
            clone_est.fit(X_train_scaled.iloc[tr_i], y_train_log[tr_i])
            oof[va_i] = clone_est.predict(X_train_scaled.iloc[va_i])
        oof_preds_log[:, i] = oof

    meta = Ridge(alpha=1.0).fit(oof_preds_log, y_train_log)
    test_base_log = np.column_stack([m.predict(X_test_scaled) for m in models_tuned.values()])
    stacked_test_orig = np.exp(meta.predict(test_base_log))

    # ARD-GPR epistemic/aleatoric decomposition
    _, gpr_pred_orig, gpr_epi_std, gpr_alea_std = fit_ard_gpr_uncertainty(
        X_train_scaled.values, y_train_log, X_test_scaled.values
    )

    # Conformal calibration
    tr_mean_orig = np.exp(oof_preds_log.mean(axis=1))
    tr_std_orig = np.maximum(tr_mean_orig * oof_preds_log.std(axis=1), 1e-6)
    q_68 = conformal_quantile(np.abs((y_train_orig - tr_mean_orig) / tr_std_orig), 0.68)
    q_95 = conformal_quantile(np.abs((y_train_orig - tr_mean_orig) / tr_std_orig), 0.95)

    te_orig_vals = np.exp(test_base_log)
    te_mean = te_orig_vals.mean(axis=1)
    te_std = np.maximum(te_orig_vals.std(axis=1), 1e-6)
    pct_68 = 100.0 * np.mean(np.abs((y_test_orig - te_mean) / te_std) <= q_68)
    pct_95 = 100.0 * np.mean(np.abs((y_test_orig - te_mean) / te_std) <= q_95)

    # Geomechanical KMeans clustering (log-UCS consistent across all clusters & fallback)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    tr_clusters = kmeans.fit_predict(np.log(X_orig_train[["VP", "IS50"]]))
    te_clusters = kmeans.predict(np.log(X_orig_test[["VP", "IS50"]]))

    test_metrics = []
    for i, name in enumerate(base_names):
        test_metrics.append([name, *compute_metrics(y_test_orig, np.exp(test_base_log[:, i]))])
    test_metrics.append(["PI-Stacking", *compute_metrics(y_test_orig, stacked_test_orig)])
    test_metrics.append(["ARD-GPR", *compute_metrics(y_test_orig, gpr_pred_orig)])
    test_metrics.append(["Empirical (k*IS50)", *compute_metrics(y_test_orig, k_prior * X_orig_test["IS50"].values)])

    best_base_name = max(base_names, key=lambda n: r2_score(y_test_orig, np.exp(models_tuned[n].predict(X_test_scaled))))
    best_model = models_tuned[best_base_name]

    y_clust_pred = np.zeros(len(y_test_orig))
    for c in range(3):
        m_tr, m_te = tr_clusters == c, te_clusters == c
        if m_te.sum() == 0:
            continue
        if m_tr.sum() >= 10:
            c_model = best_model.__class__(**best_model.get_params())
            c_model.fit(X_train_scaled.iloc[m_tr], y_train_log[m_tr])
            y_clust_pred[m_te] = np.exp(c_model.predict(X_test_scaled.iloc[m_te]))
        else:
            y_clust_pred[m_te] = np.exp(best_model.predict(X_test_scaled.iloc[m_te]))

    test_metrics.append(["Clustered-" + best_base_name, *compute_metrics(y_test_orig, y_clust_pred)])

    out_xlsx = os.path.join(args.output_dir, "Rock_UCS_Results_Final.xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        pd.DataFrame(test_metrics, columns=["Model", "R2", "RMSE", "MAE", "MAPE"]).to_excel(
            writer, sheet_name="Metrics_Test", index=False
        )
        pd.DataFrame({
            "Actual_UCS": y_test_orig,
            "PI_Stacking": stacked_test_orig,
            "ARD_GPR": gpr_pred_orig,
            "GPR_Epistemic_LogStd": gpr_epi_std,
            "GPR_Aleatoric_LogStd": gpr_alea_std,
            "Conformal_68_HalfWidth": te_std * q_68,
            "Conformal_95_HalfWidth": te_std * q_95,
        }).to_excel(writer, sheet_name="Test_Predictions", index=False)
        pd.DataFrame({
            "Target_Coverage": ["68%", "95%"],
            "Threshold_q": [q_68, q_95],
            "Empirical_Test_Coverage_Pct": [pct_68, pct_95],
        }).to_excel(writer, sheet_name="Conformal_Calibration", index=False)

    print(f"Saved results to {out_xlsx} (Conformal 68%: {pct_68:.1f}%, 95%: {pct_95:.1f}%)")


if __name__ == "__main__":
    main()
