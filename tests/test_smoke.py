import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_ucs_piml import create_features, fit_ard_gpr_uncertainty, conformal_quantile


def test_feature_engineering_and_ard_gpr():
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame({
        "SRn": rng.uniform(20, 50, n),
        "VP": rng.uniform(2500, 6000, n),
        "IS50": rng.uniform(1.0, 5.0, n),
    })
    fe = create_features(df, k_prior=22.0)
    assert "I_AR" in fe.columns and "log_UCS_prior" in fe.columns
    y_log = np.log(20.0 * df["IS50"].values + rng.normal(0, 2.0, n))
    X = (fe.values - fe.values.mean(axis=0)) / (fe.values.std(axis=0) + 1e-8)
    _, pred, epi, alea = fit_ard_gpr_uncertainty(X[:30], y_log[:30], X[30:])
    assert pred.shape == (10,) and np.all(epi >= 0) and np.all(alea > 0)
    assert conformal_quantile(np.array([0.5, 1.0, 1.5, 2.0]), 0.75) >= 1.5
