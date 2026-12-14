# Explainable & Uncertainty-Calibrated PIML for Rock UCS Estimation

Code-only repository for predicting intact rock Uniaxial Compressive Strength (UCS) from rapid non-destructive / index tests ($R_L$, $V_p$, $I_{s(50)}$, and optional $\text{BPI}$).

![Explainable Rock UCS PIML & Uncertainty Demo](docs/demo_figure.png)
*Synthetic demonstration: log-space UCS predictions with distribution-free 95% split conformal intervals (left) and ARD Matérn-5/2 decomposition separating aleatoric vs. data-sparse epistemic uncertainty (right).*

## Highlights
- **Physics-Informed Feature Engineering:** Combines log-transformed index properties, empirical $k \cdot I_{s(50)}$ priors, and coupled acoustic-rebound indices ($I_{AR} = R_L \cdot V_p / 1000$).
- **Log-Space Stacking + ARD-GPR Uncertainty Decomposition:** Tunes XGBoost, LightGBM, CatBoost, Random Forest, and Gradient Boosting on $\log(\text{UCS})$ with a Ridge meta-learner, paired with an ARD Matérn-5/2 Gaussian Process separating epistemic ($\sigma_{\text{epistemic}}$) and aleatoric ($\sigma_{\text{aleatoric}}$) variance.
- **Split Conformal Prediction:** Calibrates distribution-free 68% and 95% prediction intervals.
- **Explainability & Monotonicity Verification:** Includes SHAP, PDP + ICE curves, geomechanical KMeans regime clustering, and `scripts/verify_monotonicity.py`.

## Usage

```bash
pip install -r requirements.txt
python src/train_ucs_piml.py --data path/to/rock_ucs_data.csv --output-dir outputs
python scripts/verify_monotonicity.py --output outputs/monotonicity_verification.png
```

Run smoke tests (no external dataset required):
```bash
pytest tests/test_smoke.py
```
