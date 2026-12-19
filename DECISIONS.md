# DECISIONS.md – Prompt & Architectural Decision Log

## Branch: `feature-setup`
* **Dataset:** Selected UCI Online Shoppers Purchasing Intention (12,330 sessions, 18 columns, 0 missing values).
* **Autonomy Level:** Human-on-the-loop (score 4.35 vs. 4.00).
* **Governance:** Added `AGENTS.md` guardrails and enabled pull-request protection on `main`.
## Branch: `feature-eda`
* **Class imbalance:** Purchases account for 1,908 sessions (15.47%) vs. 10,422 non-purchases (84.53%), confirming we must evaluate models using F1, precision, and recall rather than accuracy alone.
* **Strongest positive signal:** Purchasing sessions have a substantially higher mean `PageValues` (27.26 vs. 1.98) and longer product-related activity.
* **Exit & bounce behavior:** Purchasing sessions show markedly lower mean `BounceRates` (0.0051 vs. 0.0253) and `ExitRates` (0.0196 vs. 0.0474).
## Branch: `feature-preprocessing`
* **Leakage-free split:** Split data 80/20 with stratification (`random_state=42`) before fitting any transformations.
* **Encoding:** Kept 10 numeric features and applied dense one-hot encoding (`handle_unknown="ignore"`) to the 7 categorical features, fitted on training data only.
* **Resulting dataset:** Produced 75 features across `X_train.csv` and `X_test.csv`, preserving purchase rates of 15.47% (train) and 15.49% (test).
## Branch: `feature-model`
* **Class-imbalance-aware training:** Trained `RandomForestClassifier` (`class_weight="balanced"`) and `XGBClassifier` (`scale_pos_weight`) with `random_state=42` on the 75 preprocessed training features.
* **Model selection & metrics:** Selected **[HIER GEWINNER-MODELL EINTRAGEN, z. B. XGBClassifier]** as best model based on test F1-score (**F1 = [X.XX]**, **Precision = [X.XX]**, **Recall = [X.XX]**, **ROC-AUC = [X.XX]**), beating the >0.50 F1 and >0.80 ROC-AUC thresholds across all 8 `pytest` checks.
* **Top predictors & artifacts:** Saved `models/best_model.joblib`, `data/processed/model_metrics.json`, and `data/processed/feature_importance.png` (confirming `PageValues`, `ExitRates`, and `ProductRelated_Duration` as top drivers).
## Branch: `feature-dashboard`
* **Interactive decision-support app (`app.py`):** Built a 3-tab Streamlit dashboard tailored to e-commerce/CRO managers featuring a Live Session Simulator (with automated incentive thresholds at `< 0.25`, `0.25–0.60`, and `>= 0.60`), a Cohort & Funnel Analysis view (`Month`, `VisitorType`, `TrafficType`), and a Model Transparency & Governance tab.
* **Consistent inference pipeline:** Reused the exact 75-feature encoding schema from `src/preprocess.py` alongside `models/best_model.joblib` so single-session what-if sliders produce leakage-free purchase probabilities (`predict_proba`).
* **Verification (`tests/test_dashboard.py`):** Added automated `pytest` checks confirming artifact loading, exact 75-feature alignment, and valid `[0, 1]` probability outputs across the full test suite.
Moved simulator inputs into Tab 1 and added three one-click customer presets; technical fields remain available in a collapsed expander.
Kept model inputs in their original units while presenting duration in minutes and exit rate in percent; the live decision panel shows probability, recommendation, and data-relative signals.
Added visitor- and intent-aware marketing playbooks; ROI estimates assume monthly sessions resemble the simulated session and exclude offer costs and conversion uplift.
Added weekend-filtered cohort analysis with a 15.5% conversion benchmark and CSV export, plus model metrics and governance status. Existing worktree changes outside app.py were left untouched.
Decision summary: Preset 2 uses a low-page-value, lightly engaged new-visitor session that lands at 0.425, within the intended coupon band. Every preset resets advanced controls to the same explicit baseline so leftover slider values cannot alter its prediction.
