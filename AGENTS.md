# AGENTS.md – Project Guardrails & Coding Rules

## 1. Project Context
- **Goal:** Explainable ML pipeline and Streamlit decision-support dashboard predicting e-commerce purchase intention (`Revenue`).
- **Dataset:** UCI Online Shoppers Purchasing Intention (ID 468; 12,330 sessions, 17 input features + target `Revenue`, ~15.5% positive class).
- **Autonomy Mode:** Human-on-the-loop. You implement scoped, testable modules; humans define specifications, review all diffs, and approve merges.

## 2. Hard Guardrails (Non-Negotiable)
- **Raw data is read-only:** Never modify, overwrite, or delete files inside `data/raw/`. Write all processed outputs to `data/processed/`.
- **No secrets or credentials:** Never hardcode, request, log, or commit API keys, passwords, tokens, or `.env` files.
- **Minimal, scoped changes:** Edit only files directly required for the current task. Do not refactor unrelated code or add new dependencies without explicit approval.
- **Disclose assumptions:** Before or alongside every code change, explicitly state any assumptions made (e.g., threshold choice, encoding method, imputation, hyperparameter defaults).

## 3. Data Science & ML Rules
- **Prevent data leakage:** Always perform the stratified train/test split *before* any scaling, encoding, resampling, or feature selection. Fit transformers strictly inside a `scikit-learn` `Pipeline` / `ColumnTransformer` on training data only.
- **Handle class imbalance properly:** Because `Revenue` is imbalanced (84.5% `False` vs. 15.5% `True`), never evaluate models by accuracy alone. Always report **Precision, Recall, F1-score**, and **PR-AUC / ROC-AUC** for the positive class (`True`).
- **Respect feature types:** Treat `OperatingSystems`, `Browser`, `Region`, and `TrafficType` as **nominal** categorical features (apply one-hot encoding), never as ordinal or continuous numbers.
- **Reproducibility:** Set a fixed random seed (`random_state=42`) across all splits, models, and resampling steps.

## 4. Code Quality & Explainability
- **Readable for the whole team:** Write clean, modular Python code with concise docstrings and comments so every team member can understand and explain the logic.
- **Explainable models:** Prefer interpretable pipelines (e.g., Logistic Regression baseline, Random Forest, XGBoost) paired with feature importance / SHAP explanations for the Streamlit dashboard.

## 5. Testing, Git & Documentation
- **Branch workflow:** Never push or commit directly to `main`. Work strictly on the active phase branch (e.g., `feature/eda`, `feature/preprocessing`, `feature/model`, `feature/dashboard`).
- **Verification (`pytest`):** Add or update `pytest` tests for data loading, preprocessing shapes/types, leakage checks, and model outputs. Ensure all tests pass before finishing a task.
- **Review readiness:** Keep commits and diffs small and clear so they pass the team's 4-point check (behaviour via `pytest`, understanding, `git diff`, data & access) and four-eyes peer review.
- **Decision logging:** At the end of each task, provide a 2–3 line summary of key modelling choices or trade-offs so the team can record them in `DECISIONS.md`.
