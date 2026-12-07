# DECISIONS.md – Prompt & Architectural Decision Log

## Branch: `feature-setup`
* **Dataset:** Selected UCI Online Shoppers Purchasing Intention (12,330 sessions, 18 columns, 0 missing values).
* **Autonomy Level:** Human-on-the-loop (score 4.35 vs. 4.00).
* **Governance:** Added `AGENTS.md` guardrails and enabled pull-request protection on `main`.
## Branch: `feature-eda`
* **Class imbalance:** Purchases account for 1,908 sessions (15.47%) vs. 10,422 non-purchases (84.53%), confirming we must evaluate models using F1, precision, and recall rather than accuracy alone.
* **Strongest positive signal:** Purchasing sessions have a substantially higher mean `PageValues` (27.26 vs. 1.98) and longer product-related activity.
* **Exit & bounce behavior:** Purchasing sessions show markedly lower mean `BounceRates` (0.0051 vs. 0.0253) and `ExitRates` (0.0196 vs. 0.0474).
