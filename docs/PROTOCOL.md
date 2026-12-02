# v1.1 experimental protocol

## Fixed comparison and data separation

Primary historical diagnostic: 4 of 12 stations masked (nominal rate 0.30, rounded by simulator), unit packet costs, maximum 2 acquisitions. Full sequential utility and five repeated random streams use same inputs, masks, forecast checkpoints and observed target support. For stopping policy, compare conditional count-matched random. Compare v1 utility/stop, uncertainty, centrality and no acquisition. Original test already inspected, so treat all Beijing evaluation as diagnostic. Primary policy frozen before opening external cities. Validation epoch selection uses Huber + 0.25 pairwise loss on original validation partition, even for no-rank training variant. Peak/long variant uses its own weighted target. External city schema change and uniform graph are intentional zero-shot stress test, not evidence of general deployment unless supported by results.

## Mathematical objectives

Let L(M) be sample mean absolute PM2.5 forecast error in physical units over observed future targets, clipped nonnegative forecast. A feasible packet i reveals only its recoverable observed historical entries. Signed gain g_i = L(M) - L(M after reveal i). Normalize training target by 10 µg/m³. For eligible candidates, regress g_i/10 with smooth-L1, plus 0.25 * mean softplus(-sign(g_i-g_j)*(u_i-u_j)/0.25) over ordered pairs whose normalized gain difference exceeds 0.02. Gains may be negative. The `peak_long` alternative uses weights 1 + I(target>=75) + 0.5 I(horizon>=6), normalized by sum of observed weights, not an unqualified objective improvement.

At inference, score = predicted utility / acquisition cost. Pick the best feasible candidate, reveal, debit, update state, repeat. Fixed-budget policy fills feasible budget even for negative estimates; stopping variant stops if best score <= 0. Candidate metadata is available by simulation assumption, no true future label or hidden value in scoring. New policy is not a reinforcement-learning claim. Teacher actions only use targets within training/validation for offline trajectory generation; deployment does not.

Exact hindsight optimal subset: minimum L(S) for all eligible subsets S with total cost <= B including empty. Regret = L(policy subset)-L(optimal subset); tolerance 0.001 µg/m³ for audit assertion. Report per-window regret average separately from pooled target-level MAE. Exact oracle sampled deterministically, not extrapolated to the whole test set. No claim of physical causality.

## Research workflow

```mermaid
flowchart TD
 A[Original real-data checkpoints and hash manifest] --> B[Verify dataset and load best weights]
 B --> C[Freeze shared graph forecaster]
 C --> D[Train-only simulated partial histories]
 D --> E[All feasible counterfactual packet gains]
 E --> F[Huber plus pairwise ranking utility]
 F --> G[Validation-only model selection and calibration]
 G --> H[Freeze policy and settings]
 H --> I[Beijing retrospective diagnostics and exact oracle audit]
 H --> J[External city zero-shot evaluation]
 I --> K[Metrics, per-window audits, bootstrap and Pareto]
 J --> K
```

## Inference flow

```mermaid
flowchart TD
 A[Observed past packet mask and candidate metadata] --> B[Forecast and encode graph state]
 B --> C[Predict utility per candidate]
 C --> D[Mask infeasible candidates and divide by costs]
 D --> E{Eligible and budget remains?}
 E -->|No| H[Final quantile forecast]
 E -->|Yes| F{Stopping enabled and gain nonpositive?}
 F -->|Yes| H
 F -->|No| G[Retrieve eligible historical packet and debit budget]
 G --> B
```

