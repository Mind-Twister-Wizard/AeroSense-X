<div align="center">
  <img src="assets/banner.svg" alt="AeroSense-X — resilient air quality intelligence" width="100%" />
  <br />
  <img src="https://img.shields.io/badge/Release-v1.1-0e7490?style=for-the-badge" alt="Version 1.1" />
  <img src="https://img.shields.io/badge/Python-3.10–3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Evaluation-5_cities-15803d?style=for-the-badge" alt="Five cities" />
  <img src="https://img.shields.io/badge/Execution-Resumable-475569?style=for-the-badge" alt="Resumable" />
  <h3>Forecast smarter. Recover selectively. Spend within budget.</h3>
  <p>A spatiotemporal graph-learning and decision-support framework for PM2.5 forecasting when historical sensor observations become temporarily unavailable.</p>
  <p><a href="#quick-start">Quick start</a> · <a href="#architecture">Architecture</a> · <a href="#benchmark-results">Benchmarks</a> · <a href="#repository-layout">Repository layout</a> · <a href="#documentation">Documentation</a></p>
</div>

---

## At a glance

| **23.4105 µg/m³** | **19.39%** | **9 / 12** | **0** |
| :---: | :---: | :---: | :---: |
| Primary forecast MAE | Simulated cost saved by adaptive stopping | External city–outage comparisons won vs. random | Recorded budget violations |

Recorded three-seed experimental results; primary condition: nominal 30% station outage, budget two, unit acquisition costs. These are simulated acquisition experiments, not field deployment metrics.

## The problem

An environmental monitoring network is only as useful as the measurements it can access at decision time. Communication interruptions, delayed records and station outages can leave a forecast engine with incomplete history. Recovering every missing packet may be unnecessary or impossible under a limited request budget.

AeroSense-X estimates which **eligible historical station packet** is expected to improve the forecast most per unit cost. It retrieves selected records, updates the graph state and either continues acquiring or stops. Permanently missing observations cannot be recovered. Future target values are used for offline supervision and evaluation only, never as policy inputs.

<p align="center"><img src="assets/deployment.svg" width="100%" alt="Conceptual urban monitoring and selective historical data retrieval workflow" /></p>
<p align="center"><em>Conceptual application illustration — not a photograph or a validated live deployment.</em></p>

### What is implemented?

- **Dynamic graph forecasting:** masked features, shared GRU encoder, train-only correlation prior, wind-conditioned attention and station reliability.
- **Probabilistic outputs:** noncrossing 0.1, 0.5 and 0.9 quantiles for 1-, 3-, 6- and 12-hour forecasts.
- **Counterfactual utility:** supervised expected downstream MAE reduction from revealing eligible historical packets.
- **Sequential acquisition:** outage-conditioned utility, pairwise ranking and state updates with explicit budget constraints.
- **Adaptive stopping:** stop when the best feasible estimated utility per cost is nonpositive.
- **Decision audit:** exact feasible-subset oracle, regret, repeated random controls, component ablations and empirical Pareto analysis.
- **Transfer stress test:** frozen Beijing-trained forecasting and acquisition models evaluated across four external cities.
- **Reproducibility:** data and checkpoint compatibility checks, deterministic seed settings, atomic checkpoints, resumable cases, numerical tables and offline HTML reports.

## Architecture

```mermaid
flowchart TD
    A[24-hour historical window and observation mask] --> B[Shared GRU temporal encoder]
    B --> C[Wind-conditioned graph attention]
    C --> D[Noncrossing PM2.5 forecast quantiles]
    C --> E[Outage-conditioned utility network]
    D --> E
    F[Candidate eligibility, cost, remaining budget] --> E
    E --> G[Score eligible packets by utility per cost]
    G --> H{Acquire or stop?}
    H -->|Acquire| I[Reveal eligible historical packet and debit budget]
    I --> A
    H -->|Stop| J[Final forecast and acquisition statistics]
```

The forecasting backbone has **27,996 parameters** and the full v1.1 utility network has **20,641 parameters** in the recorded configuration. The latter learns with the forecasting model frozen.

### Learning the value of information

For a visible history mask $M$, define the offline signed utility of candidate $i$ as:

$$g_i = L(M) - L(M^{+i})$$

Here $L$ is mean absolute forecasting error on observed future targets in physical units and $M^{+i}$ reveals only the eligible historical packet. The utility model learns normalized gains with smooth-L1 regression and a pairwise ranking objective. At inference, the greedy score is estimated utility divided by simulated cost. This is supervised utility learning, not reinforcement learning or physical causal identification.

See the [full mathematical protocol](docs/PROTOCOL.md) for objectives, feasibility conditions and the exact oracle.

## Quick start

### 1 · Explore the recorded results — no training required

Download or clone the repository and open **`results/report.html`** in a browser. It uses bundled tables and figures and works offline. GitHub displays HTML as source, so open it locally. Inspect the [primary CSV](results/tables/03_primary.csv) and [all aggregate results](results/tables/02_aggregate.csv) directly on GitHub.

Verify the recorded evidence and reference checkpoint hashes with Python (standard library only):

```bash
python tools/verify_snapshot.py
```

### 2 · Windows one-click execution

Install 64-bit Python 3.10–3.12 (3.12 recommended). Extract the repository first, then double-click:

| Launcher | Purpose |
|---|---|
| `VERIFY_PACKAGE.bat` | Create environment, install dependencies, run unit tests |
| `RUN_SMOKE_TEST.bat` | Small synthetic end-to-end execution |
| `RUN_FULL.bat` | Complete real-data v1.1 experiment pipeline |
| `START_AEROSENSE_X_V11.bat` | Equivalent full-run launcher |

The environment setup selects PyTorch CUDA 12.4 when an NVIDIA GPU is detected, with CPU fallback. Internet access is needed on first setup and for data downloads. Smoke-test metrics are synthetic and must never be confused with the recorded real-data results.

### 3 · Linux / macOS / terminal

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python bootstrap.py
python -m unittest discover -s tests -v
python run_v11.py --profile smoke --device cpu
python run_v11.py --profile final --device auto
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate an existing environment, or invoke `.venv\Scripts\python.exe` directly. Full CPU runs may be lengthy. The recorded run used an RTX 3050 Ti laptop GPU and PyTorch 2.6.0+cu124.

### 4 · Local datasets and resume

```bash
python run_v11.py --profile final --local-data /path/to/beijing.zip --external-data /path/to/five-cities.zip
```

A local directory may also be used. To resume, repeat the same command and configuration. Changed code, data, device or dependency signatures require a fresh output directory (`--output outputs/new_run`). Never overwrite `results/`, the preserved experimental snapshot.

Regenerate a report for an existing run:

```bash
python run_v11.py --profile final --report-only
```

## Data

| Dataset | Coverage | Experimental use |
|---|---|---|
| [Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) | 12 stations; 420,768 station-hour records; March 2013–February 2017 | Training, validation, calibration and retrospective diagnostics |
| [PM2.5 Data of Five Chinese Cities](https://archive.ics.uci.edu/dataset/394/pm2+5+data+of+five+chinese+cities) | Four non-Beijing cities used; 3 stations each; 2014–2015 evaluation | Frozen-policy geographical stress test |

The chronological Beijing split is **65% training / 7.5% validation / 7.5% calibration / 20% test**. Standardization and the correlation prior use training data only. External evaluation uses seven compatible features, frozen Beijing scaling and a uniform graph. Raw datasets are not redistributed. See [data and provenance](docs/DATA.md).

## Benchmark results

### Primary station-outage experiment

Nominal 30% outage (4 of 12 stations), maximum budget 2, unit costs; seeds 17, 42 and 73. Random uses five streams per seed.

| Policy | MAE ↓ | RMSE ↓ | R² ↑ | Mean simulated cost ↓ |
|---|---:|---:|---:|---:|
| **AeroSense-X full** | **23.410** | **42.944** | **0.736** | 2.000 |
| Adaptive stopping | 23.512 | 43.041 | 0.735 | **1.612** |
| Repeated random | 23.552 | 43.084 | 0.734 | 2.000 |
| Count-matched random | 23.642 | 43.165 | 0.733 | 1.612 |
| Previous utility | 23.644 | 43.092 | 0.734 | 2.000 |
| Uncertainty | 23.814 | 43.299 | 0.731 | 2.000 |
| Centrality | 24.030 | 43.658 | 0.727 | 2.000 |
| No acquisition | 24.330 | 44.000 | 0.723 | 0.000 |

Errors in µg/m³. The full policy's MAE is 0.60% lower than repeated random and 3.78% lower than no acquisition. Adaptive stopping saves 19.39% of mean simulated cost with a 0.43% relative MAE increase compared with full acquisition.

<p align="center"><img src="results/figures/01_policy_comparison.png" alt="Primary policy MAE comparison" width="85%" /></p>

### Resource efficiency and statistical evidence

<table><tr><td width="50%"><img src="results/figures/02_pareto.png" alt="Empirical cost accuracy Pareto front" /></td><td width="50%"><img src="results/figures/09_bootstrap.png" alt="Paired temporal bootstrap intervals" /></td></tr><tr><td align="center"><b>Empirical cost–accuracy frontier</b></td><td align="center"><b>Paired MAE differences</b></td></tr></table>

| Comparison | Paired ΔMAE | Individual 95% interval |
|---|---:|---:|
| Full − repeated random | −0.141381 | [−0.189156, −0.101591] |
| Full − centrality | −0.619782 | [−0.736877, −0.516800] |
| Full − previous utility | −0.233430 | [−0.296811, −0.172582] |
| Adaptive stop − count-matched random | −0.130177 | [−0.175341, −0.091587] |
| Full − no sequential training | −0.020172 | [−0.049703, +0.006477] |

Negative differences favor the first policy. The intervals use 2,000 seven-day temporal block-bootstrap repetitions, conditional on the completed training seeds. They are not multiplicity-adjusted. Count-matched random is a conditional control, not an independently deployable stopping policy.

### External geographical validation

<p align="center"><img src="results/figures/05_external.png" alt="Four-city external validation" width="90%" /></p>

| City | Random missingness | Block missingness | Station outage |
|---|---|---|---|
| Chengdu | Full lower MAE | Full lower MAE | Full lower MAE |
| Guangzhou | Full lower MAE | Full lower MAE | Random lower MAE |
| Shanghai | Full lower MAE | Full lower MAE | Random lower MAE |
| Shenyang | Full lower MAE | Full lower MAE | Random lower MAE |

The full policy has lower mean MAE than repeated random in **9 of 12** comparisons and no acquisition in **12 of 12**. Station outages in Guangzhou and Shanghai are statistically inconclusive; Shenyang favors random. Absolute external R² and interval coverage remain limited. See [external results](results/tables/04_external.csv).

### Decision quality and robustness gallery

<table><tr><td width="50%"><img src="results/figures/03_exact_regret.png" alt="Exact hindsight regret" /></td><td width="50%"><img src="results/figures/04_ranking.png" alt="Pairwise ranking accuracy" /></td></tr><tr><td align="center">Exact hindsight regret</td><td align="center">Utility ranking</td></tr><tr><td><img src="results/figures/06_seasonal.png" alt="Monthly forecast error" /></td><td><img src="results/figures/07_coverage.png" alt="Interval coverage" /></td></tr><tr><td align="center">Seasonal robustness</td><td align="center">Prediction interval coverage</td></tr><tr><td><img src="results/figures/10_horizon_error.png" alt="Horizon error" /></td><td><img src="results/figures/08_training.png" alt="Utility training convergence" /></td></tr><tr><td align="center">Multi-horizon error</td><td align="center">Validation learning curves</td></tr></table>

The original ten experimental PNGs are preserved without pixel changes. All results are available as CSV tables. The exact oracle audit includes 256 windows per seed and all feasible subsets including the empty set. The oracle sees future labels and is not a deployable policy.

## Evaluation and limitations

The recorded run completed **123 experiment cases** and **2,435,796 policy-window records**, with zero reported budget violations. Metrics include MAE, RMSE, R², peak precision/recall/F1, pinball loss, interval coverage and width, acquisition cost, per-window regret and runtime.

Important limitations:

- Beijing test data were inspected during earlier development; its results are retrospective diagnostics.
- The primary MAE improvement over repeated random is modest; the mixed-outage comparison is inconclusive.
- Pairwise utility ranking accuracy is approximately 52%; several ablations have lower sampled hindsight regret.
- External results are geographically separated, not independent future-period validation; forecasting reliability under shift is limited.
- Outages, recoverability metadata and costs are simulated. The system is not a validated public-health advisory service or evidence of actual energy or monetary savings.
- Diffusion-GRU and STGCN are adapted baselines, not exact replications of published implementations.

## Repository layout

```text
AeroSense-X/
├── aerosense/             # Data, forecasting, acquisition and reports
│   ├── model.py           # Forecasting architecture
│   ├── data.py            # Preprocessing and chronological windows
│   ├── engine.py          # Original model training and evaluation
│   ├── policy.py          # Outage and recovery simulation
│   ├── v11_policy.py      # Sequential utility, ranking and exact oracle
│   ├── v11_engine.py      # Training, evaluation and audit
│   ├── v11_external.py    # External city dataset adapter
│   └── v11_report.py      # Statistical and graphical reporting
├── reference/            # 27 reusable reference checkpoints + manifests
├── results/              # Frozen real-data snapshot, CSVs, plots and report
├── assets/               # Project banner and conceptual application graphic
├── docs/                 # Protocol, datasets, results and reproducibility
├── tests/                # Automated invariant and compatibility tests
├── tools/                # Snapshot integrity verifier
├── verification/         # Recorded packaging verification logs
├── .github/workflows/    # CPU test workflow
├── bootstrap.py          # Pinned environment setup
├── run_v11.py            # Resumable v1.1 experiment entry point
├── RUN_FULL.bat           # Windows full-run launcher
└── README.md
```

## Reproducibility and verification

The repository includes the original v1.1 computational source and 27 compatible reference weights from the v1.0 runs. Two reporting modules have display-only wording changes. [Provenance](results/provenance.json) records both original and current code hashes. The frozen results are preserved separately from fresh executions. The final v1.1 policy checkpoints and complete per-window traces are not bundled; running the full pipeline retrains these policies and regenerates the detailed cases. Exact numerical reproduction across hardware is not guaranteed.

The included [verification logs](verification/UNIT_TESTS.log) record 16 passing unit tests, an end-to-end synthetic smoke run and a resume check. CI is configured for CPU verification on GitHub; its remote status is not claimed before upload. Full Windows/CUDA reproduction is not part of the packaging check.

## Documentation

| Guide | Details |
|---|---|
| [Experimental protocol](docs/PROTOCOL.md) | Mathematical objectives, architecture and inference workflow |
| [Data and provenance](docs/DATA.md) | Data sources, schema and compatibility |
| [Results](docs/RESULTS.md) | Tables, plots and statistical interpretation |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Setup, resume and troubleshooting |
| [Publishing](docs/PUBLISHING.md) | GitHub setup and repository topics |
| [Changelog](CHANGELOG.md) | Version history |

## License and usage

See [licensing notice](LICENSE-NOTICE.md). No software license has been selected. Original datasets have separate terms. Confirm rights before redistribution; only load checkpoints from trusted sources.

---

<div align="center"><b>AeroSense-X</b> · Reliable forecasts with selective, resource-aware sensing</div>
