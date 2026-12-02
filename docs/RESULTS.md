# Recorded evaluation evidence

`results/` is a frozen snapshot of the completed v1.1 real-data execution, not a runnable cache. New executions write to `outputs/`. The primary setting is nominal 30% station outage (4/12 stations), budget two, unit costs. Three seeds (17, 42, 73); random averages five streams per seed. The exact audit uses 256 windows per seed. Refer to CSVs for exact values.

| File | Contents |
|---|---|
| `01_seed_level.csv` | Seed-level summaries |
| `02_aggregate.csv` | 240 aggregate configurations |
| `03_primary.csv` | Primary policy comparison |
| `04_external.csv` | External city/scenario comparisons |
| `05_exact_regret.csv` | Exact oracle audit |
| `06_paired_bootstrap.csv` | 160 paired temporal intervals |
| `07_ranking.csv` | Ranking statistics |
| `08_pareto.csv` | Cost/MAE operating points |
| `09_horizons.csv` | Horizon-specific results |
| `10_seasonal.csv` | Monthly performance |

The [HTML report](../results/report.html) uses local images and tables. Download/clone the repository and open the file in a browser; GitHub itself shows HTML source. All ten PNG plots come from the real-data run, unmodified. `results/tables/v10_reference/` is historical reference evidence, not the v1.1 result set.

The detailed per-window trace archive and final v1.1 trained policy weights are not included in this public snapshot. The full runner regenerates these artifacts, and results may differ due to device, dependency and nondeterminism differences. The 27 reference weights used to initialize the original forecasting models and comparator utilities are included. The final policy lock contains recorded weight hashes, not the weights themselves.

## Statistical interpretation

Beijing was inspected during earlier development. Treat these tests as retrospective diagnostics. Temporal block bootstrap uses 2,000 draws and seven-day contiguous blocks, averaging repeated random streams within seed and pooling sums/counts across seeds. Intervals are conditional on trained seeds and not corrected for multiple comparisons. The external cities are geographically separated, not independent future calendar periods. Exact oracle accesses future targets and is not deployable. Costs are simulated units, not measured money or energy.
