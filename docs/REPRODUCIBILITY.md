# Reproducibility and troubleshooting

## Reproduce

1. Install 64-bit Python 3.10–3.12 (3.12 recommended). On Windows, run `VERIFY_PACKAGE.bat`, then `RUN_SMOKE_TEST.bat`, then `RUN_FULL.bat` when ready for the full experiments.
2. The full run checks data hashes, feature schema, normalization and graph against the bundled reference checkpoints. Missing dependencies and data are fetched online. If hashes differ, restore the original dataset, do not bypass checks.
3. The full runner retrains v1.1 utility policies and two adapted graph baselines. The original graph forecasters and utility comparators reuse bundled weights. The final v1.1 checkpoints from the recorded run were not supplied as a standalone archive.
4. Resume with the same command/configuration and output directory. A changed code/config/device or Torch version changes the run signature; use a fresh `--output` directory. Existing completed units are cached. A partially completed unit may repeat.
5. Completion requires all stages including external data; `COMPLETE.json` is the marker. Report regeneration: `python run_v11.py --profile final --report-only`.

## Troubleshooting

- **Python not supported:** install 3.12 and recreate `.venv` if needed.
- **CUDA unavailable:** check driver and `nvidia-smi`; use `--device cpu` or `AEROSENSE_CPU=1` before first environment setup. CPU full runs can take substantially longer.
- **Download failed:** provide a local data ZIP/directory with `--local-data` or `--external-data`. External RAR extraction requires compatible `tar`; use ZIP/CSV if unavailable.
- **Signature mismatch:** choose a new `--output` folder; never overwrite recorded `results/`.
- **Memory or disk pressure:** close other workloads and reserve several GB. The final profile uses a fixed batch size of 96; smoke is intentionally smaller and does not validate real performance.

## Verification scope

The recorded full run used RTX 3050 Ti laptop GPU and PyTorch 2.6.0+cu124. Current packaging tests use the available Linux CPU environment; full Windows/CUDA rerun and data downloads are not repeated during packaging. `results/provenance.json` records original run code hashes and the two display-only report edits. Legacy internal profile identifiers are retained for compatibility.

Only load trusted checkpoints; local training resume uses serialized PyTorch optimizer state. See [data notes](DATA.md) and [experimental protocol](PROTOCOL.md).
