# Reproduction map

Each manuscript display item and reported number, with the script that produces it
and the data it consumes.

| Display item / number | Script | Data | Status |
|---|---|---|---|
| Table 1 | — editorial | — | n/a |
| Figure 1 — loop schematic | none (drawn) | — | schematic, no script |
| Figure 2a,b — Omega at W=1 | `scripts/fig2_omega_w1.py` | `results/closure/series_c1.npz`, `omega_w1_c1.csv`, `sweep_c3.csv` | complete |
| Figure 3 — band occupancy by W | `scripts/fig3_sweep.py` | `results/closure/sweep_c*.csv` | complete |
| Figure 4a–d — contribution | `scripts/fig4_v5.py` | `results/contribution/c1_nulls.csv`, `c3_nulls.csv` | complete |
| Figure 5a–c — controls | `scripts/fig5.py` | `results/contribution/c1_controls.csv`, `c2_controls.csv` | complete |
| C1 clears 25 / 36 / 24 | `scripts/run_c1.py` | `results/contribution/c1_nulls.csv` | complete |
| C2 four pooled cells clear | `scripts/run_c2.py`, `run_c2b.py` | `results/contribution/c2_nulls*.csv` | complete |
| C3 clears 619 / 781 / 143 | `scripts/run_c3.py` | `results/contribution/c3_nulls.csv`, column `counts_as_clearing` | complete |
| C3 eligibility 2,171 of 2,502 | `scripts/prep_c3b.py`, `src/c3_pairing_audit.py` | `data/c3/c3_manifest.csv` | complete |
| Control reductions 92.0 / 86.8 / 90.0% | `scripts/controls.py`, `controls_c2.py` | `results/contribution/c1_controls.csv`, `c2_controls.csv` | complete |
| Control cosine 0.53 / 0.48 / 0.37 | `scripts/cos_c1.py`, `controls_c2.py` | `results/contribution/c1_cos.csv` | complete |
| Calibration long, type-I 0.045 | `scripts/calib.py` | `results/calibration/calibration.csv` | complete |
| Calibration short, type-I 0.028 | `scripts/calib_short.py` | `results/calibration/calibration_short.csv` | complete |
| Symbolization sensitivity, ten configurations | `scripts/run_sensitivity.py` | `results/sensitivity/grid_*.csv`, `grid_summary.csv` | complete |
| Controls under mpnet, 87.4 / 86.8 / 88.1% over ten cells | `scripts/run_controls_sensitivity.py`, `run_controls_c2_sensitivity.py` | `results/sensitivity/controls_*.csv` | complete |
| C1 block check, Supplementary Table 3 | `scripts/run_block_check.py` | `results/sensitivity/block_check_*.csv`, `block_check_manifest.json` | complete |
| Supplementary Tables 1-2, synthetic checks | `supplementary/serial_ci/validate_markov_extension.py`, `validate_serial_ci.py` | `supplementary/serial_ci/results/` | complete |
| Length / prefix analysis | `scripts/prefix.py` | `results/contribution/prefix.csv` | complete |
| Table 3 and Supplementary Table 4, simulated seam faults | `scripts/robustness/faults.py`, `faults_fast.py`, `stream_summary.py` | `results/robustness/faults_*.csv` | complete |
| Supplementary Table 5, undamaged logs | `scripts/robustness/undamaged_jsd.py` | `results/robustness/undamaged_c*.csv` | complete |
| Supplementary Table 6, encoders | `scripts/robustness/encoders.py`, `encoder_summary.py` | `results/robustness/grid_*.csv`, `encoder_summary.csv` | complete |
| Supplementary Tables 7, 8 and 10, starting points, length, all records | `scripts/robustness/starts_c1.py`, `starts_c3.py`, `check_numbers.py` | `results/robustness/starts_*.csv` | complete |
| Supplementary Tables 9 and 10, public multi-user corpus | `scripts/robustness/wildchat_select.py`, `wildchat_analysis.py` | `results/robustness/wildchat_*.csv` | complete |
| Omega counts, 57 of 58 and 1,025 vs 1,015 | `scripts/omega_counts.py` | `results/closure/omega_w1_*.csv` | complete |
| Window bands W=2 … W=50 | `scripts/omega_sweep.py`, `scripts/sweep_summary.py` | `results/closure/sweep_c*.csv` | complete |
| D1 bound verification | `src/verify_d1_proof.py`, `src/verify_band_scaling.py` | analytic | complete |
| Estimator verification | `src/verify_estimator.py` | analytic | complete |
| C2 generation pipeline | `src/generate.py`, `seam_log.py`, `seam_run.py`, `pilot_gate.py`, `task_hidden_spec.py`, `task_hidden_incident.py` | — | requires a local model endpoint and API keys |

Closure provenance, column dictionary and run order are in `docs/closure_provenance.md`.
Figure 2 panel a reads `results/closure/series_c1.npz`, the per-turn series for C1; it
contains Omega values only and no message text.

All scripts resolve their inputs and outputs relative to the repository, so they can be run
from any directory:

```
pip install -r requirements.txt
python scripts/run_c3.py        # writes results/contribution/c3_nulls.csv
python scripts/fig4_v5.py       # writes figures/fig4_epsilon.png
```

C2 uses all 25 turns of each run for closure. The contribution analysis excludes the first turn,
which leaves 24 turns and 23 triples per run.

For C3, unpack the public PhotoBook logs into `data/c3/photobook_raw/` (or pass their folder as
the first argument) and run `scripts/prep_c3b.py`; it writes `c3_pairs.csv`, which `run_c3.py` reads.

C1 source is not in the repository, so `scripts/run_c1.py` expects
`data/c1/source/turns_all_ts.csv` and will not run without it. The C1 results it would
produce are already in `results/contribution/`.

## Sensitivity analysis

`scripts/run_sensitivity.py` repeats the C1 directional comparison across ten
configurations: two embedding models (all-MiniLM-L6-v2, all-mpnet-base-v2) crossed with
the declared symbol count, k-1 (never below 2, that is max(2, k-1)), k+1, a shared prompt/response alphabet, and k fixed at 2
across all record lengths. Each uses the full 2,000-permutation conditional reference.

The MiniLM declared-k configuration reproduces the published result exactly (20 of 24
negative, median -0.0545). All ten are negative and significant; bilaterally clearing
records range from 11 to 30, the median difference from -0.028 to -0.067, and the largest
significance value is 0.041.

It needs the C1 source, which is not released, plus local copies of the two embedding
models. Set `SCC_TURNS`, `SCC_MINILM` and `SCC_MPNET` to point at them. Embeddings are
cached under `results/sensitivity/cache/`, so re-runs are immediate.

## Serial-dependence check

`scripts/run_block_check.py` repeats the C1 directional comparison under the centred
block reference of Supplementary Note 3, using `supplementary/serial_ci/serial_ci.py`
unchanged (the script checks its SHA-256 before running). Block lengths 8, 16 and 32
were fixed in advance; a length is used only for records with at least five blocks of
transitions; 1,999 draws, plus-one rank, clear at p < 0.05, both sides must clear.
The script first verifies that it reproduces the published grid exactly, then writes
each test to `results/sensitivity/block_check_results.csv` as it completes, so an
interrupted run resumes. Result: 20 of 23, 20 of 24 and 14 of 17 negative at the three
lengths, medians -0.054, -0.051 and -0.049. Like the sensitivity analysis, it needs the
C1 source and the cached MiniLM embeddings (`SCC_TURNS`, `SCC_CACHE`).

## C3 counts and saturated readings

620 second-speaker and 784 first-speaker readings exceed the permutation reference. One and
three of them are saturated (epsilon_A >= 0.99); they are flagged and not counted as clearing,
which leaves 619 and 781. The 143 games in which both sides clear are not affected. The last
column of `c3_nulls.csv`, `counts_as_clearing`, holds the reported value.

## Robustness analyses

`python scripts/robustness/check_numbers.py` recomputes the reported numbers from
`results/robustness/`; its output is kept in `results/robustness/check_output.txt`.

**Simulated seam faults.** The sent window is kept as logged and the received window is
damaged in a declared way. C2 can be repeated from this repository (Node.js is needed for the
tokenizer):

```
cd scripts/robustness && npm install
python prep_c2.py work
python faults.py C2 work/c2.json work/out 5 10
python undamaged_jsd.py C2 work/c2.json work/out
```

For C3, `prep_c3.py` starts from the public PhotoBook logs. C1 text is not released;
`faults_c1_streams.csv` gives its counts per message stream.

**Encoders and starting points.** `encoders.py` repeats the C1 comparison with the full message
text (MiniLM, in pieces) and with nomic-embed-text-v1.5, which needs transformers 5.5 or newer.
`encoder_summary.csv` holds the Holm value over the ten added configurations in `holm_over_ten`.
`starts_c1.py` and `starts_c3.py` repeat the declared configuration from 50 and 5 k-means
starting points.

**Public multi-user corpus.** `wildchat_select.py` downloads WildChat-4.8M at the recorded
revision and applies the selection rules; `wildchat_analysis.py` computes the contribution.
`wildchat_sample.csv` lists the 1,412 conversations by their public identifier. The text is not
redistributed. `wildchat_1M_selection.csv` gives the counts for the smaller release.
