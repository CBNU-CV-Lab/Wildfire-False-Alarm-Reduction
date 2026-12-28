# Result files

Values are per training run (seed) or paired summaries; A5000 runs carry the suffix `_a5k`.
Main results use seeds 3–7 (five paired runs per detector).

| Folder | Content | Manuscript items |
|---|---|---|
| `c1/` | Run registry (`C1_01`), run-level IAR/FAR/recall per evaluation set (`C1_02`), paired scale and composition contrasts (`C1_03`, `C1_05`), other evaluation sets (`C1_06`), sensitivity analyses (`C1_09`, `C1_11`), effect sizes with Holm-adjusted p-values (`C1_10`), scale table (`C1_1B`), per-run operating points t_ref (`far_runs_w87.csv`; `_mA_r3` = 120 verified fire/smoke Places365 images excluded), and the scripts that built them | C1: Table 3, Figures 3–5, Tables S4–S9 |
| `c2/` | FP error types and residual FPs by condition, Places365 categories, box-level FP split, denominators | C2: Table 5, Figure 7, Tables S10–S11 |
| `c3/` | Model and verifier registry (`C3_01`, `C3_02`), validation operating points (`C3_03`, `c3_ud_search`), results per run (`C3_05`), paired contrasts (`C3_06`), error analysis (`C3_07`), per-detector contrasts and cost table (`C3_12`) | C3: Tables 6–8, Figures 2, 8–10, Tables S12–S15 |
| `c3/` (`dvf_runs.csv`, `dvf_contrasts.csv`, `build_s13.py`, `table_S13.csv`) | Comparison with the validation TP counts of D as lower bounds; `dvf_contrasts.csv` lists 90% intervals, `table_S13.csv` 95% intervals | Table S13 |
| `verifier_selection/` | Verifier configuration selection: one result file per verifier (`per_verifier/`) and the tables built from them | Tables S1–S2 |
| `sensitivity/` | Leave-one-seed-out and seed-block bootstrap analysis, computed from `c1/` and `c3/` | Table S20 |
| `hpwren/` | HPWREN pre-ignition alarm rates per run and paired contrasts; duplicate check against training pools | Table 4, Figure 6 |
| `latency/` | GPU processing time per repetition and pooled summaries | Table S16 |
| `map/` | mAP@50 and mAP@50:95 per run and per condition | mAP values in the text and supplementary tables |
| `revision_r1/` | Additional analyses for the first revision (E1–E7) | Revision |

Operating points of the final C3 configuration are in `configs/operating_points/`.
