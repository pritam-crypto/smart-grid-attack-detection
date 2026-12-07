# What was fixed vs the original code

| # | Problem in original | Fix |
|---|---|---|
| 1 | **Shortcut feature**: in TSA files `time difference` is one constant for all attack rows (0.7832 train / 1.1352 test). XGBoost fell to ~78% and LightGBM ~63% on test. | Removed `tdiff_seconds` and `tdiff_rolling_mean`. Now RF 98.6 / XGB 96.5 / LGBM 98.2 / Ensemble 98.5 %. |
| 2 | Widgets (SHAP selectbox, batch SHAP model) were inside `if button:` blocks, so changing them wiped the results. | Results stored in `st.session_state`. |
| 3 | "Fraction of second" input limited to 0–1, but data range is 0–~967 ms. | Input range 0–1000 ms. |
| 4 | `msg_quality_num` and `is_time_sync` are constant (all 0); `fraction_anomaly` duplicates `Fraction of second`. | Removed from features. |
| 5 | Normal rows duplicated (same capture in TSA and FDI files) → Normal counted twice. | Normal kept once. |
| 6 | Cache function received 36 MB of bytes → hashed on every rerun (slow). | Key by file name/size; data passed unhashed. |
| 7 | `file.read()` returns empty bytes on rerun. | `getvalue()`. |
| 8 | `VotingClassifier` re-trained the 3 models again (2x time/memory). | Own `SoftVoteEnsemble` averaging the trained models. |
| 9 | Simulation predicted row by row (very slow), and test set begins with Normal rows only. | One batch prediction, random start position, fewer chart redraws. |
| 10 | Deprecated `use_label_encoder`, `use_container_width`. | Removed / `width="stretch"`. |
| 11 | Email password typed into sidebar only; nothing for secrets. | Reads `st.secrets` / environment variables. |
| 12 | Batch upload crashed on wrong columns. | Column check with clear error message. |
| 13 | Datasets had to be uploaded manually each time (breaks deployment). | Auto-load from `data/`; uploads still override. |
| 14 | Random Forest too large for free hosting. | 100 trees, `min_samples_leaf=2`; peak ≈ 600 MB. |

## Not changed (known limitations)
- Replay / Man-in-the-Middle are threshold-derived sub-labels (not independent ground truth).
- `pmu_pdc_diff` wraps at the hour boundary (≈3,599 s) for ~6.4k TSA rows; kept so the original label thresholds stay valid.
- `iot_network_intrusion_data.csv` was uploaded but is not used by this app, so it is not included.
