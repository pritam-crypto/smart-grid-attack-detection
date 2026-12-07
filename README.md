# 🛡️ Smart Grid Cyber Attack Detection System

Detects cyber attacks on a smart grid from **PMU (Phasor Measurement Unit)** data using machine learning.
Final-year B.Tech project (AI & ML) — group project.

## What it does
| Class | Meaning |
|---|---|
| Normal | Healthy PMU traffic |
| TSA | Timing Signal Attack – manipulated timestamps |
| FDI | False Data Injection – corrupted measurements |
| Man-in-the-Middle | Messages intercepted/altered between PMU and PDC |
| Replay | Old valid frames re-sent |

**Models:** Random Forest, XGBoost, LightGBM + a soft-voting Ensemble (average of the 3 probability outputs).
**App features:** dataset overview · model comparison (confusion matrix, F1, ROC) · live single-reading detection with
**SHAP explanations** · batch CSV detection · real-time simulation · alert log · optional Gmail alerts.

## Run locally
```bash
git clone https://github.com/<your-username>/smart-grid-attack-detection.git
cd smart-grid-attack-detection
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run smart_grid_detector.py
```
The four CSV files in `data/` load automatically. First start trains the models (~1–2 min), then it is cached.

## Project structure
```
smart_grid_detector.py   main Streamlit app (preprocessing, training, all tabs)
data/                    Clean_TSA_Combined/Test.csv, Clean_FDI_Combined/Test.csv
requirements.txt         dependencies
.streamlit/              config + secrets example
INTERVIEW_GUIDE.md       how to explain this project
DEPLOYMENT_GUIDE.md      GitHub + Streamlit Cloud steps
CHANGES.md               bugs fixed vs the original code
```

## Results (test set, 42,393 PMU frames)
| Model | Accuracy |
|---|---|
| Random Forest | 98.62% |
| XGBoost | 96.49% |
| LightGBM | 98.16% |
| Ensemble | 98.51% |

## Known limitations (be honest about these)
- The raw data only has labels Normal / TSA / FDI. **Replay** and **Man-in-the-Middle** are sub-classes created with
  data-driven thresholds (`pmu_pdc_diff ≥ 299.12`, `iat_rolling_std ≥ 0.00705`), so those two classes are rule-derived, not independently labelled.
- Data is from one simulated testbed capture; results may not transfer to other grids without retraining.
- Gmail credentials must come from secrets/environment, never from the code.
