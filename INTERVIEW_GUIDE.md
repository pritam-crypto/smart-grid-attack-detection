# Interview Guide — Smart Grid Cyber Attack Detection

## 1. 30-second answer (memorize this)
"My final-year group project detects cyber attacks on a smart grid. A smart grid uses sensors called PMUs that send
voltage/frequency readings and timestamps to a control centre. Attackers can fake the data or the timestamps.
We trained machine-learning models — Random Forest, XGBoost and LightGBM, plus an ensemble — on PMU data to classify each
reading as Normal, TSA, FDI, Man-in-the-Middle or Replay. It reaches about 98.5% accuracy on a separate test set.
We built a Streamlit web app with live detection, batch detection, SHAP explanations, a real-time simulation and email alerts."

## 2. Simple topics (explain each in 2–3 lines)
| Topic | Simple explanation |
|---|---|
| Smart grid | Power grid connected to the internet/network, so it can be attacked like a computer system. |
| PMU / PDC | PMU = sensor measuring frequency and time. PDC = control centre that collects PMU data. |
| TSA (Timing Signal Attack) | Attacker changes the timestamps, so the control centre uses wrong-time data. |
| FDI (False Data Injection) | Attacker changes measured values (e.g. frequency) so the operator is fooled. |
| Replay attack | Old valid messages are sent again. |
| Man-in-the-Middle | Attacker sits between PMU and PDC and alters messages. |
| Random Forest | Many decision trees vote (bagging). Robust and hard to overfit. |
| XGBoost / LightGBM | Trees built one after another, each fixing the previous errors (boosting). |
| Ensemble (soft voting) | Average the probabilities of the 3 models. Usually more stable than one model. |
| SHAP | Shows which features pushed the model toward its decision — makes the model explainable. |
| Streamlit | Python library to build the web app without HTML/JS. |

## 3. Pipeline in 5 steps
1. **Data**: PMU capture files (TSA and FDI, train and test) with frequency, PMU time, PDC time, interarrival time, etc.
2. **Feature engineering**: interarrival time (seconds), PMU–PDC time drift, frequency deviation from 60 Hz, 5-frame rolling mean/std.
3. **Labels**: Normal/TSA/FDI from the data; Replay and MitM are split out of TSA/FDI using thresholds.
4. **Training**: RF, XGBoost, LightGBM, then soft-vote ensemble; evaluated on a separate test file (accuracy, F1, confusion matrix, ROC).
5. **App**: Streamlit tabs for live, batch, simulation, SHAP, alert log, email alert.

## 4. Questions they will ask — and good answers
**Which part did you do?** (Fill in your own role here, honestly: ______________________. Know the whole pipeline anyway.)

**Why these 3 models?** Tabular data, tree models perform best and are fast. RF is stable, boosting models are accurate; the ensemble combines them.

**Why accuracy alone is not enough?** Classes are imbalanced (Normal is the largest), so we also look at precision, recall, F1, confusion matrix and ROC per class.

**Did you face any problems?** Yes — good story to tell:
- In the TSA data, one feature (`time difference`) was the *same constant number for every attack row*. Boosting models memorised it,
  and fell to 63–78% on the test set because the constant is different in test. We found it by comparing train and test, removed
  that feature, and all models went above 96%. (Lesson: check for data leakage / shortcut features.)
- Normal rows were duplicated in the TSA and FDI files, so we kept them once.
- Streamlit results disappeared when changing a dropdown; fixed with `st.session_state`.

**Limitations?** Replay and MitM labels are created from thresholds, not independent ground truth; data from one testbed; should be tested on more grids.
(Saying this honestly impresses interviewers more than hiding it.)

**How would you improve it?** More real attack data, time-series models (LSTM), cross-validation by time blocks, drift monitoring, real-time streaming (Kafka).

**How is it deployed?** Code on GitHub; app hosted free on Streamlit Community Cloud connected to the repo (see DEPLOYMENT_GUIDE.md).

**How do you stop false alarms?** Confidence threshold slider: alerts are only logged/emailed when the Ensemble confidence passes it.

## 5. Resume lines (use these)
- Built a smart-grid cyber attack detector (Normal/TSA/FDI/MitM/Replay) on PMU data using Random Forest, XGBoost, LightGBM and a soft-voting ensemble — 98.5% test accuracy.
- Diagnosed a shortcut feature that collapsed boosting models to ~63–78% on unseen data; removed it to reach 96–99%.
- Developed a Streamlit app with SHAP explainability, batch CSV scoring, real-time simulation and email alerting; deployed via GitHub + Streamlit Cloud.

## 6. Demo plan (2 minutes)
1. Overview tab → attack distribution. 2. Models tab → confusion matrix. 3. Live Detection → enter PMU–PDC drift ≈ 299 → shows Replay + SHAP.
4. Simulation tab → press Start and show alerts firing.
