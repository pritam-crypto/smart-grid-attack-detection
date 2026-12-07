# =====================================================
# SMART GRID CYBER ATTACK DETECTION SYSTEM  (corrected version)
# Classes : Normal, TSA, FDI, Man-in-the-Middle, Replay
# Models  : Random Forest + XGBoost + LightGBM + Soft-vote Ensemble
# Extras  : SHAP, Batch detection, Real-time simulation, Email alert
# Run     : streamlit run smart_grid_detector.py
# =====================================================

import io
import os
import smtplib
import time
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, roc_curve)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(page_title="Smart Grid Attack Detection",
                   page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.alert-critical {background-color:#ff4b4b18;border:1.5px solid #ff4b4b;
                 border-radius:10px;padding:16px 20px;margin:8px 0;}
.alert-warning  {background-color:#ffa50018;border:1.5px solid #ffa500;
                 border-radius:10px;padding:16px 20px;margin:8px 0;}
.alert-normal   {background-color:#00c85118;border:1.5px solid #00c851;
                 border-radius:10px;padding:16px 20px;margin:8px 0;}
</style>
""", unsafe_allow_html=True)

# =====================================================
# SESSION STATE
# =====================================================

for key, default in [("alert_log", []), ("live_result", None),
                     ("batch_result", None), ("sim_result", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# =====================================================
# CONSTANTS
# =====================================================

DATA_DIR = Path(__file__).parent / "data"
DATA_FILES = {
    "tsa_train": "Clean_TSA_Combined.csv",
    "fdi_train": "Clean_FDI_Combined.csv",
    "tsa_test":  "Clean_TSA_Test.csv",
    "fdi_test":  "Clean_FDI_Test.csv",
}

# FIX 1: removed 'msg_quality_num' and 'is_time_sync' (constant = 0 in every row)
#        and 'fraction_anomaly' (exact copy of 'Fraction of second').
# FIX 2: removed 'tdiff_seconds' and 'tdiff_rolling_mean'. In the TSA files every attack
#        row has the SAME constant value (0.7832 in train, 1.1352 in test) - a recording
#        artifact. XGBoost/LightGBM memorised it and dropped to ~63-78% on the test set.
FEATURES = [
    'Actual frequency value', 'Fraction of second',
    'iat_seconds', 'pmu_pdc_diff', 'freq_deviation',
    'iat_rolling_mean', 'iat_rolling_std', 'pmu_pdc_rolling',
]

REQUIRED_RAW_COLUMNS = [
    'Actual frequency value', 'Fraction of second', 'interarrival time',
    'PMU time', 'PDC time',
]

ATTACK_SEVERITY = {
    "Normal":            ("✅ Normal Traffic",           "normal",   "#00c851"),
    "TSA":               ("⚠️ Timing Signal Attack",     "warning",  "#ffa500"),
    "FDI":               ("🚨 False Data Injection",     "critical", "#ff4b4b"),
    "Man-in-the-Middle": ("🚨 Man-in-the-Middle Attack", "critical", "#ff4b4b"),
    "Replay":            ("⚠️ Replay Attack",            "warning",  "#ffa500"),
}

ATTACK_DESCRIPTIONS = {
    "Normal":            "No anomaly detected. PMU readings within normal bounds.",
    "TSA":               "Timing Signal Attack: manipulated PMU timestamps cause measurement errors.",
    "FDI":               "False Data Injection: corrupted sensor measurements sent to control system.",
    "Man-in-the-Middle": "MitM Attack: attacker intercepts and alters messages between PMU and PDC.",
    "Replay":            "Replay Attack: old valid PMU frames re-transmitted to deceive the system.",
}

MODEL_COLORS = {'Random Forest': '#636EFA', 'XGBoost': '#EF553B',
                'LightGBM': '#00CC96', 'Ensemble (Voting)': '#AB63FA'}
PALETTE = ['#00c851', '#636EFA', '#ff4b4b', '#AB63FA', '#ffa500']
BASE_MODELS = ['Random Forest', 'XGBoost', 'LightGBM']
ALL_MODELS = ['Ensemble (Voting)'] + BASE_MODELS

# Sub-labels are derived from these data-driven thresholds (see README).
TSA_PDC_THRESHOLD = 299.1227
FDI_IAT_THRESHOLD = 0.007053

# =====================================================
# TIME HELPERS
# =====================================================


def time_to_seconds(t):
    try:
        parts = str(t).split(':')
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except Exception:
        pass
    return np.nan


def extract_min_sec(t):
    try:
        parts = str(t).split(':')
        return int(parts[-2]) * 60 + float(parts[-1])
    except Exception:
        return np.nan

# =====================================================
# PREPROCESSING
# =====================================================


def preprocess_pmu(df):
    df = df.copy()
    df['iat_seconds']   = df['interarrival time'].apply(time_to_seconds)
    pmu_sec = df['PMU time'].apply(extract_min_sec)
    pdc_sec = df['PDC time'].apply(extract_min_sec)
    df['pmu_pdc_diff']  = (pdc_sec - pmu_sec).abs()
    df['freq_deviation'] = (df['Actual frequency value'] - 60.0).abs()

    df['iat_rolling_mean']   = df['iat_seconds'].rolling(5, min_periods=1).mean()
    df['iat_rolling_std']    = df['iat_seconds'].rolling(5, min_periods=1).std().fillna(0)
    df['pmu_pdc_rolling']    = df['pmu_pdc_diff'].rolling(5, min_periods=1).mean()

    for col in FEATURES:
        df[col] = df[col].fillna(df[col].median())
    return df


def expand_attack_labels(df):
    """Split TSA -> TSA/Replay and FDI -> FDI/Man-in-the-Middle using thresholds."""
    df = df.copy()
    labels = df['attack_type'].copy()
    labels[(df['attack_type'] == 'TSA') & (df['pmu_pdc_diff'] >= TSA_PDC_THRESHOLD)] = 'Replay'
    labels[(df['attack_type'] == 'FDI') & (df['iat_rolling_std'] >= FDI_IAT_THRESHOLD)] = 'Man-in-the-Middle'
    df['attack_type_expanded'] = labels
    return df


def build_dataset(tsa_raw, fdi_raw):
    """FIX: TSA and FDI files both contain the same Normal capture.
    Keep Normal rows only once so Normal is not double-counted."""
    tsa = preprocess_pmu(tsa_raw)
    fdi = preprocess_pmu(fdi_raw)
    fdi = fdi[fdi['attack_type'] != 'Normal']
    return expand_attack_labels(pd.concat([tsa, fdi], ignore_index=True))

# =====================================================
# ENSEMBLE (soft voting = average of the 3 models' probabilities)
# =====================================================


class SoftVoteEnsemble:
    """FIX: sklearn's VotingClassifier re-trains all 3 models a second time.
    This averages the already-trained models instead (same result, 2x faster)."""

    def __init__(self, models):
        self.models = list(models)

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

# =====================================================
# EMAIL ALERT
# =====================================================


def send_email_alert(sender, password, recipient, attack_type, confidence, timestamp):
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = f"Smart Grid Alert: {attack_type} Detected"
        msg['From'] = sender
        msg['To'] = recipient
        html = f"""
        <html><body>
        <h2 style="color:#ff4b4b">Smart Grid Cyber Attack Detected</h2>
        <table style="border-collapse:collapse;width:400px">
          <tr><td style="padding:8px;background:#f5f5f5"><b>Attack Type</b></td>
              <td style="padding:8px">{attack_type}</td></tr>
          <tr><td style="padding:8px;background:#f5f5f5"><b>Confidence</b></td>
              <td style="padding:8px">{confidence:.1f}%</td></tr>
          <tr><td style="padding:8px;background:#f5f5f5"><b>Timestamp</b></td>
              <td style="padding:8px">{timestamp}</td></tr>
          <tr><td style="padding:8px;background:#f5f5f5"><b>Description</b></td>
              <td style="padding:8px">{ATTACK_DESCRIPTIONS.get(attack_type, '')}</td></tr>
        </table>
        </body></html>"""
        msg.attach(MIMEText(html, 'html'))
        with smtplib.SMTP_SSL('smtp.gmail.com', 465, timeout=20) as server:
            server.login(sender, password)
            server.sendmail(sender, recipient, msg.as_string())
        return True, "Email sent successfully!"
    except Exception as e:
        return False, str(e)

# =====================================================
# MODEL TRAINING (cached)
# =====================================================


def read_csv_any(src):
    return pd.read_csv(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src,
                       low_memory=False)


@st.cache_resource(show_spinner=False)
def train_all_models(cache_key, _sources):
    """cache_key is a small tuple (names/sizes). `_sources` starts with an underscore so
    Streamlit does NOT hash the 36 MB of data on every rerun (that was slow before)."""
    train_df = build_dataset(read_csv_any(_sources['tsa_train']), read_csv_any(_sources['fdi_train']))
    test_df  = build_dataset(read_csv_any(_sources['tsa_test']),  read_csv_any(_sources['fdi_test']))

    le = LabelEncoder()
    y_train = le.fit_transform(train_df['attack_type_expanded'])
    y_test  = le.transform(test_df['attack_type_expanded'])
    X_train = train_df[FEATURES].values
    X_test  = test_df[FEATURES].values

    rf = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                random_state=42, n_jobs=-1)
    xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                        eval_metric='mlogloss', random_state=42, n_jobs=-1, verbosity=0)
    lgbm = LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.1,
                          random_state=42, n_jobs=-1, verbose=-1)
    for m in (rf, xgb, lgbm):
        m.fit(X_train, y_train)

    models = {'Random Forest': rf, 'XGBoost': xgb, 'LightGBM': lgbm,
              'Ensemble (Voting)': SoftVoteEnsemble([rf, xgb, lgbm])}
    probas = {n: m.predict_proba(X_test) for n, m in models.items()}
    preds  = {n: p.argmax(axis=1) for n, p in probas.items()}
    accs   = {n: accuracy_score(y_test, p) for n, p in preds.items()}

    explainers = {'Random Forest': shap.TreeExplainer(rf),
                  'XGBoost': shap.TreeExplainer(xgb),
                  'LightGBM': shap.TreeExplainer(lgbm)}

    return dict(models=models, le=le, preds=preds, probas=probas, accs=accs,
                y_test=y_test, X_test=X_test, train_df=train_df, test_df=test_df,
                shap_explainers=explainers)


def shap_for_class(explainer, X, class_idx):
    """Return SHAP values (n_samples, n_features) for one class, for any SHAP output layout."""
    sv = explainer.shap_values(X)
    if isinstance(sv, list):                 # older SHAP: list of (n, f) per class
        return sv[class_idx]
    sv = np.asarray(sv)
    if sv.ndim == 3:                         # newer SHAP: (n, f, classes)
        return sv[:, :, class_idx]
    return sv

# =====================================================
# HEADER + SIDEBAR
# =====================================================

st.markdown("# 🛡️ Smart Grid Cyber Attack Detection System")
st.markdown("**PMU-based · 4 Attack Types · 3 ML Models + Ensemble · "
            "SHAP · Batch · Real-time Simulation · Email Alert**")

st.sidebar.title("📂 Datasets")
st.sidebar.caption("Datasets in the `data/` folder load automatically. "
                   "Upload files here only to override them.")
up = {
    "tsa_train": st.sidebar.file_uploader("TSA Combined (Train)", type='csv', key='tsa_tr'),
    "fdi_train": st.sidebar.file_uploader("FDI Combined (Train)", type='csv', key='fdi_tr'),
    "tsa_test":  st.sidebar.file_uploader("TSA Test", type='csv', key='tsa_te'),
    "fdi_test":  st.sidebar.file_uploader("FDI Test", type='csv', key='fdi_te'),
}

st.sidebar.markdown("---")
st.sidebar.markdown("**⚙️ Detection Settings**")
conf_threshold = st.sidebar.slider("Alert confidence threshold (%)", 50, 95, 70) / 100

st.sidebar.markdown("---")
st.sidebar.markdown("**📧 Email Alert Settings**")
email_enabled   = st.sidebar.checkbox("Enable Email Alerts")
# Credentials can come from Streamlit secrets / environment so they never live in code.
_secret = lambda k: st.secrets.get(k, os.environ.get(k.upper(), "")) if hasattr(st, "secrets") else ""
try:
    default_sender = _secret("sender_email")
    default_pass   = _secret("sender_app_password")
except Exception:
    default_sender, default_pass = "", ""
sender_email    = st.sidebar.text_input("Sender Gmail", value=default_sender, placeholder="yourapp@gmail.com")
sender_password = st.sidebar.text_input("Gmail App Password", value=default_pass, type="password",
                                        help="Use a Gmail App Password, not your login password")
recipient_email = st.sidebar.text_input("Alert Recipient Email")

st.sidebar.markdown("---")
st.sidebar.markdown("**Attack Severity Legend**")
for k, (_, _, col) in ATTACK_SEVERITY.items():
    st.sidebar.markdown(f"<span style='color:{col}'>■</span> **{k}**", unsafe_allow_html=True)

# =====================================================
# LOAD DATA SOURCES (uploads override data/ folder)
# =====================================================

sources, cache_key, missing = {}, [], []
for k, fname in DATA_FILES.items():
    if up[k] is not None:
        sources[k] = up[k].getvalue()          # FIX: getvalue() is safe on every rerun (read() is not)
        cache_key.append((k, up[k].name, up[k].size))
    elif (DATA_DIR / fname).exists():
        sources[k] = str(DATA_DIR / fname)
        cache_key.append((k, fname, (DATA_DIR / fname).stat().st_size))
    else:
        missing.append(fname)

if missing:
    st.info("👈 Upload the missing CSV file(s) in the sidebar, or place them in the `data/` folder:")
    st.markdown("\n".join(f"- `{m}`" for m in missing))
    st.stop()

with st.spinner("🔄 Training Random Forest · XGBoost · LightGBM · Ensemble (first run only)…"):
    R = train_all_models(tuple(cache_key), sources)

models, le, preds, probas, accs = R['models'], R['le'], R['preds'], R['probas'], R['accs']
y_test, X_test, train_df = R['y_test'], R['X_test'], R['train_df']
shap_explainers = R['shap_explainers']
classes = le.classes_

# =====================================================
# TOP METRICS
# =====================================================

st.markdown("---")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("🌲 Random Forest", f"{accs['Random Forest']*100:.2f}%", "test accuracy")
c2.metric("⚡ XGBoost",       f"{accs['XGBoost']*100:.2f}%",       "test accuracy")
c3.metric("💡 LightGBM",      f"{accs['LightGBM']*100:.2f}%",      "test accuracy")
c4.metric("🏆 Ensemble",      f"{accs['Ensemble (Voting)']*100:.2f}%", "test accuracy")
c5.metric("📊 Test Records",  f"{len(y_test):,}", "PMU samples")
st.markdown("---")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview", "🤖 Models", "🔍 Live Detection", "📁 Batch Detection",
    "📺 Simulation", "🚨 Alert Log", "📋 Reports & ROC"])

# ─────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Training Data — Attack Distribution")
    counts = train_df['attack_type_expanded'].value_counts().reset_index()
    counts.columns = ['Attack Type', 'Count']
    a, b = st.columns(2)
    with a:
        fig = px.bar(counts, x='Attack Type', y='Count', color='Attack Type',
                     title='Attack Type Count', text_auto=True, color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = px.pie(counts, names='Attack Type', values='Count', title='Attack Type Share',
                     hole=0.4, color_discrete_sequence=PALETTE)
        fig.update_layout(height=360)
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("Attack Type Descriptions")
    for attack, desc in ATTACK_DESCRIPTIONS.items():
        lbl, _, col = ATTACK_SEVERITY[attack]
        st.markdown(f'<div style="border-left:4px solid {col};padding:8px 14px;margin:5px 0;'
                    f'border-radius:4px"><strong>{lbl}</strong><br>'
                    f'<span style="font-size:13px;color:#777">{desc}</span></div>',
                    unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Feature Distribution by Attack Type")
    feat = st.selectbox("Choose feature:", FEATURES)
    sample = train_df.sample(min(5000, len(train_df)), random_state=1)
    fig = px.box(sample, x='attack_type_expanded', y=feat, color='attack_type_expanded',
                 title=f'"{feat}" by Attack Type', color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig, width="stretch")

# ─────────────────────────────────────────────────────
# TAB 2 — MODELS
# ─────────────────────────────────────────────────────
with tab2:
    st.subheader("Accuracy Comparison")
    acc_df = pd.DataFrame({'Model': list(accs), 'Accuracy (%)': [v*100 for v in accs.values()]})
    fig = px.bar(acc_df, x='Model', y='Accuracy (%)', color='Model', color_discrete_map=MODEL_COLORS,
                 text_auto='.2f', title='Test Set Accuracy — All 4 Models')
    fig.update_layout(showlegend=False, height=320, yaxis_range=[0, 105])
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("Confusion Matrix")
    sel_model = st.selectbox("Select model:", list(models), key='cm_m')
    cm = confusion_matrix(y_test, preds[sel_model])
    fig = px.imshow(cm, x=classes, y=classes, text_auto=True,
                    labels=dict(x="Predicted", y="Actual"),
                    title=f'{sel_model} — Confusion Matrix', color_continuous_scale='Blues')
    fig.update_layout(height=440)
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("Per-Class Precision / Recall / F1")
    rep = classification_report(y_test, preds[sel_model], target_names=classes, output_dict=True)
    rep_df = pd.DataFrame(rep).T.loc[list(classes), ['precision', 'recall', 'f1-score']].round(4)
    fig = go.Figure()
    for metric, color in [('precision', '#636EFA'), ('recall', '#EF553B'), ('f1-score', '#00CC96')]:
        fig.add_trace(go.Bar(name=metric, x=rep_df.index, y=rep_df[metric], marker_color=color))
    fig.update_layout(barmode='group', height=360, yaxis_range=[0, 1.1],
                      title=f'{sel_model} — Precision / Recall / F1')
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("Feature Importance")
    fi_model = st.selectbox("Model:", BASE_MODELS, key='fi_m')
    fi_df = pd.DataFrame({'Feature': FEATURES,
                          'Importance': models[fi_model].feature_importances_}).sort_values('Importance')
    fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h', color='Importance',
                 color_continuous_scale='Viridis', title=f'{fi_model} — Feature Importance')
    fig.update_layout(height=440)
    st.plotly_chart(fig, width="stretch")

# ─────────────────────────────────────────────────────
# TAB 3 — LIVE DETECTION + SHAP
# FIX: results are stored in session_state, so changing the SHAP selectbox
# no longer makes the whole result disappear.
# ─────────────────────────────────────────────────────
with tab3:
    st.subheader("🔍 Live Detection")
    st.caption("Enter PMU sensor readings. All 3 models vote; the Ensemble gives the final decision.")

    ca, cb, cc = st.columns(3)
    with ca:
        st.markdown("**⏱️ Timing**")
        freq_val    = st.number_input("Actual Frequency (Hz)", 59.80, 60.30, 60.00, step=0.001, format="%.3f")
        iat_val     = st.number_input("Interarrival Time (s)", 0.0, 5.0, 0.047, step=0.001, format="%.3f")
        pmu_pdc_val = st.number_input("PMU–PDC Drift (s)",     0.0, 3600.0, 0.9, step=0.1, format="%.3f")
    with cb:
        st.markdown("**📡 Signal**")
        # FIX: real data ranges 0–~967 (milliseconds), old input only allowed 0–1
        frac_val = st.number_input("Fraction of Second (ms, 0–1000)", 0.0, 1000.0, 500.0, step=1.0)
    with cc:
        st.markdown("**📊 Rolling Stats (5 frames)**")
        iat_rmean    = st.number_input("IAT Rolling Mean (s)",   0.0, 5.0, 0.047, step=0.001, format="%.3f")
        iat_rstd     = st.number_input("IAT Rolling Std",        0.0, 1.0, 0.001, step=0.0001, format="%.4f")
        pmu_pdc_roll = st.number_input("PMU–PDC Rolling Mean",   0.0, 3600.0, 0.9, step=0.1, format="%.3f")

    if st.button("🚀 Run Detection", type="primary", width="stretch"):
        x_live = np.array([[freq_val, frac_val, iat_val, pmu_pdc_val,
                            abs(freq_val - 60.0), iat_rmean, iat_rstd, pmu_pdc_roll]])
        res = {}
        for name in ALL_MODELS:
            proba = models[name].predict_proba(x_live)[0]
            idx = int(proba.argmax())
            res[name] = dict(label=le.classes_[idx], conf=float(proba[idx]), idx=idx, proba=proba)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.live_result = dict(x=x_live, res=res, ts=ts,
                                            inputs=dict(freq=freq_val, iat=iat_val, drift=pmu_pdc_val))
        ens = res['Ensemble (Voting)']
        if ens['label'] != "Normal" and ens['conf'] >= conf_threshold:
            sev = ATTACK_SEVERITY[ens['label']][1].upper()
            st.session_state.alert_log.append({
                'Timestamp': ts, 'Attack Type': ens['label'], 'Severity': sev,
                'Confidence (%)': round(ens['conf']*100, 1),
                'RF Vote': res['Random Forest']['label'], 'XGB Vote': res['XGBoost']['label'],
                'LGBM Vote': res['LightGBM']['label'],
                'Freq (Hz)': freq_val, 'IAT (s)': iat_val, 'PMU-PDC Drift': pmu_pdc_val})
            st.session_state.live_result['logged'] = True
            if email_enabled and sender_email and sender_password and recipient_email:
                ok, msg = send_email_alert(sender_email, sender_password, recipient_email,
                                           ens['label'], ens['conf']*100, ts)
                st.session_state.live_result['email'] = (ok, msg)

    L = st.session_state.live_result
    if L:
        res, x_live = L['res'], L['x']
        st.markdown("---")
        st.markdown("### 🧠 Individual Model Votes")
        vcols = st.columns(3)
        for i, name in enumerate(BASE_MODELS):
            sev = ATTACK_SEVERITY[res[name]['label']][1]
            icon = "🔴" if sev == "critical" else ("🟡" if sev == "warning" else "🟢")
            with vcols[i]:
                st.markdown(f"**{name}**")
                st.markdown(f"{icon} **{res[name]['label']}**")
                st.metric("Confidence", f"{res[name]['conf']*100:.1f}%")

        ens = res['Ensemble (Voting)']
        lbl_txt, sev, col = ATTACK_SEVERITY[ens['label']]
        box = {"critical": "alert-critical", "warning": "alert-warning", "normal": "alert-normal"}[sev]
        st.markdown("---")
        st.markdown("### 🏆 Ensemble Final Decision")
        st.markdown(
            f'<div class="{box}"><h3 style="margin:0 0 6px 0">{lbl_txt}</h3>'
            f'<p style="margin:0;font-size:14px">Confidence: <strong>{ens["conf"]*100:.1f}%</strong>'
            f' &nbsp;|&nbsp; Time: <strong>{L["ts"]}</strong></p>'
            f'<p style="margin:6px 0 0 0;font-size:13px;opacity:.75">{ATTACK_DESCRIPTIONS[ens["label"]]}</p></div>',
            unsafe_allow_html=True)
        if L.get('logged'):
            st.warning(f"📋 Alert logged! Total: **{len(st.session_state.alert_log)}**")
        elif ens['label'] != "Normal":
            st.info(f"Confidence {ens['conf']*100:.1f}% is below the threshold "
                    f"({conf_threshold*100:.0f}%). Not logged.")
        if 'email' in L:
            (st.success if L['email'][0] else st.error)(f"📧 {L['email'][1]}")

        fig = go.Figure(go.Bar(x=classes, y=ens['proba'],
                               text=[f"{p*100:.1f}%" for p in ens['proba']], textposition='outside',
                               marker_color=[col if c == ens['label'] else '#cccccc' for c in classes]))
        fig.update_layout(title="Ensemble — Class Probability", yaxis_range=[0, 1.15], height=300)
        st.plotly_chart(fig, width="stretch")

        st.markdown("---")
        st.markdown("### 🔬 SHAP — Why This Prediction?")
        shap_name = st.selectbox("SHAP for model:", BASE_MODELS, key='shap_live')
        idx = res[shap_name]['idx']
        sv = shap_for_class(shap_explainers[shap_name], x_live, idx)[0]
        shap_df = pd.DataFrame({'Feature': FEATURES, 'SHAP Value': sv, 'Input Value': x_live[0]})
        shap_df = shap_df.sort_values('SHAP Value', key=abs, ascending=False).head(10)
        fig = go.Figure(go.Bar(
            x=shap_df['SHAP Value'], y=shap_df['Feature'], orientation='h',
            marker_color=['#ff4b4b' if v > 0 else '#636EFA' for v in shap_df['SHAP Value']],
            text=[f"{v:.4f}" for v in shap_df['SHAP Value']], textposition='outside'))
        fig.update_layout(title=f"Top features for '{le.classes_[idx]}' ({shap_name})",
                          xaxis_title="SHAP value (red = pushes toward this class, blue = pushes away)",
                          height=380, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(shap_df.round(5), width="stretch", hide_index=True)

        st.dataframe(pd.DataFrame([{'Model': m, 'Detected': v['label'],
                                    'Confidence (%)': round(v['conf']*100, 1)} for m, v in res.items()]),
                     width="stretch", hide_index=True)

# ─────────────────────────────────────────────────────
# TAB 4 — BATCH DETECTION
# ─────────────────────────────────────────────────────
with tab4:
    st.subheader("📁 Batch Detection — Upload & Detect All Rows")
    st.caption("Upload any PMU CSV in the same format as the training files.")
    batch_file = st.file_uploader("Upload PMU CSV", type='csv', key='batch_upload')
    batch_model = st.selectbox("Model:", ALL_MODELS, key='batch_model')

    if batch_file and st.button("🚀 Run Batch Detection", type="primary"):
        raw = pd.read_csv(io.BytesIO(batch_file.getvalue()), low_memory=False)
        miss = [c for c in REQUIRED_RAW_COLUMNS if c not in raw.columns]
        if miss:
            st.error(f"Missing required column(s): {', '.join(miss)}")
        else:
            with st.spinner(f"Running {batch_model} on {len(raw):,} rows…"):
                Xb = preprocess_pmu(raw)[FEATURES].values
                pb = models[batch_model].predict_proba(Xb)
                bi = pb.argmax(axis=1)
            out = raw.copy()
            out['Predicted_Attack'] = le.classes_[bi]
            out['Confidence (%)'] = (pb[np.arange(len(bi)), bi] * 100).round(2)
            out['Severity'] = out['Predicted_Attack'].map(lambda x: ATTACK_SEVERITY[x][1].upper())
            st.session_state.batch_result = dict(out=out, X=Xb, model=batch_model)

    B = st.session_state.batch_result
    if B:
        out = B['out']
        m1, m2, m3, m4 = st.columns(4)
        total = len(out)
        attacks = int((out['Predicted_Attack'] != 'Normal').sum())
        m1.metric("Total Records", f"{total:,}")
        m2.metric("Attacks Detected", f"{attacks:,}", f"{attacks/total*100:.1f}%")
        m3.metric("Critical Alerts", f"{int((out['Severity'] == 'CRITICAL').sum()):,}")
        m4.metric("Avg Confidence", f"{out['Confidence (%)'].mean():.1f}%")

        dist = out['Predicted_Attack'].value_counts().reset_index()
        dist.columns = ['Attack Type', 'Count']
        fig = px.bar(dist, x='Attack Type', y='Count', color='Attack Type', text_auto=True,
                     title=f"Detected Attack Distribution ({B['model']})", color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, width="stretch")

        fig = px.histogram(out, x='Confidence (%)', color='Predicted_Attack', nbins=40,
                           barmode='overlay', opacity=0.7, title='Confidence Distribution',
                           color_discrete_sequence=PALETTE)
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Results preview (first 100 rows)**")
        st.dataframe(out[['Predicted_Attack', 'Confidence (%)', 'Severity']].join(
            out.drop(columns=['Predicted_Attack', 'Confidence (%)', 'Severity']).iloc[:, :5]).head(100),
            width="stretch", hide_index=True)
        st.download_button("⬇️ Download Full Batch Results (CSV)", data=out.to_csv(index=False),
                           file_name=f"batch_results_{datetime.now():%Y%m%d_%H%M%S}.csv",
                           mime="text/csv", width="stretch")

        st.markdown("---")
        st.subheader("🔬 SHAP — Global Feature Importance (batch sample)")
        sname = st.selectbox("SHAP model:", BASE_MODELS, key='shap_batch')
        Xs = B['X'][:min(300, len(B['X']))]
        with st.spinner(f"Computing SHAP on {len(Xs)} rows…"):
            sv = shap_explainers[sname].shap_values(Xs)
        if isinstance(sv, list):
            mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        else:
            sv = np.asarray(sv)
            mean_abs = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
        g = pd.DataFrame({'Feature': FEATURES, 'Mean |SHAP|': mean_abs}).sort_values('Mean |SHAP|')
        fig = px.bar(g, x='Mean |SHAP|', y='Feature', orientation='h', color='Mean |SHAP|',
                     color_continuous_scale='Reds', title=f'{sname} — Global SHAP Importance')
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")

# ─────────────────────────────────────────────────────
# TAB 5 — REAL-TIME SIMULATION
# FIX: predictions for all rows are computed in ONE batch call first (fast),
# then replayed one by one. Per-row predict_proba made 20 rows/s impossible.
# ─────────────────────────────────────────────────────
with tab5:
    st.subheader("📺 Real-Time Attack Simulation")
    st.caption("Replays test-set rows one by one with live attack probabilities.")
    s1, s2 = st.columns([2, 1])
    with s1:
        sim_speed = st.slider("Speed (rows/second)", 1, 20, 10)
        sim_rows  = st.slider("Rows to simulate", 50, 500, 200, step=50)
        sim_model = st.selectbox("Detection model:", list(models), key='sim_m')
        sim_start = st.radio("Start from", ["Random position in test set", "Beginning of test set"],
                             horizontal=True)
    with s2:
        st.markdown("<br>", unsafe_allow_html=True)
        start_btn = st.button("▶️ Start Simulation", type="primary", width="stretch")

    chart_ph, status_ph, alert_ph = st.empty(), st.empty(), st.empty()

    if start_btn:
        # FIX: the test set starts with a long run of Normal rows; start in a random place
        # so the demo actually shows attacks.
        start = 0 if sim_start.startswith("Beginning") else int(
            np.random.default_rng().integers(0, max(1, len(X_test) - sim_rows)))
        sl = slice(start, start + sim_rows)
        P = models[sim_model].predict_proba(X_test[sl])
        idxs = P.argmax(axis=1)
        actual = le.classes_[y_test[sl]]
        pred_lbl = le.classes_[idxs]
        hist = pd.DataFrame(P, columns=classes)
        hist['Row'] = np.arange(1, len(P) + 1)
        step = max(1, sim_speed // 5)           # redraw chart less often at high speed
        for i in range(len(P)):
            if i % step == 0 or i == len(P) - 1:
                fig = go.Figure()
                for ci, cls in enumerate(classes):
                    fig.add_trace(go.Scatter(x=hist['Row'][:i+1], y=hist[cls][:i+1], mode='lines', name=cls,
                                             line=dict(color=PALETTE[ci % len(PALETTE)], width=1.5)))
                fig.update_layout(title=f"Live Attack Probability — {sim_model}",
                                  xaxis_title="PMU frame", yaxis_title="Probability",
                                  yaxis_range=[0, 1.05], height=350,
                                  legend=dict(orientation='h', yanchor='bottom', y=1.02))
                chart_ph.plotly_chart(fig, width="stretch", key=f"sim_{i}")
            ok = "✅" if pred_lbl[i] == actual[i] else "❌"
            status_ph.markdown(f"**Frame {i+1}/{len(P)}** | Predicted: `{pred_lbl[i]}` "
                               f"({P[i, idxs[i]]*100:.1f}%) | Actual: `{actual[i]}` {ok}")
            if pred_lbl[i] != "Normal":
                cls_ = "alert-critical" if ATTACK_SEVERITY[pred_lbl[i]][1] == "critical" else "alert-warning"
                alert_ph.markdown(f'<div class="{cls_}" style="padding:8px 14px">⚠️ '
                                  f'<strong>{pred_lbl[i]}</strong> detected at frame {i+1}</div>',
                                  unsafe_allow_html=True)
            else:
                alert_ph.empty()
            time.sleep(1.0 / sim_speed)
        st.session_state.sim_result = dict(pred=pred_lbl, actual=actual)

    S = st.session_state.sim_result
    if S:
        acc_sim = (S['pred'] == S['actual']).mean() * 100
        st.success(f"✅ Simulation complete — {len(S['pred'])} frames — Accuracy: **{acc_sim:.2f}%**")
        d = pd.Series(S['pred']).value_counts().reset_index()
        d.columns = ['Attack Type', 'Count']
        fig = px.bar(d, x='Attack Type', y='Count', color='Attack Type', text_auto=True,
                     title='Simulated — Attack Distribution', color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig, width="stretch")

# ─────────────────────────────────────────────────────
# TAB 6 — ALERT LOG
# ─────────────────────────────────────────────────────
with tab6:
    h1, _, h2 = st.columns([4, 1, 1])
    h1.subheader("🚨 Alert Log")
    if h2.button("🗑️ Clear", width="stretch"):
        st.session_state.alert_log = []
        st.rerun()

    if not st.session_state.alert_log:
        st.info("No alerts yet. Run a detection in the Live Detection tab.")
    else:
        log_df = pd.DataFrame(st.session_state.alert_log)
        st.dataframe(log_df, width="stretch", hide_index=True)
        l1, l2 = st.columns(2)
        with l1:
            c = log_df['Attack Type'].value_counts().reset_index()
            c.columns = ['Attack Type', 'Count']
            fig = px.bar(c, x='Attack Type', y='Count', color='Attack Type', text_auto=True,
                         title='Alerts by Attack Type', color_discrete_sequence=PALETTE)
            fig.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig, width="stretch")
        with l2:
            c = log_df['Severity'].value_counts().reset_index()
            c.columns = ['Severity', 'Count']
            fig = px.pie(c, names='Severity', values='Count', title='Severity Split', hole=0.4,
                         color_discrete_sequence=['#ff4b4b', '#ffa500'])
            fig.update_layout(height=280)
            st.plotly_chart(fig, width="stretch")
        agree = ((log_df['RF Vote'] == log_df['Attack Type']) & (log_df['XGB Vote'] == log_df['Attack Type'])
                 & (log_df['LGBM Vote'] == log_df['Attack Type'])).mean() * 100
        st.metric("🤝 3-Model Agreement Rate", f"{agree:.1f}%")
        st.download_button("⬇️ Download Alert Log (CSV)", data=log_df.to_csv(index=False),
                           file_name=f"alerts_{datetime.now():%Y%m%d_%H%M%S}.csv",
                           mime="text/csv", width="stretch")

# ─────────────────────────────────────────────────────
# TAB 7 — REPORTS & ROC
# ─────────────────────────────────────────────────────
with tab7:
    st.subheader("📋 Classification Reports")
    for name in models:
        with st.expander(f"📄 {name}", expanded=(name == 'Ensemble (Voting)')):
            rep = classification_report(y_test, preds[name], target_names=classes, output_dict=True)
            st.dataframe(pd.DataFrame(rep).T.round(4), width="stretch")

    st.markdown("---")
    st.subheader("📈 ROC Curves — One-vs-Rest")
    roc_model = st.selectbox("Model for ROC:", list(models), key='roc_m')
    pm = probas[roc_model]
    fig = go.Figure()
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve((y_test == i).astype(int), pm[:, i])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{cls} (AUC={auc(fpr, tpr):.3f})',
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Chance',
                             line=dict(dash='dash', color='gray', width=1)))
    fig.update_layout(title=f'{roc_model} — ROC Curves', xaxis_title='FPR', yaxis_title='TPR', height=460)
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("📐 Model Summary")
    st.dataframe(pd.DataFrame({
        'Model': list(accs), 'Test Accuracy (%)': [f"{v*100:.2f}" for v in accs.values()],
        'Architecture': ['Bagging', 'Gradient Boosting', 'Gradient Boosting (leaf-wise)', 'Soft Voting'],
        'Features': [len(FEATURES)] * 4, 'Classes': [len(classes)] * 4}),
        width="stretch", hide_index=True)
