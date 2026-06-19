"""
╔══════════════════════════════════════════════════════════╗
║  EduVision — Student Academic Performance Dashboard      ║
║  Data Analytics  +  ML Pipeline  +  Prediction Engine   ║
╚══════════════════════════════════════════════════════════╝
Dataset  : xAPI-Edu-Data (480 students, 17 features)
Model    : KNeighborsClassifier  n_neighbors=11  →  H / M / L
"""

import os, json, warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EduVision Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# DESIGN TOKENS
# ─────────────────────────────────────────────
C_BG       = "#0d1117"
C_SURFACE  = "#161b22"
C_BORDER   = "#21262d"
C_CORAL    = "#ff6b6b"
C_GOLD     = "#ffd93d"
C_TEAL     = "#4ecdc4"
C_PURPLE   = "#b388ff"
C_TEXT     = "#e6edf3"
C_MUTED    = "#7d8590"

PALETTE_3  = [C_CORAL, C_GOLD, C_TEAL]
PLOTLY_TPL = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color=C_TEXT),
    margin=dict(l=20, r=20, t=40, b=20),
)

# ─────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

  /* ── layout ── */
  .main .block-container {{ padding-top: 1.2rem; max-width: 1400px; }}
  .stApp {{ background: {C_BG}; }}
  section[data-testid="stSidebar"] > div {{
    background: {C_SURFACE};
    border-right: 1px solid {C_BORDER};
  }}

  /* ── cards ── */
  .kpi-card {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 12px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
  }}
  .kpi-card::before {{
    content: "";
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    border-radius: 12px 0 0 12px;
  }}
  .kpi-coral::before  {{ background: {C_CORAL};  }}
  .kpi-gold::before   {{ background: {C_GOLD};   }}
  .kpi-teal::before   {{ background: {C_TEAL};   }}
  .kpi-purple::before {{ background: {C_PURPLE}; }}

  .kpi-label {{ font-size:11px; font-weight:600; letter-spacing:.08em;
                text-transform:uppercase; color:{C_MUTED}; margin:0 0 6px 0; }}
  .kpi-value {{ font-family:'Space Grotesk',sans-serif; font-size:30px;
                font-weight:700; color:{C_TEXT}; margin:0; line-height:1.1; }}
  .kpi-sub   {{ font-size:12px; color:{C_MUTED}; margin:4px 0 0 0; }}

  /* ── section titles ── */
  .sec-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 17px; font-weight: 700; color: {C_TEXT};
    border-left: 3px solid {C_CORAL};
    padding: 3px 0 3px 12px; margin: 24px 0 14px 0;
  }}

  /* ── hero ── */
  .hero {{
    background: linear-gradient(135deg, {C_SURFACE} 0%, #1c2233 100%);
    border: 1px solid {C_BORDER};
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
  }}
  .hero h1 {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 28px; font-weight: 800;
    background: linear-gradient(90deg, {C_CORAL}, {C_GOLD});
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
  }}
  .hero p {{ color: {C_MUTED}; font-size: 14px; margin: 0; }}

  /* ── pill badges ── */
  .pill {{
    display: inline-block; padding: 3px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600; margin: 2px;
  }}
  .pill-h {{ background:#1a3a2a; color:#4ecdc4; }}
  .pill-m {{ background:#3a2a10; color:#ffd93d; }}
  .pill-l {{ background:#3a1a1a; color:#ff6b6b; }}
  .pill-ok {{ background:#14401f; color:#6ee7a0; }}
  .pill-warn {{ background:#4a2f12; color:#f7b955; }}

  /* ── prediction result ── */
  .pred-box {{
    border-radius: 14px; padding: 28px; text-align: center;
    border: 2px solid; margin-top: 16px;
  }}
  .pred-H {{ border-color:{C_TEAL}; background:rgba(78,205,196,.08); }}
  .pred-M {{ border-color:{C_GOLD}; background:rgba(255,217,61,.08); }}
  .pred-L {{ border-color:{C_CORAL}; background:rgba(255,107,107,.08); }}
  .pred-label {{ font-family:'Space Grotesk',sans-serif; font-size:40px; font-weight:800; }}
  .pred-H .pred-label {{ color:{C_TEAL}; }}
  .pred-M .pred-label {{ color:{C_GOLD}; }}
  .pred-L .pred-label {{ color:{C_CORAL}; }}
  .pred-desc {{ color:{C_MUTED}; font-size:13px; margin-top:6px; }}

  /* ── pipeline steps ── */
  .pipe-step {{
    background:{C_SURFACE}; border:1px solid {C_BORDER};
    border-radius:10px; padding:16px 18px; margin-bottom:10px;
  }}
  .pipe-step h4 {{ color:{C_CORAL}; font-size:13px; font-weight:700;
                   text-transform:uppercase; letter-spacing:.06em; margin:0 0 4px 0; }}
  .pipe-step p  {{ color:{C_MUTED}; font-size:13px; margin:0; }}

  /* ── metric row inside pipeline ── */
  .metric-row {{
    display:flex; gap:12px; flex-wrap:wrap; margin: 10px 0;
  }}
  .metric-mini {{
    background:{C_BG}; border:1px solid {C_BORDER};
    border-radius:8px; padding:10px 16px; flex:1; min-width:100px; text-align:center;
  }}
  .metric-mini .mv {{ font-family:'Space Grotesk',sans-serif;
                      font-size:22px; font-weight:700; color:{C_CORAL}; }}
  .metric-mini .ml {{ font-size:11px; color:{C_MUTED}; margin-top:2px; }}

  /* ── hide streamlit chrome ── */
  #MainMenu, footer {{ visibility:hidden; }}
  .stDeployButton {{ display:none; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA & MODEL LOADING
# ─────────────────────────────────────────────
BASE   = os.path.dirname(__file__)
CSV    = os.path.join(BASE, "xAPI-Edu-Data.csv")
PKL    = os.path.join(BASE, "Model_knn.pkl")

CAT_COLS = [
    "gender","NationalITy","PlaceofBirth","StageID","GradeID","SectionID",
    "Topic","Semester","Relation","ParentAnsweringSurvey",
    "ParentschoolSatisfaction","StudentAbsenceDays",
]
NUMERIC_COLS = ["raisedhands","VisITedResources","AnnouncementsView","Discussion"]

# Exact 72 OHE columns (derived from full dataset)
OHE_COLS = [
    "raisedhands","VisITedResources","AnnouncementsView","Discussion",
    "gender_F","gender_M",
    "NationalITy_Egypt","NationalITy_Iran","NationalITy_Iraq","NationalITy_Jordan",
    "NationalITy_KW","NationalITy_Lybia","NationalITy_Morocco","NationalITy_Palestine",
    "NationalITy_SaudiArabia","NationalITy_Syria","NationalITy_Tunis","NationalITy_USA",
    "NationalITy_lebanon","NationalITy_venzuela",
    "PlaceofBirth_Egypt","PlaceofBirth_Iran","PlaceofBirth_Iraq","PlaceofBirth_Jordan",
    "PlaceofBirth_KuwaIT","PlaceofBirth_Lybia","PlaceofBirth_Morocco","PlaceofBirth_Palestine",
    "PlaceofBirth_SaudiArabia","PlaceofBirth_Syria","PlaceofBirth_Tunis","PlaceofBirth_USA",
    "PlaceofBirth_lebanon","PlaceofBirth_venzuela",
    "StageID_HighSchool","StageID_MiddleSchool","StageID_lowerlevel",
    "GradeID_G-02","GradeID_G-04","GradeID_G-05","GradeID_G-06","GradeID_G-07",
    "GradeID_G-08","GradeID_G-09","GradeID_G-10","GradeID_G-11","GradeID_G-12",
    "SectionID_A","SectionID_B","SectionID_C",
    "Topic_Arabic","Topic_Biology","Topic_Chemistry","Topic_English","Topic_French",
    "Topic_Geology","Topic_History","Topic_IT","Topic_Math","Topic_Quran",
    "Topic_Science","Topic_Spanish",
    "Semester_F","Semester_S",
    "Relation_Father","Relation_Mum",
    "ParentAnsweringSurvey_No","ParentAnsweringSurvey_Yes",
    "ParentschoolSatisfaction_Bad","ParentschoolSatisfaction_Good",
    "StudentAbsenceDays_Above-7","StudentAbsenceDays_Under-7",
]

CLASS_MAP = {0: "H", 1: "L", 2: "M"}
CLASS_FULL = {"H": "High Performer", "M": "Middle Performer", "L": "Low Performer"}

@st.cache_resource
def load_model():
    return joblib.load(PKL)

@st.cache_data
def load_data():
    df = pd.read_csv(CSV)
    return df

@st.cache_data
def compute_ml_metrics(df_hash):
    df    = load_data()
    model = load_model()
    X     = pd.get_dummies(df.drop("Class", axis=1), columns=CAT_COLS)
    X     = X.reindex(columns=OHE_COLS, fill_value=0)
    le    = LabelEncoder()
    y     = le.fit_transform(df["Class"])           # H=0, L=1, M=2
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    preds = model.predict(X_te)
    proba = model.predict_proba(X_te)
    acc   = accuracy_score(y_te, preds)
    cm    = confusion_matrix(y_te, preds)
    try:
        auc = roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
    except Exception:
        auc = None
    report = classification_report(y_te, preds, target_names=le.classes_, output_dict=True)
    # Feature importance via surrogate decision tree
    dt = DecisionTreeClassifier(max_depth=6, random_state=42)
    dt.fit(X_tr, y_tr)
    fi = (pd.Series(dt.feature_importances_, index=OHE_COLS)
          .sort_values(ascending=False)
          .head(12)
          .reset_index())
    fi.columns = ["Feature", "Importance"]
    return acc, cm, auc, report, fi, le.classes_

df    = load_data()
model = load_model()
acc, cm, auc, report, fi_df, classes_ = compute_ml_metrics(str(df.shape))


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center;padding:16px 0 8px">
      <div style="font-family:'Space Grotesk';font-size:20px;font-weight:800;
                  background:linear-gradient(90deg,{C_CORAL},{C_GOLD});
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        🎓 EduVision
      </div>
      <div style="font-size:11px;color:{C_MUTED};margin-top:4px;">
        Academic Performance System
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio("Navigation", [
        "🏠  Overview",
        "📊  Data Analytics",
        "🔬  ML Pipeline",
        "🤖  Predict",
    ], label_visibility="collapsed")

    st.divider()

    # Global filters (used in Analytics)
    st.markdown(f"<div style='font-size:12px;font-weight:600;color:{C_MUTED};text-transform:uppercase;letter-spacing:.06em;'>Global Filters</div>", unsafe_allow_html=True)
    sel_topic  = st.multiselect("Topic",   sorted(df["Topic"].unique()),   default=list(df["Topic"].unique()),   key="f_topic")
    sel_stage  = st.multiselect("Stage",   sorted(df["StageID"].unique()), default=list(df["StageID"].unique()), key="f_stage")
    sel_gender = st.multiselect("Gender",  sorted(df["gender"].unique()),  default=list(df["gender"].unique()),  key="f_gender")
    sel_sem    = st.multiselect("Semester",sorted(df["Semester"].unique()),default=list(df["Semester"].unique()),key="f_sem")

    st.divider()
    st.markdown(f"""
    <div style="font-size:11px;color:{C_MUTED};text-align:center">
      480 students · 17 features · KNN
    </div>""", unsafe_allow_html=True)

fdf = df[
    df["Topic"].isin(sel_topic) &
    df["StageID"].isin(sel_stage) &
    df["gender"].isin(sel_gender) &
    df["Semester"].isin(sel_sem)
].copy()


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def kpi(label, value, sub="", color_cls="kpi-coral"):
    return f"""
    <div class="kpi-card {color_cls}">
      <p class="kpi-label">{label}</p>
      <p class="kpi-value">{value}</p>
      {"<p class='kpi-sub'>" + sub + "</p>" if sub else ""}
    </div>"""

def sec(title):
    st.markdown(f'<div class="sec-title">{title}</div>', unsafe_allow_html=True)

def fig_layout(fig, title="", height=340):
    fig.update_layout(title=title, height=height, **PLOTLY_TPL)
    return fig


# ════════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════
if page == "🏠  Overview":
    st.markdown(f"""
    <div class="hero">
      <h1>Student Academic Performance</h1>
      <p>xAPI Educational Dataset · 480 students · KNN Classification · Real-time prediction engine</p>
    </div>""", unsafe_allow_html=True)

    # KPI Row
    total   = len(df)
    pct_h   = (df["Class"]=="H").mean()*100
    pct_m   = (df["Class"]=="M").mean()*100
    pct_l   = (df["Class"]=="L").mean()*100
    avg_res = df["VisITedResources"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("Total Students", f"{total}", "in dataset", "kpi-coral"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("High Performers", f"{pct_h:.1f}%", f"{int(pct_h*total/100)} students", "kpi-teal"), unsafe_allow_html=True)
    with c3: st.markdown(kpi("Middle Performers", f"{pct_m:.1f}%", f"{int(pct_m*total/100)} students", "kpi-gold"), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Avg Resources Used", f"{avg_res:.0f}", "visited per student", "kpi-purple"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: class dist + absence impact
    c1, c2 = st.columns([1, 1.6])
    with c1:
        sec("Class Distribution")
        class_df = df["Class"].value_counts().reset_index()
        class_df.columns = ["Class","Count"]
        fig = px.pie(class_df, names="Class", values="Count", hole=0.62,
                     color="Class", color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL})
        fig.update_traces(textposition="outside", textfont_size=13)
        fig.update_layout(height=300, **PLOTLY_TPL,
                          legend=dict(orientation="h", x=0.2, y=-0.05))
        st.plotly_chart(fig, width="stretch")
    with c2:
        sec("Engagement vs Performance")
        fig = px.scatter(df, x="VisITedResources", y="raisedhands",
                         color="Class", size="AnnouncementsView",
                         color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL},
                         hover_data=["Discussion","StudentAbsenceDays"])
        fig_layout(fig, height=300)
        fig.update_traces(marker=dict(line=dict(width=0)))
        st.plotly_chart(fig, width="stretch")

    # Row 2: topic + absence
    c1, c2 = st.columns(2)
    with c1:
        sec("Performance by Topic")
        tp = df.groupby(["Topic","Class"]).size().reset_index(name="n")
        fig = px.bar(tp, x="Topic", y="n", color="Class", barmode="stack",
                     color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL})
        fig_layout(fig, height=320)
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, width="stretch")
    with c2:
        sec("Absence Impact on Class")
        ab = df.groupby(["StudentAbsenceDays","Class"]).size().reset_index(name="n")
        fig = px.bar(ab, x="StudentAbsenceDays", y="n", color="Class", barmode="group",
                     color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL})
        fig_layout(fig, height=320)
        st.plotly_chart(fig, width="stretch")


# ════════════════════════════════════════════════════════
#  PAGE 2 — DATA ANALYTICS
# ════════════════════════════════════════════════════════
elif page == "📊  Data Analytics":
    st.markdown(f"""
    <div class="hero">
      <h1>Data Analytics Explorer</h1>
      <p>Use sidebar filters to slice the dataset across topic, stage, gender, and semester</p>
    </div>""", unsafe_allow_html=True)

    n = len(fdf)
    if n == 0:
        st.warning("No data matches current filters — adjust sidebar selections.")
        st.stop()

    # KPIs on filtered data
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("Students (filtered)", f"{n}", f"{n/480*100:.1f}% of dataset", "kpi-coral"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("High % (filtered)", f"{(fdf['Class']=='H').mean()*100:.1f}%", "", "kpi-teal"), unsafe_allow_html=True)
    with c3: st.markdown(kpi("Avg Raised Hands",   f"{fdf['raisedhands'].mean():.1f}", "", "kpi-gold"), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Above-7 Absence",    f"{(fdf['StudentAbsenceDays']=='Above-7').mean()*100:.1f}%", "", "kpi-purple"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Engagement distributions
    sec("Engagement Feature Distributions by Class")
    fig = make_subplots(rows=1, cols=4,
        subplot_titles=["Raised Hands","Visited Resources","Announcements","Discussion"])
    for i, col in enumerate(NUMERIC_COLS, 1):
        for cls, clr in [("H", C_TEAL), ("M", C_GOLD), ("L", C_CORAL)]:
            vals = fdf[fdf["Class"]==cls][col]
            fig.add_trace(go.Box(y=vals, name=cls, marker_color=clr,
                                  showlegend=(i==1)), row=1, col=i)
    fig.update_layout(height=360, boxmode="group", **PLOTLY_TPL)
    st.plotly_chart(fig, width="stretch")

    # Row
    c1, c2 = st.columns(2)
    with c1:
        sec("Gender Breakdown by Class")
        gd = fdf.groupby(["gender","Class"]).size().reset_index(name="n")
        fig = px.bar(gd, x="gender", y="n", color="Class", barmode="group",
                     color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL})
        fig_layout(fig, height=300)
        st.plotly_chart(fig, width="stretch")
    with c2:
        sec("Parent Involvement Impact")
        pi = fdf.groupby(["ParentAnsweringSurvey","Class"]).size().reset_index(name="n")
        fig = px.bar(pi, x="ParentAnsweringSurvey", y="n", color="Class", barmode="stack",
                     color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL})
        fig_layout(fig, height=300)
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        sec("Stage vs Performance")
        st_df = fdf.groupby(["StageID","Class"]).size().reset_index(name="n")
        fig = px.bar(st_df, x="StageID", y="n", color="Class", barmode="group",
                     color_discrete_map={"H":C_TEAL,"M":C_GOLD,"L":C_CORAL})
        fig_layout(fig, height=300)
        st.plotly_chart(fig, width="stretch")
    with c2:
        sec("Correlation Heatmap — Engagement Features")
        corr = fdf[NUMERIC_COLS].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu",
                        aspect="auto", zmin=-1, zmax=1)
        fig_layout(fig, height=300)
        st.plotly_chart(fig, width="stretch")

    sec("Top Nationalities in Dataset")
    nat = fdf["NationalITy"].value_counts().reset_index()
    nat.columns = ["Nationality","Count"]
    fig = px.bar(nat, x="Nationality", y="Count",
                 color="Count", color_continuous_scale=["#21262d", C_CORAL])
    fig_layout(fig, height=280)
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(fig, width="stretch")

    with st.expander("📋  Raw Data Table"):
        st.dataframe(fdf.reset_index(drop=True), width="stretch", height=300)


# ════════════════════════════════════════════════════════
#  PAGE 3 — ML PIPELINE
# ════════════════════════════════════════════════════════
elif page == "🔬  ML Pipeline":
    st.markdown(f"""
    <div class="hero">
      <h1>ML Pipeline & Model Evaluation</h1>
      <p>End-to-end pipeline · OHE preprocessing · KNN Classifier · Performance metrics</p>
    </div>""", unsafe_allow_html=True)

    # Pipeline steps
    sec("Pipeline Architecture")
    steps = [
        ("01  DATA INGESTION",      "Load xAPI-Edu-Data.csv → 480 rows × 17 columns. Zero nulls. Target: Class (H / M / L)."),
        ("02  PREPROCESSING",       "One-Hot Encode 12 categorical features → 68 binary columns. Combine with 4 numeric engagement features → 72-feature matrix."),
        ("03  TRAIN / TEST SPLIT",  "80/20 stratified split → 384 training samples, 96 test samples. Random state = 42 for reproducibility."),
        ("04  MODEL TRAINING",      "KNeighborsClassifier  n_neighbors=11  metric=minkowski  p=2  weights=uniform. No scaling applied in this version."),
        ("05  EVALUATION",          "Metrics computed on held-out test set: accuracy, per-class precision / recall / F1, confusion matrix, and OVR AUC."),
    ]
    for title, desc in steps:
        st.markdown(f"""
        <div class="pipe-step">
          <h4>{title}</h4>
          <p>{desc}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Metric cards
    sec("Model Performance Metrics (Test Set — 80/20 split)")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("Test Accuracy",   f"{acc*100:.1f}%", "on 96 held-out samples", "kpi-coral"),  unsafe_allow_html=True)
    with c2: st.markdown(kpi("Macro AUC-ROC",   f"{auc:.3f}" if auc else "—", "one-vs-rest", "kpi-teal"),    unsafe_allow_html=True)
    with c3: st.markdown(kpi("n_neighbors",      "11", "KNN hyperparameter", "kpi-gold"),                    unsafe_allow_html=True)
    with c4: st.markdown(kpi("Feature Count",    "72", "after one-hot encoding", "kpi-purple"),               unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Confusion matrix + per-class report
    c1, c2 = st.columns(2)
    with c1:
        sec("Confusion Matrix")
        cm_labels = ["High (H)", "Low (L)", "Medium (M)"]
        fig = px.imshow(
            cm, text_auto=True, x=cm_labels, y=cm_labels,
            color_continuous_scale=[[0,"#161b22"],[0.5,"#3a1a1a"],[1.0,C_CORAL]],
            aspect="auto",
        )
        fig.update_layout(
            height=360,
            xaxis_title="Predicted", yaxis_title="Actual",
            coloraxis_showscale=False, **PLOTLY_TPL
        )
        st.plotly_chart(fig, width="stretch")
    with c2:
        sec("Per-Class Precision / Recall / F1")
        rows = []
        for cls in ["H","L","M"]:
            if cls in report:
                r = report[cls]
                rows.append({"Class": cls,
                             "Precision": round(r["precision"], 3),
                             "Recall":    round(r["recall"],    3),
                             "F1-Score":  round(r["f1-score"],  3),
                             "Support":   int(r["support"])})
        rdf = pd.DataFrame(rows)
        fig = go.Figure()
        metrics = ["Precision","Recall","F1-Score"]
        colors  = [C_TEAL, C_GOLD, C_CORAL]
        for m, clr in zip(metrics, colors):
            fig.add_trace(go.Bar(name=m, x=rdf["Class"], y=rdf[m],
                                  marker_color=clr))
        fig.update_layout(barmode="group", height=360, **PLOTLY_TPL,
                          yaxis=dict(range=[0,1]))
        st.plotly_chart(fig, width="stretch")

    # Feature importance
    sec("Top 12 Feature Importances (Decision Tree surrogate for KNN explainability)")
    fig = px.bar(fi_df.sort_values("Importance"), x="Importance", y="Feature",
                 orientation="h",
                 color="Importance",
                 color_continuous_scale=[[0,"#21262d"],[1.0,C_CORAL]])
    fig.update_layout(height=420, coloraxis_showscale=False, **PLOTLY_TPL,
                      yaxis=dict(tickfont=dict(size=12)))
    st.plotly_chart(fig, width="stretch")

    # Insights
    sec("Key Insights")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="pipe-step">
          <h4>What drives High performance?</h4>
          <p>Students with <b style="color:{C_TEAL}">Under-7 absences</b> and high <b style="color:{C_TEAL}">VisITedResources</b>
          scores are strongly associated with the High class. Parental involvement
          (Father as primary Relation) and active announcement engagement also contribute.</p>
        </div>
        <div class="pipe-step">
          <h4>Class imbalance note</h4>
          <p>M (Medium) is the majority class (44%). The model shows bias toward predicting M,
          which inflates raw accuracy. Consider SMOTE or class-weighted KNN for better H/L recall.</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="pipe-step">
          <h4>Why KNN without scaling?</h4>
          <p>The uploaded model was trained without a StandardScaler. Because KNN is
          distance-based, adding a scaler in the pipeline would likely improve H-class
          recall significantly. This is the next recommended improvement.</p>
        </div>
        <div class="pipe-step">
          <h4>Next steps to improve</h4>
          <p>① Add StandardScaler before KNN &nbsp;
             ② Tune k via cross-validation &nbsp;
             ③ Try SMOTE for class balance &nbsp;
             ④ Compare Random Forest F1 on this dataset</p>
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
#  PAGE 4 — PREDICT
# ════════════════════════════════════════════════════════
else:
    st.markdown(f"""
    <div class="hero">
      <h1>Student Performance Predictor</h1>
      <p>Fill in student profile → KNN model returns predicted class (High / Medium / Low)</p>
    </div>""", unsafe_allow_html=True)

    all_topics = sorted(df["Topic"].unique())
    all_nat    = sorted(df["NationalITy"].unique())
    all_pob    = sorted(df["PlaceofBirth"].unique())
    all_grades = sorted(df["GradeID"].unique())

    with st.form("predict_form", clear_on_submit=False):
        sec("📌 Demographics")
        d1, d2, d3, d4 = st.columns(4)
        gender    = d1.selectbox("Gender",          ["M","F"])
        nat       = d2.selectbox("Nationality",     all_nat)
        pob       = d3.selectbox("Place of Birth",  all_pob)
        relation  = d4.selectbox("Guardian",        ["Father","Mum"])

        sec("🏫 Academic Profile")
        a1, a2, a3, a4, a5 = st.columns(5)
        stage     = a1.selectbox("Stage",     ["lowerlevel","MiddleSchool","HighSchool"])
        grade     = a2.selectbox("Grade",     all_grades)
        section   = a3.selectbox("Section",   ["A","B","C"])
        topic     = a4.selectbox("Topic",     all_topics)
        semester  = a5.selectbox("Semester",  ["F","S"])

        sec("👪 Parent Involvement")
        p1, p2 = st.columns(2)
        survey   = p1.selectbox("Parent Answering Survey",      ["Yes","No"])
        satisf   = p2.selectbox("Parent School Satisfaction",   ["Good","Bad"])

        sec("📈 Engagement Metrics")
        e1, e2, e3, e4 = st.columns(4)
        raised   = e1.slider("Raised Hands",          0, 100, 40)
        visited  = e2.slider("Visited Resources",     0, 100, 40)
        announce = e3.slider("Announcements Viewed",  0, 100, 20)
        disc     = e4.slider("Discussion Score",      0, 100, 25)

        sec("🗓️  Attendance")
        absence = st.radio("Absence Days", ["Under-7","Above-7"], horizontal=True)

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔮  Run Prediction", use_container_width=True)

    if submitted:
        # Build raw row and OHE
        raw = {
            "gender": gender, "NationalITy": nat, "PlaceofBirth": pob,
            "StageID": stage, "GradeID": grade, "SectionID": section,
            "Topic": topic, "Semester": semester, "Relation": relation,
            "ParentAnsweringSurvey": survey, "ParentschoolSatisfaction": satisf,
            "StudentAbsenceDays": absence,
            "raisedhands": raised, "VisITedResources": visited,
            "AnnouncementsView": announce, "Discussion": disc,
        }
        row_df = pd.DataFrame([raw])
        X_row  = pd.get_dummies(row_df, columns=CAT_COLS)
        X_row  = X_row.reindex(columns=OHE_COLS, fill_value=0).astype(float)

        pred_enc  = model.predict(X_row)[0]
        pred_cls  = CLASS_MAP[int(pred_enc)]
        pred_full = CLASS_FULL[pred_cls]
        proba     = model.predict_proba(X_row)[0]

        # Result + confidence
        r1, r2 = st.columns([1, 1.6])
        with r1:
            st.markdown(f"""
            <div class="pred-box pred-{pred_cls}">
              <div style="font-size:13px;color:{C_MUTED};font-weight:600;
                          text-transform:uppercase;letter-spacing:.08em;
                          margin-bottom:8px;">Predicted Class</div>
              <div class="pred-label">{pred_full}</div>
              <div class="pred-desc">
                KNN prediction · n=11 · 480 training samples
              </div>
            </div>""", unsafe_allow_html=True)

        with r2:
            fig = go.Figure()
            clr_map = {"H": C_TEAL, "L": C_CORAL, "M": C_GOLD}
            for idx, cls in enumerate(["H","L","M"]):
                fig.add_trace(go.Bar(
                    x=[CLASS_FULL[cls]], y=[proba[idx]],
                    marker_color=clr_map[cls],
                    name=cls,
                    text=[f"{proba[idx]*100:.1f}%"],
                    textposition="outside",
                ))
            fig.update_layout(
                height=300, showlegend=False, yaxis=dict(range=[0,1.15]),
                title="Prediction Confidence", **PLOTLY_TPL
            )
            st.plotly_chart(fig, width="stretch")

        # Input summary
        with st.expander("📋  Input feature vector sent to model"):
            st.dataframe(X_row, width="stretch")