"""
WINE QUALITY ML — END-TO-END STREAMLIT APPLICATION
Kelompok 1

Run:
    streamlit run master.py

Dataset bawaan (opsional jika menggunakan upload CSV):
    winequality-red.csv
    winequality-white.csv

Install:
    pip install -U streamlit pandas numpy plotly scikit-learn

Tema warna dan font diatur di .streamlit/config.toml.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
    mean_absolute_error, r2_score
)
from sklearn.model_selection import (
    train_test_split, RandomizedSearchCV, StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent

MEMBERS = [
    ("Faliza Khairunnisa", "241011400413"),
    ("Muhammad Reza Alfian", "241011401720"),
    ("Rizki Novendra", "241011402562"),
]

KELAS = "05TPLP010"  # ganti dengan kelas kalian

# Palet warna grafik
WINE = "#8E2C48"
GOLD = "#D4A94E"
PALETTE = [WINE, GOLD, "#4F6D7A", "#B5546A", "#7A8450"]
TYPE_COLORS = {"Red": WINE, "White": GOLD, "Red Wine": WINE, "White Wine": GOLD}
px.defaults.color_discrete_sequence = PALETTE

# =========================================================
# PAGE CONFIGURATION & CUSTOM STYLE
# =========================================================
st.set_page_config(
    page_title="Wine Quality ML | Kelompok 1",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container { max-width:1280px; padding-top:3.5rem; padding-bottom:1.5rem; }
h1, h2, h3 { letter-spacing:-.02em; }
h3 { font-size:1.12rem !important; }

.eyebrow { color:#8E2C48; font-size:.7rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
.page-head { border-bottom:1px solid #E5E5EA; padding-bottom:18px; margin-bottom:10px; }
.page-title { font-size:1.85rem; font-weight:700; letter-spacing:-.025em; line-height:1.25; margin:4px 0; }
.page-desc { color:#667085; font-size:.95rem; }

.hero { background:linear-gradient(120deg,#3B0F1F 0%,#6E1F38 60%,#8E2C48 100%); border-radius:18px; padding:36px 40px; margin-bottom:8px; }
.hero .eyebrow { color:#E9C97F; }
.hero-title { color:#FFF; font-size:clamp(2rem,3.6vw,2.7rem); font-weight:700; letter-spacing:-.03em; line-height:1.15; margin:10px 0 12px; }
.hero-copy { color:rgba(255,255,255,.82); max-width:720px; line-height:1.65; }

[data-testid="stMetric"] { background:#FFF; box-shadow:0 1px 3px rgba(16,24,40,.06); }
[data-testid="stMetricValue"] { font-size:1.65rem; font-weight:700; }
[class*="st-key-card"], [data-testid="stForm"] { background:#FFF; box-shadow:0 1px 3px rgba(16,24,40,.06); }

.flow { display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; }
.flow div { display:flex; align-items:center; gap:8px; background:#FFF; border:1px solid #E5E5EA; border-radius:999px; padding:7px 15px 7px 8px; font-size:.84rem; font-weight:500; }
.flow b { display:inline-flex; align-items:center; justify-content:center; width:22px; height:22px; border-radius:50%; background:#F6E9ED; color:#8E2C48; font-size:.72rem; }

/* Sidebar */
.brand { font-size:1.15rem; font-weight:700; letter-spacing:-.02em; }
.brand-sub { font-size:.78rem; color:#667085; }
.nav-group { font-size:.67rem; font-weight:700; letter-spacing:.11em; color:#98A2B3; padding:10px 0 2px; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { margin-bottom:0; }
.st-key-nav { gap:2px; }
.st-key-nav button { justify-content:flex-start; min-height:34px; padding:4px 10px; border:0; }
.st-key-nav button > div, .st-key-nav button span { justify-content:flex-start; }
.st-key-nav button p { font-size:.87rem; }
.st-key-nav button[kind="primary"] { background:#F6E9ED; color:#8E2C48; }
.st-key-nav button[kind="primary"] p { font-weight:600; }
.st-key-nav button[kind="tertiary"]:hover { background:#F5F0F2; color:#8E2C48; }
.members { background:#F7F7F9; border:1px solid #E5E5EA; border-radius:12px; padding:6px 12px; }
.member { display:flex; align-items:center; gap:10px; padding:7px 0; }
.avatar { flex:none; width:32px; height:32px; border-radius:50%; background:#8E2C48; color:#FFF; display:flex; align-items:center; justify-content:center; font-size:.7rem; font-weight:700; }
.member strong { display:block; font-size:.8rem; line-height:1.3; }
.member small { color:#667085; font-size:.72rem; }

.result { background:linear-gradient(120deg,#3B0F1F,#8E2C48); border-radius:16px; padding:24px; text-align:center; color:#FFF; }
.result span { display:block; color:#E9C97F; font-size:.7rem; font-weight:700; letter-spacing:.14em; }
.result strong { font-size:3.4rem; line-height:1.2; }
.footer { text-align:center; color:#98A2B3; font-size:.72rem; border-top:1px solid #E5E5EA; padding-top:18px; margin-top:28px; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA HELPERS
# =========================================================
@st.cache_data
def load_default_data():
    red_path = BASE_DIR / "winequality-red.csv"
    white_path = BASE_DIR / "winequality-white.csv"
    missing = [p.name for p in (red_path, white_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Dataset bawaan belum lengkap: " + ", ".join(missing)
            + ". Letakkan kedua CSV di folder yang sama dengan master.py "
            "atau unggah dataset melalui sidebar."
        )

    red = pd.read_csv(red_path, sep=None, engine="python")
    white = pd.read_csv(white_path, sep=None, engine="python")
    red["wine_type"] = "Red"
    white["wine_type"] = "White"
    return pd.concat([red, white], ignore_index=True)


def read_uploaded_csv(upload):
    frame = pd.read_csv(upload, sep=None, engine="python")
    if "wine_type" not in frame.columns:
        if "jenis" in frame.columns:
            frame["wine_type"] = frame["jenis"].astype(str)
        elif "type" in frame.columns:
            frame["wine_type"] = frame["type"].astype(str)
        else:
            frame["wine_type"] = "Custom"
    return frame


def numeric_features(frame):
    excluded = {"quality", "wine_type", "jenis", "jenis_wine", "type"}
    return [
        col for col in frame.select_dtypes(include=np.number).columns
        if col not in excluded
    ]


def prepare_xy(frame):
    if "quality" not in frame.columns:
        raise ValueError("Kolom target 'quality' tidak ditemukan.")
    features = numeric_features(frame)
    if not features:
        raise ValueError("Tidak ditemukan fitur numerik untuk pemodelan.")

    clean = frame.dropna(subset=["quality"]).copy()
    X = clean[features].apply(pd.to_numeric, errors="coerce")
    y_numeric = pd.to_numeric(clean["quality"], errors="coerce")
    valid = y_numeric.notna()
    X = X.loc[valid]
    y = y_numeric.loc[valid].astype(int)

    if y.nunique() < 2:
        raise ValueError("Target quality harus memiliki minimal dua kelas.")
    return X, y, features


def make_pipeline(model_name, feature_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, list(feature_columns))
    ])

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced"
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250, random_state=42, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "Support Vector Machine": SVC(
            class_weight="balanced", probability=True, random_state=42
        ),
    }
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", models[model_name]),
    ])


def train_model(frame, model_name, test_size, random_state):
    X, y, features = prepare_xy(frame)
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError(
            "Setiap kelas quality harus memiliki minimal dua sampel "
            "agar pembagian data stratified dapat dilakukan."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    pipeline = make_pipeline(model_name, features)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1": f1_score(y_test, predictions, average="weighted", zero_division=0),
    }
    return {
        "pipeline": pipeline,
        "features": features,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "metrics": metrics,
        "model_name": model_name,
    }


def style_chart(fig, height=None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#344054"),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    fig.update_xaxes(gridcolor="#EAECF0", zeroline=False)
    fig.update_yaxes(gridcolor="#EAECF0", zeroline=False)
    if height:
        fig.update_layout(height=height)
    return fig


def show_chart(fig, height=None):
    st.plotly_chart(style_chart(fig, height), width="stretch", theme=None)


def card(key):
    """Kotak putih berbingkai untuk mengelompokkan konten."""
    return st.container(border=True, key=f"card_{key}")


def page_header(section, title, description):
    st.markdown(
        f'<div class="page-head"><div class="eyebrow">{section}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-desc">{description}</div></div>',
        unsafe_allow_html=True,
    )


def show_model_scores(metrics):
    columns = st.columns(4)
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    keys = ["accuracy", "precision", "recall", "f1"]
    for column, label, key in zip(columns, labels, keys):
        column.metric(label, f"{metrics[key]:.3f}", border=True)


def show_metrics(frame):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sampel", f"{len(frame):,}", border=True)
    c2.metric("Fitur Numerik", len(numeric_features(frame)), border=True)
    if "quality" in frame.columns:
        quality = pd.to_numeric(frame["quality"], errors="coerce")
        c3.metric("Rata-rata Quality", f"{quality.mean():.2f}", border=True)
        c4.metric("Jumlah Kelas", int(quality.nunique()), border=True)
    else:
        c3.metric("Target", "Tidak tersedia", border=True)
        c4.metric("Status", "Eksplorasi", border=True)


# =========================================================
# HELPERS PREDIKSI UNIVERSAL
# =========================================================
def read_any_csv(upload):
    upload.seek(0)
    header = upload.readline().decode("utf-8-sig", errors="ignore")
    upload.seek(0)
    # CSV satu kolom tidak punya pemisah untuk dideteksi otomatis
    sep = None if any(mark in header for mark in ",;\t|") else ","
    return pd.read_csv(upload, sep=sep, engine="python", encoding="utf-8-sig")


def clean_features(frame, num_cols, cat_cols):
    X = frame[num_cols + cat_cols].copy()
    for col in num_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in cat_cols:
        X[col] = X[col].astype(str).astype(object).where(X[col].notna(), np.nan)
    return X


def train_universal(frame, target, features, task):
    data = frame.dropna(subset=[target])
    if len(data) < 10:
        raise ValueError("Minimal 10 baris dengan target terisi.")
    features = [c for c in features if data[c].notna().any()]
    if not features:
        raise ValueError("Semua kolom fitur kosong.")
    num_cols = [
        c for c in features
        if pd.api.types.is_numeric_dtype(data[c])
        and not pd.api.types.is_bool_dtype(data[c])
    ]
    cat_cols = [c for c in features if c not in num_cols]
    X = clean_features(data, num_cols, cat_cols)

    y = data[target]
    stratify = None
    if task == "Regresi":
        y = pd.to_numeric(y, errors="coerce")
        if y.isna().any():
            raise ValueError("Regresi memerlukan target berupa angka.")
        model = RandomForestRegressor(n_estimators=150, random_state=42)
    else:
        if not pd.api.types.is_numeric_dtype(y):
            y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Target harus memiliki minimal dua kelas.")
        if y.value_counts().min() >= 2 and int(len(y) * 0.2) >= y.nunique():
            stratify = y
        model = RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced"
        )

    pipeline = Pipeline([
        ("preprocessing", ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ])),
        ("model", model),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    if task == "Regresi":
        scores = {"MAE": mean_absolute_error(y_test, pred), "R²": r2_score(y_test, pred)}
    else:
        scores = {
            "Accuracy": accuracy_score(y_test, pred),
            "F1-score": f1_score(y_test, pred, average="weighted", zero_division=0),
        }
    pipeline.fit(X, y)  # model akhir memakai seluruh data
    return {
        "pipeline": pipeline, "scores": scores, "target": target,
        "num": num_cols, "cat": cat_cols,
    }


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
PAGES = {
    "PENGANTAR": [
        "Beranda",
        "Dashboard Analisis",
        "Tentang Dataset",
        "Eksplorasi Data (EDA)",
    ],
    "PERSIAPAN DATA": [
        "Persiapan Data",
        "Reduksi Dimensi (PCA)",
    ],
    "PEMODELAN": [
        "Modelling & Evaluasi",
        "Optimasi Model",
    ],
    "PENERAPAN": [
        "Prediksi Satu Sampel",
        "Prediksi Massal (CSV)",
        "Kesimpulan & Saran",
        "Profil Kelompok",
    ],
}

PAGE_ICONS = {
    "Beranda": "home",
    "Dashboard Analisis": "dashboard",
    "Tentang Dataset": "database",
    "Eksplorasi Data (EDA)": "query_stats",
    "Persiapan Data": "cleaning_services",
    "Reduksi Dimensi (PCA)": "scatter_plot",
    "Modelling & Evaluasi": "model_training",
    "Optimasi Model": "tune",
    "Prediksi Satu Sampel": "science",
    "Prediksi Massal (CSV)": "upload_file",
    "Kesimpulan & Saran": "fact_check",
    "Profil Kelompok": "groups",
}

if "active_page" not in st.session_state:
    st.session_state.active_page = "Beranda"


def go_to(page):
    st.session_state.active_page = page


active_page = st.session_state.active_page

with st.sidebar:
    st.markdown(
        '<div class="brand">🍷 Wine Quality ML</div>'
        '<div class="brand-sub">End-to-End Machine Learning · Kelompok 1</div>',
        unsafe_allow_html=True,
    )

    with st.container(key="nav"):
        for section, items in PAGES.items():
            st.markdown(f'<div class="nav-group">{section}</div>', unsafe_allow_html=True)
            for item in items:
                st.button(
                    item,
                    key=f"nav_{item}",
                    icon=f":material/{PAGE_ICONS[item]}:",
                    type="primary" if item == active_page else "tertiary",
                    width="stretch",
                    on_click=go_to,
                    args=(item,),
                )

    st.divider()
    st.markdown('<div class="nav-group">ANGGOTA KELOMPOK 1</div>', unsafe_allow_html=True)
    member_rows = "".join(
        '<div class="member">'
        f'<div class="avatar">{"".join(word[0] for word in name.split()[:2])}</div>'
        f'<div><strong>{name}</strong><small>NIM {nim}</small></div></div>'
        for name, nim in MEMBERS
    )
    st.markdown(f'<div class="members">{member_rows}</div>', unsafe_allow_html=True)

    st.markdown('<div class="nav-group">SUMBER DATASET</div>', unsafe_allow_html=True)
    uploaded_data = st.file_uploader(
        "Upload dataset CSV",
        type=["csv"],
        key="global_dataset_upload",
        help="CSV harus memiliki kolom quality untuk proses pemodelan.",
    )
    st.caption("Jika tidak mengunggah file, aplikasi akan membaca dataset bawaan.")


# =========================================================
# LOAD DATASET
# =========================================================
try:
    if uploaded_data is not None:
        uploaded_data.seek(0)
        df = read_uploaded_csv(uploaded_data)
        source_label = "Dataset unggahan"
    else:
        df = load_default_data()
        source_label = "Dataset bawaan Wine Quality"
    data_error = None
except Exception as exc:
    df = pd.DataFrame()
    source_label = "Belum tersedia"
    data_error = str(exc)

if "model_result" not in st.session_state:
    st.session_state.model_result = None
if "optimized_result" not in st.session_state:
    st.session_state.optimized_result = None

# Clear a model trained on a previous uploaded dataset when the source changes.
current_signature = (
    source_label,
    len(df),
    tuple(df.columns),
    str(df["quality"].sum()) if "quality" in df.columns else "no-quality",
)
if st.session_state.get("data_signature") != current_signature:
    st.session_state.model_result = None
    st.session_state.optimized_result = None
    st.session_state.data_signature = current_signature


# =========================================================
# 1. BERANDA
# =========================================================
if active_page == "Beranda":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">KELOMPOK 1 · MACHINE LEARNING PROJECT</div>
      <div class="hero-title">Wine Quality<br>Prediction</div>
      <div class="hero-copy">
        Aplikasi Machine Learning end-to-end untuk mengeksplorasi karakteristik wine,
        menyiapkan data, membangun model klasifikasi kualitas, mengevaluasi performa,
        dan menghasilkan prediksi berdasarkan parameter fisikokimia.
      </div>
    </div>
    """, unsafe_allow_html=True)

    if data_error:
        st.error(data_error)
        st.info("Unggah dataset CSV melalui sidebar untuk mulai menggunakan aplikasi.")
    else:
        show_metrics(df)
        left, right = st.columns([1.35, 1])
        with left:
            with card("preview"):
                st.subheader("Pratinjau Dataset")
                st.dataframe(df.head(8), width="stretch", height=320, hide_index=True)
        with right:
            with card("composition"):
                st.subheader("Komposisi Jenis Wine")
                if "wine_type" in df.columns:
                    composition = (
                        df["wine_type"].value_counts()
                        .rename_axis("Jenis").reset_index(name="Jumlah")
                    )
                    fig = px.pie(
                        composition, names="Jenis", values="Jumlah", hole=.65,
                        color="Jenis", color_discrete_map=TYPE_COLORS,
                    )
                    show_chart(fig, 320)
                else:
                    st.info("Kolom jenis wine tidak tersedia.")
        st.subheader("Alur Aplikasi")
        steps = [
            "Dataset", "EDA", "Persiapan Data", "PCA",
            "Modelling", "Evaluasi", "Optimasi", "Prediksi",
        ]
        chips = "".join(
            f"<div><b>{number}</b>{step}</div>" for number, step in enumerate(steps, 1)
        )
        st.markdown(f'<div class="flow">{chips}</div>', unsafe_allow_html=True)
    st.info("Pilih tahapan melalui navigasi di sebelah kiri.")


# =========================================================
# 2. DASHBOARD ANALISIS
# =========================================================
elif active_page == "Dashboard Analisis":
    page_header("PENGANTAR", "Dashboard Analisis",
                "Ringkasan kondisi dataset dan indikator utama kualitas wine.")
    if data_error:
        st.error(data_error)
    else:
        show_metrics(df)
        if "quality" not in df.columns:
            st.warning("Kolom quality tidak tersedia pada dataset.")
        else:
            left, right = st.columns(2)
            with left, card("distribution"):
                st.subheader("Distribusi Quality")
                quality_counts = (
                    df["quality"].value_counts().sort_index()
                    .rename_axis("Quality").reset_index(name="Jumlah")
                )
                fig = px.bar(quality_counts, x="Quality", y="Jumlah", text="Jumlah")
                show_chart(fig, 360)
            with right, card("average"):
                st.subheader("Rata-rata Quality per Jenis")
                if "wine_type" in df.columns:
                    averages = df.groupby("wine_type", as_index=False)["quality"].mean()
                    fig = px.bar(
                        averages, x="wine_type", y="quality", color="wine_type",
                        color_discrete_map=TYPE_COLORS, text_auto=".2f",
                    )
                    fig.update_layout(showlegend=False)
                    show_chart(fig, 360)
                else:
                    st.info("Kolom wine_type tidak tersedia.")
            with card("describe"):
                st.subheader("Statistik Deskriptif")
                st.dataframe(df.describe(include="all").T, width="stretch")


# =========================================================
# 3. TENTANG DATASET
# =========================================================
elif active_page == "Tentang Dataset":
    page_header("PENGANTAR", "Tentang Dataset",
                "Informasi sumber data, atribut, tipe data, dan statistik deskriptif.")
    if data_error:
        st.error(data_error)
    else:
        st.info(f"Sumber aktif: **{source_label}**")
        show_metrics(df)
        tab_structure, tab_stats = st.tabs(["Struktur Dataset", "Statistik Deskriptif"])
        with tab_structure:
            info = pd.DataFrame({
                "Kolom": df.columns,
                "Tipe Data": [str(dtype) for dtype in df.dtypes],
                "Missing Value": [int(value) for value in df.isna().sum()],
                "Jumlah Nilai Unik": [int(df[col].nunique()) for col in df.columns],
            })
            st.dataframe(info, width="stretch", height="content", hide_index=True)
        with tab_stats:
            st.dataframe(df.describe(include="all").T, width="stretch", height="content")


# =========================================================
# 4. EXPLORATORY DATA ANALYSIS
# =========================================================
elif active_page == "Eksplorasi Data (EDA)":
    page_header("PENGANTAR", "Exploratory Data Analysis",
                "Analisis distribusi, korelasi, outlier, dan hubungan antarfitur.")
    if data_error:
        st.error(data_error)
    else:
        features = numeric_features(df)
        if not features:
            st.warning("Tidak ada fitur numerik pada dataset.")
        else:
            show_metrics(df)
            tab_dist, tab_corr, tab_outlier = st.tabs(
                ["Distribusi", "Korelasi", "Outlier"]
            )
            with tab_dist:
                selected_feature = st.selectbox("Pilih fitur", features)
                fig = px.histogram(
                    df, x=selected_feature, marginal="box", nbins=35,
                    color="wine_type" if "wine_type" in df.columns else None,
                    color_discrete_map=TYPE_COLORS,
                )
                show_chart(fig, 480)
            with tab_corr:
                corr_features = features + (["quality"] if "quality" in df.columns else [])
                corr = df[corr_features].corr(numeric_only=True)
                fig = px.imshow(
                    corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto",
                )
                show_chart(fig, 600)
            with tab_outlier:
                selected_feature = st.selectbox(
                    "Fitur untuk pemeriksaan outlier", features, key="outlier_feature"
                )
                fig = px.box(
                    df, y=selected_feature,
                    color="wine_type" if "wine_type" in df.columns else None,
                    color_discrete_map=TYPE_COLORS,
                    points="outliers",
                )
                show_chart(fig, 480)
                st.caption("Boxplot membantu mengamati nilai yang berada di luar rentang umum.")


# =========================================================
# 5. DATA PREPARATION
# =========================================================
elif active_page == "Persiapan Data":
    page_header("PERSIAPAN DATA", "Data Preparation",
                "Periksa missing value dan duplikasi, lalu siapkan data untuk proses pemodelan.")
    if data_error:
        st.error(data_error)
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Missing Values", int(df.isna().sum().sum()), border=True)
        c2.metric("Baris Duplikat", int(df.duplicated().sum()), border=True)
        c3.metric("Fitur Numerik", len(numeric_features(df)), border=True)

        st.subheader("Pemeriksaan Kualitas Data")
        quality_table = pd.DataFrame({
            "Missing Value": df.isna().sum(),
            "Persentase Missing (%)": (df.isna().mean() * 100).round(2),
            "Tipe Data": df.dtypes.astype(str),
        })
        st.dataframe(quality_table, width="stretch")

        with card("options"):
            st.subheader("Opsi Persiapan")
            remove_duplicates = st.checkbox(
                "Abaikan baris duplikat pada hasil persiapan", value=False
            )
            fill_missing = st.checkbox(
                "Isi missing value fitur numerik menggunakan median", value=True
            )
        prepared = df.drop_duplicates().copy() if remove_duplicates else df.copy()
        features = numeric_features(prepared)
        if fill_missing:
            for col in features:
                prepared[col] = prepared[col].fillna(prepared[col].median())

        st.subheader("Pratinjau Data Setelah Persiapan")
        st.dataframe(prepared.head(10), width="stretch")
        st.download_button(
            "Download Data Hasil Persiapan",
            prepared.to_csv(index=False).encode("utf-8"),
            "wine_prepared.csv",
            "text/csv",
            type="primary",
            icon=":material/download:",
        )
        st.caption(
            "Saat training, imputasi dan scaling juga dilakukan di dalam Pipeline. "
            "Dengan demikian, parameter preprocessing dipelajari dari data training."
        )


# =========================================================
# 6. PCA
# =========================================================
elif active_page == "Reduksi Dimensi (PCA)":
    page_header("PERSIAPAN DATA", "Principal Component Analysis",
                "Reduksi dimensi untuk melihat representasi fitur dalam komponen utama.")
    if data_error:
        st.error(data_error)
    else:
        features = numeric_features(df)
        if len(features) < 2:
            st.warning("PCA memerlukan minimal dua fitur numerik.")
        else:
            variance_threshold = st.slider(
                "Varians kumulatif yang ingin dipertahankan",
                0.70, 0.99, 0.95, 0.01,
            )
            X_pca = df[features].apply(pd.to_numeric, errors="coerce")
            X_pca = X_pca.fillna(X_pca.median()).fillna(0)
            scaled = StandardScaler().fit_transform(X_pca)
            pca = PCA(n_components=variance_threshold, random_state=42)
            transformed = pca.fit_transform(scaled)

            c1, c2 = st.columns(2)
            c1.metric("Jumlah Komponen", int(pca.n_components_), border=True)
            c2.metric(
                "Total Varians Dijelaskan",
                f"{pca.explained_variance_ratio_.sum() * 100:.2f}%",
                border=True,
            )
            left, right = st.columns(2)
            with left, card("variance"):
                st.subheader("Explained Variance")
                variance_df = pd.DataFrame({
                    "Komponen": [
                        f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))
                    ],
                    "Varians": pca.explained_variance_ratio_,
                })
                fig = px.bar(variance_df, x="Komponen", y="Varians")
                show_chart(fig, 400)
            with right, card("projection"):
                st.subheader("PCA Projection")
                if transformed.shape[1] >= 2:
                    projection = pd.DataFrame(
                        transformed[:, :2], columns=["PC1", "PC2"]
                    )
                    if "quality" in df.columns:
                        projection["quality"] = df["quality"].astype(str).values
                    fig = px.scatter(
                        projection, x="PC1", y="PC2",
                        color="quality" if "quality" in projection.columns else None,
                        opacity=.65,
                        category_orders={
                            "quality": [str(v) for v in sorted(df["quality"].dropna().unique())]
                        } if "quality" in projection.columns else None,
                        color_discrete_sequence=[
                            "#E9C97F", "#D4A94E", "#D18A5C", "#B5546A",
                            "#8E2C48", "#5C1830", "#2E0A16",
                        ],
                    )
                    show_chart(fig, 400)
                else:
                    st.info(
                        "Hanya satu komponen yang memenuhi ambang varians. "
                        "Turunkan ambang untuk mencoba menampilkan dua komponen."
                    )
            st.caption(
                "PCA digunakan untuk eksplorasi dan visualisasi. Model klasifikasi "
                "utama tetap dilatih menggunakan fitur asli."
            )


# =========================================================
# 7. MODELLING & EVALUATION
# =========================================================
elif active_page == "Modelling & Evaluasi":
    page_header("PEMODELAN", "Modelling & Evaluation",
                "Latih model multiclass classification untuk memprediksi skor quality asli.")
    if data_error:
        st.error(data_error)
    else:
        with card("settings"):
            st.subheader("Konfigurasi Model")
            c1, c2, c3 = st.columns(3)
            with c1:
                model_name = st.selectbox(
                    "Algoritma",
                    [
                        "Random Forest", "Extra Trees", "Gradient Boosting",
                        "Logistic Regression", "Support Vector Machine",
                    ],
                )
            with c2:
                test_size = st.slider("Proporsi data testing", 0.1, 0.4, 0.2, 0.05)
            with c3:
                random_state = st.number_input("Random state", 0, 9999, 42)

        st.info(
            "Target klasifikasi adalah kolom quality dengan kelas sesuai skor asli "
            "pada dataset (misalnya 3–9). Fitur prediktor menggunakan kolom numerik "
            "selain quality."
        )

        if st.button(
            "Train Model", type="primary", icon=":material/play_arrow:", width="stretch"
        ):
            try:
                with st.spinner("Melatih model..."):
                    st.session_state.model_result = train_model(
                        df, model_name, test_size, int(random_state)
                    )
                    st.session_state.optimized_result = None
            except Exception as exc:
                st.error(f"Training gagal: {exc}")

        result = st.session_state.model_result
        if result is not None:
            st.subheader(f"Hasil Evaluasi — {result['model_name']}")
            show_model_scores(result["metrics"])

            left, right = st.columns(2)
            with left, card("matrix"):
                st.subheader("Confusion Matrix")
                labels = sorted(pd.unique(result["y_test"]).tolist())
                cm = confusion_matrix(
                    result["y_test"], result["predictions"], labels=labels
                )
                fig = px.imshow(
                    cm,
                    x=[str(value) for value in labels],
                    y=[str(value) for value in labels],
                    text_auto=True,
                    color_continuous_scale=["#FBF5F7", "#C77A8D", "#5C1830"],
                    labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                )
                show_chart(fig, 430)
            with right, card("report"):
                st.subheader("Classification Report")
                report = classification_report(
                    result["y_test"], result["predictions"],
                    output_dict=True, zero_division=0,
                )
                report_df = pd.DataFrame(report).T.round(3)
                st.dataframe(report_df, width="stretch")
                st.download_button(
                    "Download Classification Report",
                    report_df.to_csv().encode("utf-8"),
                    "classification_report.csv",
                    "text/csv",
                    icon=":material/download:",
                )
        else:
            st.warning("Belum ada model. Atur parameter lalu tekan Train Model.")


# =========================================================
# 8. MODEL OPTIMIZATION
# =========================================================
elif active_page == "Optimasi Model":
    page_header("PEMODELAN", "Model Optimization",
                "Cari kombinasi hyperparameter terbaik menggunakan RandomizedSearchCV.")
    base = st.session_state.model_result
    if base is None:
        st.warning("Latih model terlebih dahulu pada halaman Modelling & Evaluasi.")
    elif base["model_name"] not in ["Random Forest", "Extra Trees"]:
        st.info("Demo optimasi saat ini disediakan untuk Random Forest dan Extra Trees.")
    else:
        with card("search"):
            st.subheader("Pengaturan Pencarian")
            c1, c2 = st.columns(2)
            n_iter = c1.slider("Jumlah kombinasi yang diuji", 4, 24, 8, 2)
            cv_folds = c2.slider("Jumlah fold cross-validation", 2, 5, 3)
        if st.button(
            "Jalankan Optimasi", type="primary", icon=":material/bolt:", width="stretch"
        ):
            params = {
                "model__n_estimators": [150, 250, 350, 500],
                "model__max_depth": [None, 8, 12, 18, 24],
                "model__min_samples_split": [2, 4, 6, 10],
                "model__min_samples_leaf": [1, 2, 3, 4],
                "model__max_features": ["sqrt", "log2", None],
            }
            try:
                with st.spinner("Mencari kombinasi hyperparameter terbaik..."):
                    cv = StratifiedKFold(
                        n_splits=cv_folds, shuffle=True, random_state=42
                    )
                    search = RandomizedSearchCV(
                        base["pipeline"],
                        param_distributions=params,
                        n_iter=n_iter,
                        scoring="f1_weighted",
                        cv=cv,
                        random_state=42,
                        n_jobs=-1,
                    )
                    search.fit(base["X_train"], base["y_train"])
                    predictions = search.best_estimator_.predict(base["X_test"])
                    metrics = {
                        "accuracy": accuracy_score(base["y_test"], predictions),
                        "precision": precision_score(
                            base["y_test"], predictions,
                            average="weighted", zero_division=0,
                        ),
                        "recall": recall_score(
                            base["y_test"], predictions,
                            average="weighted", zero_division=0,
                        ),
                        "f1": f1_score(
                            base["y_test"], predictions,
                            average="weighted", zero_division=0,
                        ),
                    }
                    st.session_state.optimized_result = {
                        "pipeline": search.best_estimator_,
                        "predictions": predictions,
                        "metrics": metrics,
                        "params": search.best_params_,
                        "cv_score": search.best_score_,
                    }
            except Exception as exc:
                st.error(f"Optimasi gagal: {exc}")

        optimized = st.session_state.optimized_result
        if optimized is not None:
            st.subheader("Hasil Optimasi")
            show_model_scores(optimized["metrics"])
            st.write(f"**Best CV F1-score:** {optimized['cv_score']:.3f}")
            with card("params"):
                st.subheader("Best Hyperparameters")
                st.json(optimized["params"])

            comparison = pd.DataFrame([
                {"Model": "Sebelum Optimasi", **base["metrics"]},
                {"Model": "Setelah Optimasi", **optimized["metrics"]},
            ])
            st.dataframe(comparison, width="stretch", hide_index=True)
            st.caption(
                "Kedua hasil memakai test set yang sama. Optimasi tidak selalu "
                "meningkatkan seluruh metrik."
            )


# =========================================================
# 9. SINGLE SAMPLE PREDICTION
# =========================================================
elif active_page == "Prediksi Satu Sampel":
    page_header("PENERAPAN", "Prediksi Satu Sampel",
                "Masukkan parameter kimia wine untuk memperoleh estimasi skor quality.")
    result = st.session_state.optimized_result or st.session_state.model_result
    if result is None:
        st.warning("Latih model terlebih dahulu pada halaman Modelling & Evaluasi.")
    else:
        features = st.session_state.model_result["features"]
        defaults = df[features].median(numeric_only=True)
        with st.form("single_prediction_form"):
            st.caption("Nilai awal menggunakan median dataset aktif. Sesuaikan nilainya.")
            columns = st.columns(3)
            values = {}
            for index, feature in enumerate(features):
                with columns[index % 3]:
                    default_value = float(defaults.get(feature, 0.0))
                    values[feature] = st.number_input(
                        feature,
                        value=default_value,
                        format="%.4f",
                        key=f"single_{feature}",
                    )
            submitted = st.form_submit_button(
                "Prediksi Kualitas", type="primary",
                icon=":material/search:", width="stretch",
            )

        if submitted:
            sample = pd.DataFrame([values], columns=features)
            prediction = result["pipeline"].predict(sample)[0]
            st.markdown(
                '<div class="result"><span>ESTIMASI SKOR KUALITAS WINE</span>'
                f"<strong>{prediction}</strong></div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Prediksi merupakan estimasi model berdasarkan pola data training, "
                "bukan pengganti pengujian laboratorium."
            )


# =========================================================
# 10. BATCH PREDICTION
# =========================================================
elif active_page == "Prediksi Massal (CSV)":
    page_header("PENERAPAN", "Batch Prediction",
                "Latih model dari CSV apa pun, lalu prediksi banyak data sekaligus.")

    st.subheader("1. Data latih")
    train_file = st.file_uploader(
        "Upload CSV yang kolom targetnya sudah terisi", type=["csv"], key="uni_train"
    )
    if train_file is not None:
        try:
            train = read_any_csv(train_file)
            target = st.selectbox(
                "Kolom target (yang ingin diprediksi)", list(train.columns),
                index=len(train.columns) - 1,
            )
            options = [c for c in train.columns if c != target]
            # Kolom ID atau teks yang unik di tiap baris tidak dipilih otomatis
            defaults = [
                c for c in options
                if str(c).lower() != "id" and not str(c).startswith("Unnamed")
                and (pd.api.types.is_numeric_dtype(train[c])
                     or train[c].nunique() <= 50)
            ]
            features = st.multiselect(
                "Kolom fitur", options, default=defaults,
                key=f"uni_features_{train_file.file_id}_{target}",
            )
            continuous = (
                pd.api.types.is_numeric_dtype(train[target])
                and train[target].nunique() > 20
            )
            task = st.radio(
                "Jenis prediksi", ["Klasifikasi", "Regresi"],
                index=int(continuous), horizontal=True,
                key=f"uni_task_{train_file.file_id}_{target}",
            )
            signature = (train_file.file_id, target, tuple(features), task)
            saved = st.session_state.get("uni_model")
            if saved and saved["signature"] != signature:
                del st.session_state["uni_model"]
            if st.button("Latih model", type="primary", disabled=not features):
                with st.spinner("Melatih model..."):
                    trained = train_universal(train, target, features, task)
                    trained.update(signature=signature, file=train_file.name)
                    st.session_state.uni_model = trained
        except Exception as exc:
            st.error(f"Gagal melatih model: {exc}")

    model = st.session_state.get("uni_model")
    if model is None:
        st.info("Latih model terlebih dahulu untuk membuka langkah prediksi.")
    else:
        used = model["num"] + model["cat"]
        st.caption(f"Model aktif: {model['file']}, target {model['target']}.")
        for column, (label, value) in zip(st.columns(2), model["scores"].items()):
            column.metric(label, f"{value:.3f}", border=True)

        st.subheader("2. Data yang akan diprediksi")
        st.download_button(
            "Download template CSV",
            pd.DataFrame(columns=used).to_csv(index=False).encode("utf-8"),
            "template_prediksi.csv", "text/csv", icon=":material/download:",
        )
        batch_file = st.file_uploader(
            "Upload CSV untuk prediksi", type=["csv"], key="batch_csv"
        )
        if batch_file is not None:
            try:
                batch = read_any_csv(batch_file)
                missing = [str(c) for c in used if c not in batch.columns]
                if missing:
                    st.error("Kolom fitur belum tersedia: " + ", ".join(missing))
                elif batch.empty:
                    st.warning("CSV belum berisi data.")
                else:
                    output = batch.copy()
                    output[f"predicted_{model['target']}"] = model["pipeline"].predict(
                        clean_features(batch, model["num"], model["cat"])
                    )
                    st.subheader("Hasil Prediksi")
                    st.dataframe(output, width="stretch", hide_index=True)
                    st.metric("Jumlah Data Diprediksi", f"{len(output):,}", border=True)
                    st.download_button(
                        "Download Hasil Prediksi CSV",
                        output.to_csv(index=False).encode("utf-8"),
                        "hasil_prediksi.csv", "text/csv",
                        type="primary", icon=":material/download:",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses CSV: {exc}")


# =========================================================
# 11. CONCLUSION & RECOMMENDATIONS
# =========================================================
elif active_page == "Kesimpulan & Saran":
    page_header("PENERAPAN", "Kesimpulan & Saran",
                "Ringkasan proses analisis dan evaluasi berdasarkan eksperimen model.")
    result = st.session_state.optimized_result or st.session_state.model_result
    if result is None:
        st.warning("Belum ada hasil pemodelan. Jalankan training terlebih dahulu.")
    else:
        metrics = result["metrics"]
        st.subheader("Ringkasan Performa Model")
        show_model_scores(metrics)

        with card("conclusion"):
            st.subheader("Kesimpulan")
            st.write(
                f"Model **{st.session_state.model_result['model_name']}** dilatih untuk "
                "mengklasifikasikan skor quality berdasarkan fitur numerik dataset. "
                "Evaluasi dilakukan menggunakan data testing yang dipisahkan dari data training."
            )
            st.write(
                f"Pada eksperimen yang ditampilkan, model memperoleh accuracy "
                f"**{metrics['accuracy']:.3f}** dan weighted F1-score **{metrics['f1']:.3f}**."
            )

    with card("suggestions"):
        st.subheader("Saran Pengembangan")
        st.markdown("""
    - Membandingkan algoritma dengan skema pembagian data dan metrik yang konsisten.
    - Memeriksa ketidakseimbangan kelas dan mempertimbangkan strategi penanganannya.
    - Menguji generalisasi model pada dataset eksternal.
    - Menambahkan interpretabilitas model, misalnya feature importance atau SHAP.
    - Mendokumentasikan konfigurasi eksperimen agar hasil dapat direproduksi.
    """)


# =========================================================
# 12. PROFIL KELOMPOK
# =========================================================
elif active_page == "Profil Kelompok":
    page_header("PENERAPAN", "Profil Kelompok", "Anggota Kelompok 1.")
    for column, (name, nim) in zip(st.columns(len(MEMBERS)), MEMBERS):
        with column, card(f"profile_{nim}"):
            st.subheader(name)
            st.write(f"NIM: {nim}")
            st.write(f"Kelas: {KELAS}")


st.markdown(
    '<div class="footer">WINE QUALITY ML · KELOMPOK 1 · '
    'END-TO-END MACHINE LEARNING APPLICATION</div>',
    unsafe_allow_html=True,
)
