import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from streamlit_option_menu import option_menu

st.set_page_config(page_title="Klasifikasi Cuaca (KDD)", page_icon="🌦️", layout="wide")
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "weather_classification_data.csv"
MODEL_PATH = BASE_DIR / "model_cuaca.joblib"
META_PATH = BASE_DIR / "model_meta.json"

ICONS = {"Sunny": "☀️", "Rainy": "🌧️", "Cloudy": "☁️", "Snowy": "❄️"}


# ======================================================
# Fungsi inti (sama persis dengan yang dipakai di notebook)
# ======================================================
def clean_data(df, rules):
    """Tahap Preprocessing: hapus duplikat, clip persentase, tandai nilai mustahil sebagai NaN."""
    d = df.drop_duplicates().copy()
    for col, (lo, hi) in rules["clip"].items():
        d[col] = d[col].clip(lo, hi)
    for col, (lo, hi) in rules["invalid_to_nan"].items():
        d.loc[(d[col] < lo) | (d[col] > hi), col] = np.nan
    return d


def build_pipeline(meta):
    """Tahap Transformation + Data Mining: preprocessor + model terbaik dengan hyperparameter terbaik."""
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", RobustScaler())]), meta["num_features"]),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         meta["cat_features"]),
    ])
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM (RBF)": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }
    pipe = Pipeline([("prep", prep), ("clf", classifiers[meta["best_model"]])])
    pipe.set_params(**meta["best_params"])
    return pipe


# ======================================================
# Loader (di-cache)
# ======================================================
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_model():
    """Return (model, retrained). Jika file .joblib tidak cocok dengan versi scikit-learn lokal,
    model dilatih ulang dari CSV dengan konfigurasi yang sama lalu disimpan ulang."""
    try:
        return joblib.load(MODEL_PATH), False
    except Exception:
        meta_ = load_meta()
        with st.spinner("Model tidak cocok dengan versi scikit-learn Anda, melatih ulang (sekali saja)..."):
            data = clean_data(pd.read_csv(DATA_PATH), meta_["cleaning_rules"])
            model_ = build_pipeline(meta_)
            model_.fit(data[meta_["num_features"] + meta_["cat_features"]], data[meta_["target"]])
        try:
            joblib.dump(model_, MODEL_PATH)
        except Exception:
            pass
        return model_, True


df_raw = load_data()
meta = load_meta()
model, retrained = load_model()
df_clean = clean_data(df_raw, meta["cleaning_rules"])
TARGET = meta["target"]
NUM = meta["num_features"]
CAT = meta["cat_features"]

# ======================================================
# Menu Sidebar
# ======================================================
with st.sidebar:
    selected = option_menu(
        menu_title="Menu",
        options=["Beranda", "Data Understanding", "Preprocessing", "Modeling & Evaluasi",
                 "Prediksi", "Tentang"],
        icons=["house", "search", "tools", "trophy", "cloud-sun", "info-circle"],
        menu_icon="cast",
        default_index=0,
    )
    if retrained:
        st.info(f"Model dilatih ulang otomatis dengan scikit-learn {sklearn.__version__}.")

comparison = pd.DataFrame(meta["comparison"])
best_row = comparison[comparison["Model"] == meta["best_model"]].iloc[0]

# ======================================================
# BERANDA
# ======================================================
if selected == "Beranda":
    st.title("🌦️ Klasifikasi Tipe Cuaca")
    st.write("Aplikasi ini menampilkan seluruh tahapan **KDD (Knowledge Discovery in Databases)** untuk "
             "mengklasifikasikan tipe cuaca (**Sunny, Rainy, Cloudy, Snowy**) dari kondisi atmosfer.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", f"{len(df_raw):,}")
    c2.metric("Jumlah Fitur", len(NUM) + len(CAT))
    c3.metric("Model Terbaik", meta["best_model"])
    c4.metric("F1-macro (Uji)", f"{best_row['F1']:.2%}")

    st.subheader("Alur KDD")
    st.markdown("""
1. **Data Selection** – memilih data & atribut, audit kualitas data
2. **Preprocessing** – pembersihan nilai tidak valid, duplikat, missing value, analisis outlier
3. **Transformation** – imputasi, scaling, encoding, pembagian data latih/uji
4. **Data Mining** – membandingkan 6 algoritma klasifikasi + *hyperparameter tuning*
5. **Evaluation / Interpretation** – metrik lengkap, confusion matrix, pemilihan model terbaik
6. **Deployment** – model terbaik dipakai pada menu **Prediksi**
""")
    st.subheader("Cuplikan Data")
    st.dataframe(df_raw.head(10), width="stretch")

# ======================================================
# DATA UNDERSTANDING (KDD 1: Data Selection)
# ======================================================
elif selected == "Data Understanding":
    st.title("🔍 Data Understanding (Data Selection)")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Data", "Kualitas Data", "Distribusi", "Hubungan dengan Target", "Korelasi"])

    with tab1:
        f1, f2 = st.columns(2)
        types = f1.multiselect("Weather Type", sorted(df_raw[TARGET].unique()),
                               default=sorted(df_raw[TARGET].unique()))
        seasons = f2.multiselect("Season", sorted(df_raw["Season"].unique()),
                                 default=sorted(df_raw["Season"].unique()))
        view = df_raw[df_raw[TARGET].isin(types) & df_raw["Season"].isin(seasons)]
        st.caption(f"Menampilkan {len(view):,} dari {len(df_raw):,} baris")
        st.dataframe(view, width="stretch")
        st.write("**Statistik deskriptif**")
        st.dataframe(view.describe().T, width="stretch")

    with tab2:
        st.write("**Distribusi kelas target**")
        st.bar_chart(pd.Series(meta["class_distribution"]))
        st.write("**Audit nilai tidak valid (berdasarkan aturan domain)**")
        st.dataframe(pd.DataFrame(meta["quality_audit"]), width="stretch")
        st.write("**Missing value (data asli)**")
        st.dataframe(pd.Series(meta["missing_before"], name="Jumlah missing").to_frame(), width="content")
        st.caption(f"Baris duplikat pada data asli: {meta['duplicates_before']}")

    with tab3:
        col = st.selectbox("Fitur numerik", NUM)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.histplot(df_raw[col], kde=True, ax=ax)
        ax.set_title(f"Distribusi {col} (data asli)")
        st.pyplot(fig)

        cat = st.selectbox("Fitur kategorik", CAT)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.countplot(data=df_raw, x=cat, ax=ax)
        st.pyplot(fig)

    with tab4:
        col = st.selectbox("Fitur numerik vs Weather Type", NUM, key="box")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.boxplot(data=df_clean, x=TARGET, y=col, ax=ax)
        st.pyplot(fig)

        cat = st.selectbox("Fitur kategorik vs Weather Type", CAT, key="cnt")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.countplot(data=df_clean, x=cat, hue=TARGET, ax=ax)
        st.pyplot(fig)

    with tab5:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df_clean[NUM].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig)

# ======================================================
# PREPROCESSING (KDD 2 & 3)
# ======================================================
elif selected == "Preprocessing":
    st.title("🧹 Preprocessing & Transformation")

    st.subheader("1. Aturan pembersihan data")
    st.markdown("""
| Atribut | Masalah | Tindakan |
|---|---|---|
| Humidity, Precipitation (%) | Ada nilai > 100% (mustahil untuk persentase) | *Clip* ke 0–100 |
| Temperature | Ada nilai hingga 109 °C (di atas rekor suhu bumi ±57 °C) | Nilai di luar −60…60 °C → `NaN`, lalu diimputasi median |
| Seluruh data | Duplikat | Dihapus (jika ada) |
| Wind Speed, Visibility, Pressure | Outlier statistik (IQR) tetapi masih masuk akal | **Dipertahankan**, ditangani dengan `RobustScaler` |
""")
    st.dataframe(pd.DataFrame(meta["quality_audit"]), width="stretch")

    st.subheader("2. Analisis outlier (metode IQR)")
    st.dataframe(pd.DataFrame(meta["outlier_table"]), width="stretch")

    st.subheader("3. Sebelum vs sesudah pembersihan")
    col = st.selectbox("Pilih fitur", NUM)
    a, b = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.histplot(df_raw[col], kde=True, ax=ax, color="tomato")
    ax.set_title("Sebelum")
    a.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.histplot(df_clean[col].dropna(), kde=True, ax=ax, color="seagreen")
    ax.set_title("Sesudah")
    b.pyplot(fig)

    st.subheader("4. Transformation (di dalam Pipeline)")
    st.markdown("""
- **Fitur numerik:** `SimpleImputer(median)` → `RobustScaler` (tahan terhadap outlier)
- **Fitur kategorik:** `SimpleImputer(most_frequent)` → `OneHotEncoder`
- **Split data:** 80% latih / 20% uji, *stratified* (distribusi kelas dijaga)
- **Class imbalance:** tidak ada (4 kelas seimbang), sehingga tidak perlu resampling
- Semua transformasi dipelajari **hanya dari data latih** untuk mencegah *data leakage*
""")

    st.subheader("5. Seleksi fitur: Mutual Information")
    mi = pd.DataFrame(meta["mutual_info"]).sort_values("MI", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(mi["Fitur"], mi["MI"], color="steelblue")
    ax.set_xlabel("Mutual Information terhadap Weather Type")
    st.pyplot(fig)
    st.caption("Semua fitur memiliki informasi terhadap target sehingga seluruhnya dipertahankan.")

# ======================================================
# MODELING & EVALUASI (KDD 4 & 5)
# ======================================================
elif selected == "Modeling & Evaluasi":
    st.title("🏆 Modeling & Evaluasi")
    st.success(f"Model terbaik: **{meta['best_model']}** "
               f"(CV F1-macro {best_row['CV F1']:.2%} · F1-macro uji {best_row['F1']:.2%})")

    tab1, tab2, tab3 = st.tabs(["Perbandingan Model", "Confusion Matrix", "Model Terbaik"])

    with tab1:
        show = comparison.copy()
        st.dataframe(
            show.style.format({c: "{:.4f}" for c in show.columns if c not in ["Model", "Waktu Latih (s)"]}
                              | {"Waktu Latih (s)": "{:.1f}"})
                 .highlight_max(subset=["CV F1", "Test Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                color="#c6efce"),
            width="stretch")
        metric = st.selectbox("Metrik untuk grafik",
                              ["F1", "Test Accuracy", "Precision", "Recall", "ROC-AUC", "CV F1"])
        fig, ax = plt.subplots(figsize=(8, 3.8))
        order = comparison.sort_values(metric, ascending=False)
        sns.barplot(data=order, x=metric, y="Model", ax=ax, color="steelblue")
        lo = max(0, order[metric].min() - 0.05)
        ax.set_xlim(lo, 1.0)
        for i, v in enumerate(order[metric]):
            ax.text(v + 0.002, i, f"{v:.3f}", va="center")
        st.pyplot(fig)

        st.write("**Hyperparameter terbaik tiap model (GridSearchCV, 5-fold)**")
        st.dataframe(pd.DataFrame(meta["best_params_all"]), width="stretch")

    with tab2:
        name = st.selectbox("Pilih model", comparison["Model"].tolist(),
                            index=comparison["Model"].tolist().index(meta["best_model"]))
        cm = np.array(meta["confusion_matrices"][name])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=meta["classes"], yticklabels=meta["classes"], ax=ax)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        st.pyplot(fig)

    with tab3:
        st.write(f"**{meta['best_model']}** — parameter terbaik:")
        st.json(meta["best_params"])
        st.write("**Classification report (data uji)**")
        rep = pd.DataFrame(meta["classification_report"]).T
        st.dataframe(rep.style.format("{:.3f}"), width="stretch")
        st.write("**Permutation importance**")
        imp = pd.DataFrame(meta["feature_importance"]).sort_values("Importance")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(imp["Fitur"], imp["Importance"], color="steelblue")
        st.pyplot(fig)
        st.write("**Interpretasi**")
        for line in meta["interpretation"]:
            st.markdown(f"- {line}")

# ======================================================
# PREDIKSI (KDD 6: Deployment)
# ======================================================
elif selected == "Prediksi":
    st.title("🔮 Prediksi Tipe Cuaca")
    st.write(f"Model yang dipakai: **{meta['best_model']}**. Isi kondisi cuaca lalu klik **Prediksi**.")

    rng = meta["num_ranges"]
    opt = meta["cat_options"]

    def slider(label, col, step=1.0):
        lo, hi, med = rng[col]["min"], rng[col]["max"], rng[col]["median"]
        return st.slider(label, float(lo), float(hi), float(med), step=step)

    c1, c2, c3 = st.columns(3)
    with c1:
        temperature = slider("Temperature (°C)", "Temperature")
        humidity = slider("Humidity (%)", "Humidity")
        wind = slider("Wind Speed (km/h)", "Wind Speed", 0.5)
    with c2:
        precip = slider("Precipitation (%)", "Precipitation (%)")
        pressure = slider("Atmospheric Pressure (hPa)", "Atmospheric Pressure", 0.5)
        uv = slider("UV Index", "UV Index")
    with c3:
        visibility = slider("Visibility (km)", "Visibility (km)", 0.5)
        cloud = st.selectbox("Cloud Cover", opt["Cloud Cover"])
        season = st.selectbox("Season", opt["Season"])
        location = st.selectbox("Location", opt["Location"])

    if st.button("Prediksi", type="primary"):
        row = pd.DataFrame([{
            "Temperature": temperature, "Humidity": humidity, "Wind Speed": wind,
            "Precipitation (%)": precip, "Cloud Cover": cloud, "Atmospheric Pressure": pressure,
            "UV Index": int(uv), "Season": season, "Visibility (km)": visibility, "Location": location,
        }])
        pred = model.predict(row)[0]
        st.success(f"Hasil prediksi: {ICONS.get(pred, '')} **{pred}**")

        if hasattr(model, "predict_proba"):
            proba = pd.Series(model.predict_proba(row)[0], index=model.classes_, name="Probabilitas")
            st.write("**Probabilitas tiap kelas**")
            st.bar_chart(proba)
            st.dataframe(proba.map("{:.2%}".format).to_frame(), width="content")

# ======================================================
# TENTANG
# ======================================================
elif selected == "Tentang":
    st.title("ℹ️ Tentang Aplikasi")
    st.markdown(f"""
**Dataset:** Weather Type Classification — {len(df_raw):,} baris, {df_raw.shape[1]} kolom
**Target:** `{TARGET}` — {", ".join(meta["classes"])}
**Model terbaik:** {meta["best_model"]} (dipilih berdasarkan CV F1-macro pada data latih)
**Versi scikit-learn saat training:** {meta.get("sklearn_version", "-")} · **versi saat ini:** {sklearn.__version__}

**Metodologi:** KDD — Data Selection → Preprocessing → Transformation → Data Mining → Evaluation → Deployment

**Cara menjalankan:**
```bash
pip install -r requirements.txt
streamlit run app.py
```
""")
