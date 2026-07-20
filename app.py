# ============================================================
#  STREAMLIT APP – Clustering Cacat Produk Manufaktur
#  Jalankan: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore")

# ── Konfigurasi halaman ──────────────────────────────────────
st.set_page_config(
    page_title="Clustering Cacat Produk",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Palet warna RGB ──────────────────────────────────────────
rng = np.random.default_rng(42)
def rgb_palette(n):
    colors = rng.integers(40, 220, size=(n, 3)) / 255.0
    return [tuple(c) for c in colors]

PALETTE = rgb_palette(12)

# ── CSS kustom ───────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3c72, #2a5298);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
        margin: 5px;
    }
    .metric-value { font-size: 2rem; font-weight: bold; }
    .metric-label { font-size: 0.85rem; opacity: 0.85; }
    .cluster-card {
        border-left: 5px solid;
        padding: 15px;
        border-radius: 8px;
        margin: 8px 0;
        background: #f8f9fa;
    }
    .section-title {
        font-size: 1.4rem;
        font-weight: bold;
        color: #1e3c72;
        border-bottom: 2px solid #2a5298;
        padding-bottom: 6px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/factory.png", width=80)
    st.title("🏭 Clustering Cacat Produk")
    st.markdown("**UAS Project Kecerdasan Buatan**  \nT.A. 2025/2026")
    st.divider()

    uploaded_file = st.file_uploader(
        "📂 Upload Dataset CSV",
        type=["csv"],
        help="Upload file defects_data.csv"
    )

    st.divider()
    st.subheader("⚙️ Parameter Clustering")
    model_choice = st.selectbox(
        "Pilih Algoritma",
        ["K-Means", "Agglomerative", "DBSCAN", "Bandingkan Semua"]
    )
    k_clusters = st.slider("Jumlah Cluster (K-Means / Agg)", 2, 10, 5)
    eps_val    = st.slider("Epsilon (DBSCAN)", 0.1, 5.0, 2.0, 0.1)
    min_samp   = st.slider("Min Samples (DBSCAN)", 2, 20, 5)

    st.divider()
    run_btn = st.button("🚀 Jalankan Clustering", use_container_width=True, type="primary")

# ════════════════════════════════════════════════════════════
#  LOAD & PREPROCESS DATA
# ════════════════════════════════════════════════════════════
@st.cache_data
def load_and_preprocess(file_bytes):
    import io
    df = pd.read_csv(io.BytesIO(file_bytes))
    df_raw = df.copy()

    # ── Missing values
    for col in df.columns:
        n_miss = df[col].isnull().sum()
        if n_miss > 0:
            if df[col].dtype in ["float64", "int64"]:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)

    # ── Duplikasi
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Outlier IQR (winsorizing)
    for col in ["repair_cost"]:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = np.clip(df[col], Q1 - 1.5*IQR, Q3 + 1.5*IQR)

    # ── Feature Engineering
    df["defect_date"] = pd.to_datetime(df["defect_date"], errors="coerce")
    df["defect_month"]     = df["defect_date"].dt.month.fillna(0).astype(int)
    df["defect_dayofweek"] = df["defect_date"].dt.dayofweek.fillna(0).astype(int)
    df["defect_quarter"]   = df["defect_date"].dt.quarter.fillna(0).astype(int)
    severity_risk = {"Minor": 1, "Moderate": 2, "Critical": 3}
    df["severity_score"]   = df["severity"].map(severity_risk)
    df["cost_risk_ratio"]  = df["repair_cost"] / df["severity_score"]

    # ── Encoding
    le = LabelEncoder()
    for col in ["defect_type", "defect_location", "severity", "inspection_method"]:
        df[f"{col}_enc"] = le.fit_transform(df[col])

    # ── Drop leakage columns
    drop_cols = ["defect_id", "product_id", "defect_date",
                 "defect_type", "defect_location", "severity", "inspection_method"]
    df_feat = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # ── Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_feat)

    return df_raw, df_feat, X_scaled

# ════════════════════════════════════════════════════════════
#  HALAMAN UTAMA
# ════════════════════════════════════════════════════════════
st.title("🏭 Analisis Clustering Cacat Produk Industri Manufaktur")
st.markdown("Aplikasi interaktif untuk analisis clustering data cacat produk menggunakan K-Means, Agglomerative, dan DBSCAN.")

if uploaded_file is None:
    st.info("👈 Silakan upload file **defects_data__1_.csv** di sidebar untuk memulai.")
    st.markdown("""
    ### 📌 Panduan Penggunaan
    1. Upload dataset CSV di sidebar kiri
    2. Pilih algoritma clustering
    3. Atur parameter (jumlah cluster, epsilon, dll.)
    4. Klik tombol **Jalankan Clustering**
    5. Lihat hasil dan interpretasi bisnis di tiap tab
    """)
    st.stop()

# Load data
file_bytes = uploaded_file.read()
df_raw, df_feat, X_scaled = load_and_preprocess(file_bytes)

# ── Tab navigasi ─────────────────────────────────────────────
tabs = st.tabs([
    "📊 Data Overview",
    "🧹 Preprocessing",
    "🤖 Clustering",
    "🎨 Visualisasi",
    "📈 Evaluasi",
    "💼 Interpretasi Bisnis"
])

# ════════════════════════════════════════════════════════════
#  TAB 1 – DATA OVERVIEW
# ════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown('<div class="section-title">📊 Ringkasan Dataset</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in zip(
        [c1, c2, c3, c4],
        ["Total Records", "Total Fitur", "Jenis Cacat", "Rata-rata Biaya"],
        [len(df_raw), df_raw.shape[1],
         df_raw["defect_type"].nunique(),
         f"${df_raw['repair_cost'].mean():.0f}"]
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Sample Data (5 Baris Pertama)")
        st.dataframe(df_raw.head(), use_container_width=True)

        st.subheader("🔢 Tipe Data")
        dtype_df = pd.DataFrame({"Tipe": df_raw.dtypes.astype(str)})
        st.dataframe(dtype_df, use_container_width=True)

    with col2:
        st.subheader("📈 Statistik Deskriptif")
        st.dataframe(df_raw.describe(), use_container_width=True)

    st.divider()
    st.subheader("📊 Distribusi Variabel Kategorik")
    cat_cols = ["defect_type", "severity", "defect_location", "inspection_method"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Distribusi Variabel Kategorik", fontsize=14, fontweight="bold")
    for ax, col in zip(axes.flatten(), cat_cols):
        vc = df_raw[col].value_counts()
        colors = PALETTE[:len(vc)]
        bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="white")
        ax.set_title(col.replace("_"," ").title(), fontweight="bold")
        ax.set_ylabel("Frekuensi")
        for bar, v in zip(bars, vc.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
                    str(v), ha="center", va="bottom", fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════
#  TAB 2 – PREPROCESSING
# ════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-title">🧹 Laporan Preprocessing</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔍 Cek Missing Values")
        miss = df_raw.isnull().sum()
        miss_pct = (miss / len(df_raw) * 100).round(2)
        miss_df = pd.DataFrame({"Missing Count": miss, "Missing %": miss_pct})
        st.dataframe(miss_df.style.background_gradient(cmap="Reds", subset=["Missing %"]),
                     use_container_width=True)
        total_miss = miss.sum()
        if total_miss == 0:
            st.success("✅ Tidak ada missing values!")
        else:
            st.warning(f"⚠️ Ditemukan {total_miss} missing values → dilakukan imputasi")

    with col2:
        st.subheader("🔁 Cek Duplikasi")
        n_dup = df_raw.duplicated().sum()
        if n_dup == 0:
            st.success(f"✅ Tidak ada duplikat dari {len(df_raw)} baris data")
        else:
            st.warning(f"⚠️ Ditemukan {n_dup} duplikat → dihapus otomatis")

        st.subheader("📦 Cek Outlier (IQR)")
        Q1  = df_raw["repair_cost"].quantile(0.25)
        Q3  = df_raw["repair_cost"].quantile(0.75)
        IQR = Q3 - Q1
        n_out = ((df_raw["repair_cost"] < Q1-1.5*IQR) |
                 (df_raw["repair_cost"] > Q3+1.5*IQR)).sum()
        st.info(f"**repair_cost** — Q1={Q1:.0f}, Q3={Q3:.0f}, IQR={IQR:.0f}")
        if n_out == 0:
            st.success(f"✅ Tidak ada outlier")
        else:
            st.warning(f"⚠️ {n_out} outlier → di-cap (winsorizing)")

    st.divider()
    st.subheader("🔠 Encoding Mapping")
    enc_data = {
        "defect_type":        {"Cosmetic": 0, "Functional": 1, "Structural": 2},
        "defect_location":    {"Component": 0, "Internal": 1, "Surface": 2},
        "severity":           {"Critical": 0, "Minor": 1, "Moderate": 2},
        "inspection_method":  {"Automated Testing": 0, "Manual Testing": 1, "Visual Inspection": 2},
    }
    for col, mapping in enc_data.items():
        st.markdown(f"**{col}** → `{col}_enc` : {mapping}")

    st.divider()
    st.subheader("⚙️ Fitur Akhir untuk Clustering")
    feat_info = pd.DataFrame({
        "Fitur": df_feat.columns.tolist(),
        "Keterangan": [
            "Biaya perbaikan (numerik asli)",
            "Bulan terjadinya cacat",
            "Hari dalam minggu (0=Senin)",
            "Kuartal terjadinya cacat",
            "Skor risiko severity (Minor=1, Moderate=2, Critical=3)",
            "Rasio biaya terhadap risiko severity",
            "Jenis cacat (encoded)",
            "Lokasi cacat (encoded)",
            "Tingkat keparahan (encoded)",
            "Metode inspeksi (encoded)",
        ]
    })
    st.dataframe(feat_info, use_container_width=True, hide_index=True)

    # Heatmap korelasi
    st.subheader("🌡️ Heatmap Korelasi Fitur")
    fig, ax = plt.subplots(figsize=(10, 7))
    rgb_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "rgb_c", [PALETTE[0], (1,1,1), PALETTE[3]], N=256)
    sns.heatmap(df_feat.corr(), annot=True, fmt=".2f", cmap=rgb_cmap,
                center=0, ax=ax, linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Heatmap Korelasi Antar Fitur", fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════
#  TAB 3 – CLUSTERING
# ════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-title">🤖 Proses Clustering</div>', unsafe_allow_html=True)

    # Elbow + Silhouette
    st.subheader("📐 Penentuan k Optimal (Elbow + Silhouette)")
    with st.spinner("Menghitung elbow & silhouette..."):
        inertias, sil_scores = [], []
        k_range = range(2, 11)
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_scaled)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X_scaled, km.labels_))
        best_k_auto = k_range.start + np.argmax(sil_scores)

    st.info(f"💡 Jumlah cluster optimal otomatis (Silhouette tertinggi): **k = {best_k_auto}**  |  Kamu pilih: **k = {k_clusters}**")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(list(k_range), inertias, "o-", color=PALETTE[1], lw=2, ms=8)
    axes[0].axvline(k_clusters, color="red", ls="--", label=f"k={k_clusters} dipilih")
    axes[0].set_title("Elbow Method"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
    axes[0].legend(); axes[0].spines[["top","right"]].set_visible(False)

    axes[1].plot(list(k_range), sil_scores, "s-", color=PALETTE[4], lw=2, ms=8)
    axes[1].axvline(k_clusters, color="red", ls="--", label=f"k={k_clusters} dipilih")
    axes[1].set_title("Silhouette Score"); axes[1].set_xlabel("k"); axes[1].set_ylabel("Score")
    axes[1].legend(); axes[1].spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    if not run_btn:
        st.warning("👈 Klik tombol **Jalankan Clustering** di sidebar untuk melihat hasil.")
        st.stop()

    # ── Jalankan clustering ──────────────────────────────────
    with st.spinner("Menjalankan clustering..."):
        # K-Means
        kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=20)
        kmeans.fit(X_scaled)
        km_labels = kmeans.labels_

        # Agglomerative
        agg = AgglomerativeClustering(n_clusters=k_clusters, linkage="ward")
        agg_labels = agg.fit_predict(X_scaled)

        # DBSCAN
        dbscan = DBSCAN(eps=eps_val, min_samples=min_samp)
        db_labels = dbscan.fit_predict(X_scaled)
        n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)

        # Metrics
        sil_km  = silhouette_score(X_scaled, km_labels)
        cal_km  = calinski_harabasz_score(X_scaled, km_labels)
        dav_km  = davies_bouldin_score(X_scaled, km_labels)

        sil_agg = silhouette_score(X_scaled, agg_labels)
        cal_agg = calinski_harabasz_score(X_scaled, agg_labels)
        dav_agg = davies_bouldin_score(X_scaled, agg_labels)

        if n_db_clusters > 1:
            mask_db = db_labels != -1
            sil_db  = silhouette_score(X_scaled[mask_db], db_labels[mask_db])
            cal_db  = calinski_harabasz_score(X_scaled[mask_db], db_labels[mask_db])
            dav_db  = davies_bouldin_score(X_scaled[mask_db], db_labels[mask_db])
        else:
            sil_db = cal_db = dav_db = 0.0

        # Simpan ke session state
        st.session_state["km_labels"]  = km_labels
        st.session_state["agg_labels"] = agg_labels
        st.session_state["db_labels"]  = db_labels
        st.session_state["metrics"] = {
            "K-Means":       (sil_km,  cal_km,  dav_km),
            "Agglomerative": (sil_agg, cal_agg, dav_agg),
            "DBSCAN":        (sil_db,  cal_db,  dav_db),
        }
        st.session_state["df_raw"] = df_raw

    st.success("✅ Clustering selesai!")

    # Distribusi cluster
    col1, col2, col3 = st.columns(3)
    for col, name, labels in zip(
        [col1, col2, col3],
        ["K-Means", "Agglomerative", "DBSCAN"],
        [km_labels, agg_labels, db_labels]
    ):
        with col:
            st.subheader(f"📦 {name}")
            dist = pd.Series(labels).value_counts().sort_index()
            dist.index = [f"Cluster {i}" if i != -1 else "Noise" for i in dist.index]
            st.bar_chart(dist)

# ════════════════════════════════════════════════════════════
#  TAB 4 – VISUALISASI
# ════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-title">🎨 Visualisasi Cluster</div>', unsafe_allow_html=True)

    if "km_labels" not in st.session_state:
        st.warning("Jalankan clustering terlebih dahulu di tab 🤖 Clustering.")
        st.stop()

    km_labels  = st.session_state["km_labels"]
    agg_labels = st.session_state["agg_labels"]
    db_labels  = st.session_state["db_labels"]

    pca2 = PCA(n_components=2, random_state=42)
    X_2d = pca2.fit_transform(X_scaled)
    var2 = pca2.explained_variance_ratio_ * 100

    def scatter_cluster(ax, X_2d, labels, title):
        unique = sorted(set(labels))
        for i, lbl in enumerate(unique):
            mask = labels == lbl
            col  = (0.6, 0.6, 0.6) if lbl == -1 else PALETTE[i % len(PALETTE)]
            name = "Noise" if lbl == -1 else f"Cluster {lbl}"
            ax.scatter(X_2d[mask,0], X_2d[mask,1], c=[col],
                       label=name, s=18, alpha=0.75, edgecolors="none")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel(f"PC1 ({var2[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({var2[1]:.1f}%)")
        ax.legend(fontsize=8, markerscale=1.5)
        ax.spines[["top","right"]].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Visualisasi Cluster – PCA 2D ({var2.sum():.1f}% variance)", fontsize=13, fontweight="bold")
    scatter_cluster(axes[0], X_2d, km_labels,  f"K-Means (k={k_clusters})")
    scatter_cluster(axes[1], X_2d, agg_labels, f"Agglomerative (k={k_clusters})")
    scatter_cluster(axes[2], X_2d, db_labels,  f"DBSCAN (eps={eps_val})")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # PCA 3D
    st.subheader("🧊 Visualisasi 3D – K-Means")
    pca3 = PCA(n_components=3, random_state=42)
    X_3d = pca3.fit_transform(X_scaled)
    fig3d = plt.figure(figsize=(10, 7))
    ax3d = fig3d.add_subplot(111, projection="3d")
    for i, lbl in enumerate(sorted(set(km_labels))):
        mask = km_labels == lbl
        ax3d.scatter(X_3d[mask,0], X_3d[mask,1], X_3d[mask,2],
                     c=[PALETTE[i%len(PALETTE)]], label=f"Cluster {lbl}", s=15, alpha=0.65)
    ax3d.set_title(f"K-Means – PCA 3D ({pca3.explained_variance_ratio_.sum()*100:.1f}% variance)")
    ax3d.set_xlabel("PC1"); ax3d.set_ylabel("PC2"); ax3d.set_zlabel("PC3")
    ax3d.legend(fontsize=9)
    st.pyplot(fig3d); plt.close()

    # Radar chart
    st.subheader("📡 Radar Chart – Profil Cluster (K-Means)")
    df_feat_labeled = df_feat.copy()
    df_feat_labeled["Cluster"] = km_labels
    feature_cols = [c for c in df_feat.columns]
    cm = df_feat_labeled.groupby("Cluster")[feature_cols].mean()
    cm_norm = (cm - cm.min()) / (cm.max() - cm.min() + 1e-9)
    N = len(feature_cols)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    fig_r, ax_r = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    for i, row in cm_norm.iterrows():
        vals = row.tolist() + row.tolist()[:1]
        ax_r.plot(angles, vals, "o-", lw=2, label=f"Cluster {i}", color=PALETTE[i%len(PALETTE)])
        ax_r.fill(angles, vals, alpha=0.1, color=PALETTE[i%len(PALETTE)])
    ax_r.set_theta_offset(np.pi/2); ax_r.set_theta_direction(-1)
    ax_r.set_thetagrids(np.degrees(angles[:-1]),
                        [f.replace("_","\n") for f in feature_cols], fontsize=8)
    ax_r.set_title("Profil Fitur per Cluster", fontsize=12, fontweight="bold", pad=25)
    ax_r.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig_r); plt.close()

# ════════════════════════════════════════════════════════════
#  TAB 5 – EVALUASI
# ════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-title">📈 Evaluasi Model</div>', unsafe_allow_html=True)

    if "metrics" not in st.session_state:
        st.warning("Jalankan clustering terlebih dahulu.")
        st.stop()

    metrics = st.session_state["metrics"]
    eval_df = pd.DataFrame({
        "Model":               list(metrics.keys()),
        "Silhouette Score ↑":  [v[0] for v in metrics.values()],
        "Calinski-Harabasz ↑": [v[1] for v in metrics.values()],
        "Davies-Bouldin ↓":    [v[2] for v in metrics.values()],
    })

    best_model = eval_df.loc[eval_df["Silhouette Score ↑"].idxmax(), "Model"]
    st.success(f"🏆 Model terbaik: **{best_model}** (Silhouette Score tertinggi)")

    st.dataframe(
        eval_df.style
        .highlight_max(subset=["Silhouette Score ↑", "Calinski-Harabasz ↑"], color="#d4edda")
        .highlight_min(subset=["Davies-Bouldin ↓"], color="#d4edda")
        .format({"Silhouette Score ↑": "{:.4f}", "Calinski-Harabasz ↑": "{:.2f}", "Davies-Bouldin ↓": "{:.4f}"}),
        use_container_width=True, hide_index=True
    )

    # Bar chart evaluasi
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Perbandingan Evaluasi Model", fontsize=13, fontweight="bold")
    metrics_list = ["Silhouette Score ↑", "Calinski-Harabasz ↑", "Davies-Bouldin ↓"]
    for ax, metric in zip(axes, metrics_list):
        vals = eval_df[metric].values
        bars = ax.bar(eval_df["Model"], vals,
                      color=PALETTE[:3], edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+abs(vals.max()-vals.min())*0.02,
                    f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.set_title(metric, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.divider()
    st.subheader("ℹ️ Penjelasan Metrik Evaluasi Clustering")
    st.markdown("""
    | Metrik | Arti | Nilai Baik |
    |---|---|---|
    | **Silhouette Score** | Seberapa baik data masuk ke clusternya sendiri vs cluster lain | Mendekati **+1** |
    | **Calinski-Harabasz** | Rasio dispersi antar cluster vs dalam cluster | Semakin **tinggi** |
    | **Davies-Bouldin** | Rata-rata kemiripan antar cluster | Semakin **rendah** |

    > ⚠️ Pada clustering, tidak ada "akurasi" seperti klasifikasi. Metrik di atas adalah pengganti akurasi untuk mengukur kualitas cluster.
    """)

    # Feature Importance
    st.subheader("🔑 Feature Importance via PCA Loadings")
    pca_f = PCA(random_state=42)
    pca_f.fit(X_scaled)
    feature_cols = df_feat.columns.tolist()
    loadings = pd.DataFrame(pca_f.components_[:3].T, index=feature_cols, columns=["PC1","PC2","PC3"])
    loadings["Importance"] = loadings.abs().mean(axis=1)
    loadings_sorted = loadings.sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors_imp = [PALETTE[i % len(PALETTE)] for i in range(len(loadings_sorted))]
    bars = ax.barh(loadings_sorted.index, loadings_sorted["Importance"],
                   color=colors_imp, edgecolor="white")
    for bar, v in zip(bars, loadings_sorted["Importance"]):
        ax.text(v+0.001, bar.get_y()+bar.get_height()/2,
                f"{v:.4f}", va="center", fontsize=9)
    ax.set_title("Feature Importance (Mean |PCA Loading| dari PC1-PC3)", fontweight="bold")
    ax.set_xlabel("Mean Absolute Loading")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
#  TAB 6 – INTERPRETASI BISNIS
# ════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-title">💼 Interpretasi Bisnis per Cluster</div>', unsafe_allow_html=True)

    if "km_labels" not in st.session_state:
        st.warning("Jalankan clustering terlebih dahulu.")
        st.stop()

    df_analysis = st.session_state["df_raw"].copy()
    df_analysis["Cluster"] = st.session_state["km_labels"]

    border_colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
                     "#1abc9c", "#e67e22", "#34495e"]

    for c in sorted(df_analysis["Cluster"].unique()):
        sub = df_analysis[df_analysis["Cluster"] == c]
        dom_sev    = sub["severity"].value_counts().idxmax()
        dom_type   = sub["defect_type"].value_counts().idxmax()
        dom_loc    = sub["defect_location"].value_counts().idxmax()
        dom_method = sub["inspection_method"].value_counts().idxmax()
        avg_cost   = sub["repair_cost"].mean()

        if dom_sev == "Critical":
            risk_label = "⚠️ HIGH RISK"
            rec = "Prioritaskan perbaikan segera, perketat proses inspeksi, investigasi root cause."
        elif dom_sev == "Minor" and avg_cost > 700:
            risk_label = "💰 ANOMALI BIAYA"
            rec = "Biaya tinggi untuk cacat ringan — evaluasi efisiensi proses perbaikan."
        elif dom_sev == "Moderate":
            risk_label = "⚡ MEDIUM RISK"
            rec = "Monitor rutin, optimalkan jadwal preventive maintenance."
        else:
            risk_label = "✅ LOW RISK"
            rec = "Pertahankan standar kualitas saat ini, efisiensi sudah baik."

        color = border_colors[c % len(border_colors)]
        st.markdown(f"""
        <div class="cluster-card" style="border-left-color: {color};">
            <h3 style="color:{color}; margin:0">Cluster {c} — {risk_label}</h3>
            <p style="color:#666; font-size:0.85rem">{len(sub)} produk ({len(sub)/len(df_analysis)*100:.1f}%)</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Jenis Cacat",    dom_type)
        col2.metric("Severity",       dom_sev)
        col3.metric("Lokasi",         dom_loc)
        col4.metric("Avg Biaya",      f"${avg_cost:.0f}")
        st.info(f"🔧 **Rekomendasi:** {rec}")
        st.markdown(f"**Metode Inspeksi Dominan:** {dom_method}")
        st.divider()

    # Heatmap komposisi
    st.subheader("🌡️ Komposisi Cluster vs Variabel Kategorik")
    cat_cols = ["defect_type", "severity", "defect_location", "inspection_method"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Komposisi Kategorik per Cluster (%)", fontsize=13, fontweight="bold")
    rgb_cmap2 = matplotlib.colors.LinearSegmentedColormap.from_list(
        "heat2", [(1,1,0.9), PALETTE[2], PALETTE[0]], N=256)
    for ax, cat in zip(axes.flatten(), cat_cols):
        ct = pd.crosstab(df_analysis["Cluster"], df_analysis[cat], normalize="index") * 100
        sns.heatmap(ct, annot=True, fmt=".1f", cmap=rgb_cmap2,
                    ax=ax, linewidths=0.5, annot_kws={"size":9})
        ax.set_title(cat.replace("_"," ").title(), fontweight="bold")
        ax.set_ylabel("Cluster")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # Download hasil
    st.divider()
    st.subheader("⬇️ Download Hasil")
    csv_result = df_analysis.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download CSV Hasil Clustering",
        data=csv_result,
        file_name="hasil_clustering.csv",
        mime="text/csv",
        use_container_width=True
    )

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.8rem'>"
    "UAS Project Kecerdasan Buatan T.A. 2025/2026 · "
    "Clustering Cacat Produk Industri Manufaktur"
    "</div>",
    unsafe_allow_html=True
)
