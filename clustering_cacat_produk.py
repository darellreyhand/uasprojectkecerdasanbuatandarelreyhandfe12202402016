# ============================================================
#  ANALISIS CLUSTERING CACAT PRODUK INDUSTRI MANUFAKTUR
#  Dataset   : defects_data.csv
#  Algoritma : K-Means + DBSCAN + Agglomerative Clustering
#  Author    : UAS Project Kecerdasan Buatan 2025/2026
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (ganti ke "TkAgg" / "Qt5Agg" di VS Code lokal)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score)
from sklearn.neighbors import NearestNeighbors

import os, sys

# ── Buat folder output ────────────────────────────────────────
OUT_DIR = "output_clustering"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Palet warna RGB acak (deterministik agar reproducible) ────
rng = np.random.default_rng(42)
def rgb_palette(n):
    """Generate n warna RGB random yang kontras."""
    colors = rng.integers(30, 230, size=(n, 3)) / 255.0
    return [tuple(c) for c in colors]

PALETTE_CAT = rgb_palette(10)          # untuk kategori
PALETTE_CLU = rgb_palette(12)          # untuk cluster label


# ═══════════════════════════════════════════════════════════════
#  TAHAP 1 – LOAD DATA
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 1 – LOAD DATA")
print("="*65)

DATA_PATH = "defects_data__1_.csv"
if not os.path.exists(DATA_PATH):
    # Coba path relatif umum
    for p in ["defects_data.csv", "data/defects_data__1_.csv"]:
        if os.path.exists(p):
            DATA_PATH = p
            break

df_raw = pd.read_csv(DATA_PATH)
print(f"✔  Dataset berhasil dimuat: {df_raw.shape[0]} baris × {df_raw.shape[1]} kolom")
print(f"   Kolom : {df_raw.columns.tolist()}")
print(df_raw.head())

df = df_raw.copy()


# ═══════════════════════════════════════════════════════════════
#  TAHAP 2 – EKSPLORASI DATA AWAL (EDA)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 2 – EKSPLORASI DATA AWAL (EDA)")
print("="*65)

print("\n[2.1] Info Tipe Data:")
print(df.dtypes)

print("\n[2.2] Statistik Deskriptif:")
print(df.describe(include="all"))

# ── Visualisasi distribusi kategorik ─────────────────────────
cat_cols = ["defect_type", "defect_location", "severity", "inspection_method"]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Distribusi Variabel Kategorik", fontsize=16, fontweight="bold")
for ax, col in zip(axes.flatten(), cat_cols):
    vc = df[col].value_counts()
    colors = PALETTE_CAT[:len(vc)]
    bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
    ax.set_ylabel("Frekuensi")
    for bar, val in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(val), ha="center", va="bottom", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_distribusi_kategorik.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/01_distribusi_kategorik.png")

# ── Distribusi repair_cost ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Distribusi Repair Cost", fontsize=14, fontweight="bold")

# Histogram
axes[0].hist(df["repair_cost"], bins=30, color=PALETTE_CAT[2], edgecolor="white",
             linewidth=0.5)
axes[0].set_title("Histogram Repair Cost")
axes[0].set_xlabel("Repair Cost (USD)")
axes[0].set_ylabel("Frekuensi")
axes[0].axvline(df["repair_cost"].mean(), color="red", linestyle="--",
                label=f"Mean={df['repair_cost'].mean():.0f}")
axes[0].legend()

# Boxplot
axes[1].boxplot(df["repair_cost"], patch_artist=True,
                boxprops=dict(facecolor=PALETTE_CAT[3], color="navy"),
                medianprops=dict(color="red", linewidth=2))
axes[1].set_title("Boxplot Repair Cost")
axes[1].set_ylabel("Repair Cost (USD)")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_distribusi_repair_cost.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/02_distribusi_repair_cost.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 3 – PREPROCESSING
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 3 – PREPROCESSING")
print("="*65)

# ── 3.1 Cek Missing Values ────────────────────────────────────
print("\n[3.1] Missing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
print(missing_df)

threshold_impute = 75    # jika missing > 75% → drop kolom
threshold_drop   = 0     # jika missing ≤ threshold → imputasi

cols_drop_missing = missing_pct[missing_pct > threshold_impute].index.tolist()
if cols_drop_missing:
    print(f"\n  ⚠  Kolom missing >75%, di-DROP: {cols_drop_missing}")
    df.drop(columns=cols_drop_missing, inplace=True)

# Imputasi sisa missing
for col in df.columns:
    n_miss = df[col].isnull().sum()
    if n_miss > 0:
        if df[col].dtype in ["float64", "int64"]:
            fill_val = df[col].median()
            df[col].fillna(fill_val, inplace=True)
            print(f"  ✔  {col}: {n_miss} missing → imputasi dengan median ({fill_val:.2f})")
        else:
            fill_val = df[col].mode()[0]
            df[col].fillna(fill_val, inplace=True)
            print(f"  ✔  {col}: {n_miss} missing → imputasi dengan modus ('{fill_val}')")

print(f"\n  Total missing setelah imputasi: {df.isnull().sum().sum()}")

# ── 3.2 Cek Duplikasi ─────────────────────────────────────────
print("\n[3.2] Duplikasi Data:")
n_dup = df.duplicated().sum()
print(f"  Jumlah duplikat ditemukan: {n_dup}")
if n_dup > 0:
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  ✔  {n_dup} duplikat berhasil dihapus")
else:
    print("  ✔  Tidak ada duplikat")

# ── 3.3 Cek dan Atasi Outlier (IQR) ──────────────────────────
print("\n[3.3] Deteksi Outlier – Metode IQR:")
numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
# Hapus kolom ID dari pertimbangan outlier
id_like = [c for c in numeric_cols if "id" in c.lower()]
numeric_for_outlier = [c for c in numeric_cols if c not in id_like]

outlier_info = {}
for col in numeric_for_outlier:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask  = (df[col] < lower) | (df[col] > upper)
    n_out = mask.sum()
    outlier_info[col] = {"Q1": Q1, "Q3": Q3, "IQR": IQR, "lower": lower,
                         "upper": upper, "n_outlier": n_out}
    if n_out > 0:
        # Capping / Winsorizing – lebih aman daripada drop untuk clustering
        df[col] = np.clip(df[col], lower, upper)
        print(f"  ✔  {col}: {n_out} outlier di-cap ke [{lower:.2f}, {upper:.2f}]")
    else:
        print(f"  ✔  {col}: tidak ada outlier (range IQR = [{lower:.2f}, {upper:.2f}])")

# Visualisasi boxplot sebelum vs sesudah (repair_cost)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Outlier Detection – IQR Method", fontsize=14, fontweight="bold")
axes[0].boxplot(df_raw["repair_cost"], patch_artist=True,
                boxprops=dict(facecolor=PALETTE_CAT[5]))
axes[0].set_title("Sebelum Penanganan")
axes[0].set_ylabel("Repair Cost")
axes[1].boxplot(df["repair_cost"], patch_artist=True,
                boxprops=dict(facecolor=PALETTE_CAT[6]))
axes[1].set_title("Setelah Penanganan (Winsorizing)")
axes[1].set_ylabel("Repair Cost")
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_outlier_iqr.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/03_outlier_iqr.png")

# ── 3.4 Cek dan Atasi Noise ──────────────────────────────────
print("\n[3.4] Deteksi Noise (Z-Score |z| > 3.5):")
z_threshold = 3.5
noise_mask = pd.Series([False] * len(df))
for col in numeric_for_outlier:
    z = np.abs(stats.zscore(df[col]))
    noise_mask |= (z > z_threshold)

n_noise = noise_mask.sum()
print(f"  Baris dengan noise ekstrem (|Z| > {z_threshold}): {n_noise}")
if n_noise > 0:
    # Ganti dengan nilai batas (sama seperti IQR cap, noise sudah tertangani)
    # Karena kita sudah winsorize, biasanya 0 noise tersisa
    df = df[~noise_mask].reset_index(drop=True)
    print(f"  ✔  {n_noise} baris noise dihapus")
else:
    print("  ✔  Tidak ada noise ekstrem ditemukan setelah IQR capping")

print(f"\n  📊 Shape setelah preprocessing: {df.shape}")

# ── 3.5 Catatan: Data Tidak Seimbang pada Clustering ─────────
print("\n[3.5] Catatan – Data Tidak Seimbang pada Clustering:")
print("""
  PADA KLASIFIKASI : Data tidak seimbang SANGAT berpengaruh.
    → Model bias ke kelas mayoritas → akurasi semu tinggi tapi recall
      kelas minoritas rendah. Solusi: SMOTE, class_weight, oversampling.

  PADA CLUSTERING  : Data tidak seimbang TIDAK langsung berpengaruh
    pada algoritma (K-Means, DBSCAN). Namun perlu diperhatikan:
    ✔ K-Means bisa menghasilkan cluster kecil yang "tidak representatif"
    ✔ DBSCAN lebih tahan – cluster kecil terdeteksi sebagai noise
    ✔ Solusinya: Tambah bobot fitur, gunakan evaluasi silhouette score,
      atau pakai DBSCAN + tuning epsilon & min_samples
  """)

# ── 3.6 Feature Engineering & Encoding ───────────────────────
print("\n[3.6] Feature Engineering:")

# Parse tanggal → ekstrak fitur waktu
df["defect_date"] = pd.to_datetime(df["defect_date"], dayfirst=False, errors="coerce")
df["defect_month"]    = df["defect_date"].dt.month.fillna(0).astype(int)
df["defect_dayofweek"] = df["defect_date"].dt.dayofweek.fillna(0).astype(int)
df["defect_quarter"]  = df["defect_date"].dt.quarter.fillna(0).astype(int)
print("  ✔  Fitur temporal diekstrak: defect_month, defect_dayofweek, defect_quarter")

# Fitur baru: cost per severity risk (domain knowledge)
severity_risk = {"Minor": 1, "Moderate": 2, "Critical": 3}
df["severity_score"] = df["severity"].map(severity_risk)
df["cost_risk_ratio"] = df["repair_cost"] / df["severity_score"]
print("  ✔  Fitur baru: severity_score, cost_risk_ratio")

print("\n[3.7] Encoding Variabel Kategorik:")
# Label Encoding untuk kolom ordinal/nominal yang akan digunakan
le = LabelEncoder()
encode_cols = ["defect_type", "defect_location", "severity", "inspection_method"]
for col in encode_cols:
    df[f"{col}_enc"] = le.fit_transform(df[col])
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"  ✔  {col} → {col}_enc  | mapping: {mapping}")

# ── 3.8 Drop kolom yang berpotensi menyebabkan data leakage ──
print("\n[3.8] Drop Kolom (Mencegah Data Leakage & Kolom Non-informatif):")
drop_cols = ["defect_id", "product_id", "defect_date",
             "defect_type", "defect_location", "severity", "inspection_method"]
drop_cols = [c for c in drop_cols if c in df.columns]
df.drop(columns=drop_cols, inplace=True)
print(f"  ✔  Kolom di-drop: {drop_cols}")
print(f"  📊 Fitur akhir untuk clustering: {df.columns.tolist()}")

# ── 3.9 Feature Scaling ───────────────────────────────────────
print("\n[3.9] Feature Scaling – StandardScaler:")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
X_scaled_df = pd.DataFrame(X_scaled, columns=df.columns)
print(f"  ✔  Data ter-scale → mean≈0, std≈1")
print(f"  📊 Shape akhir: {X_scaled_df.shape}")

# Heatmap korelasi
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(X_scaled_df.corr(), dtype=bool))
rgb_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "rgb_custom", [PALETTE_CAT[0], (1,1,1), PALETTE_CAT[3]], N=256)
sns.heatmap(X_scaled_df.corr(), mask=mask, annot=True, fmt=".2f",
            cmap=rgb_cmap, center=0, ax=ax, linewidths=0.5,
            annot_kws={"size": 8})
ax.set_title("Heatmap Korelasi Fitur (Setelah Preprocessing)",
             fontsize=13, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_heatmap_korelasi.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/04_heatmap_korelasi.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 4 – PEMILIHAN JUMLAH CLUSTER OPTIMAL
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 4 – PEMILIHAN JUMLAH CLUSTER OPTIMAL")
print("="*65)

# ── Elbow Method ──────────────────────────────────────────────
print("\n[4.1] Elbow Method:")
inertias  = []
sil_scores = []
k_range = range(2, 12)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))
    print(f"  k={k:2d} | Inertia={km.inertia_:10.2f} | Silhouette={sil_scores[-1]:.4f}")

best_k = k_range.start + np.argmax(sil_scores)
print(f"\n  ✔  Jumlah cluster optimal (Silhouette tertinggi): k = {best_k}")

# Plot Elbow + Silhouette
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Penentuan Jumlah Cluster Optimal", fontsize=14, fontweight="bold")

c1, c2 = PALETTE_CAT[1], PALETTE_CAT[4]
axes[0].plot(list(k_range), inertias, "o-", color=c1, linewidth=2, markersize=8)
axes[0].axvline(best_k, color="red", linestyle="--", label=f"k={best_k}")
axes[0].set_title("Elbow Method (Inertia)")
axes[0].set_xlabel("Jumlah Cluster (k)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].legend(); axes[0].spines[["top","right"]].set_visible(False)

axes[1].plot(list(k_range), sil_scores, "s-", color=c2, linewidth=2, markersize=8)
axes[1].axvline(best_k, color="red", linestyle="--", label=f"k={best_k} optimal")
axes[1].set_title("Silhouette Score per k")
axes[1].set_xlabel("Jumlah Cluster (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend(); axes[1].spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05_elbow_silhouette.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/05_elbow_silhouette.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 5 – CLUSTERING
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 5 – CLUSTERING")
print("="*65)

# ── 5A. K-Means ──────────────────────────────────────────────
print("\n[5A] K-Means Clustering (k={})...".format(best_k))
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20, max_iter=500)
kmeans.fit(X_scaled)
df["KMeans_Label"] = kmeans.labels_

sil_km  = silhouette_score(X_scaled, kmeans.labels_)
cal_km  = calinski_harabasz_score(X_scaled, kmeans.labels_)
dav_km  = davies_bouldin_score(X_scaled, kmeans.labels_)
print(f"  Silhouette Score  : {sil_km:.4f}  (semakin tinggi ≈ cluster lebih terpisah)")
print(f"  Calinski-Harabasz : {cal_km:.4f}  (semakin tinggi ≈ cluster lebih kompak)")
print(f"  Davies-Bouldin    : {dav_km:.4f}  (semakin rendah ≈ cluster lebih baik)")
print(f"  Distribusi cluster:\n{pd.Series(kmeans.labels_).value_counts().sort_index()}")

# ── 5B. Agglomerative Clustering ─────────────────────────────
print("\n[5B] Agglomerative Clustering (k={})...".format(best_k))
agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
agg_labels = agg.fit_predict(X_scaled)
df["Agg_Label"] = agg_labels

sil_agg = silhouette_score(X_scaled, agg_labels)
cal_agg = calinski_harabasz_score(X_scaled, agg_labels)
dav_agg = davies_bouldin_score(X_scaled, agg_labels)
print(f"  Silhouette Score  : {sil_agg:.4f}")
print(f"  Calinski-Harabasz : {cal_agg:.4f}")
print(f"  Davies-Bouldin    : {dav_agg:.4f}")
print(f"  Distribusi cluster:\n{pd.Series(agg_labels).value_counts().sort_index()}")

# ── 5C. DBSCAN – tuning eps via k-distance ────────────────────
print("\n[5C] DBSCAN Clustering...")
nbrs = NearestNeighbors(n_neighbors=5).fit(X_scaled)
distances, _ = nbrs.kneighbors(X_scaled)
k_dist = np.sort(distances[:, 4])[::-1]

# Cari eps otomatis dari "knee" k-distance plot
knee_idx = np.argmax(np.diff(k_dist, 2))
eps_auto = k_dist[knee_idx]
eps_auto = max(eps_auto, 0.3)
eps_auto = round(eps_auto, 2)
print(f"  Auto-tuned eps: {eps_auto}")

dbscan = DBSCAN(eps=eps_auto, min_samples=5)
db_labels = dbscan.fit_predict(X_scaled)
n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
n_noise_db    = (db_labels == -1).sum()
print(f"  Jumlah cluster DBSCAN : {n_clusters_db}")
print(f"  Jumlah noise point    : {n_noise_db}")
df["DBSCAN_Label"] = db_labels

if n_clusters_db > 1:
    mask_valid = db_labels != -1
    sil_db  = silhouette_score(X_scaled[mask_valid], db_labels[mask_valid])
    cal_db  = calinski_harabasz_score(X_scaled[mask_valid], db_labels[mask_valid])
    dav_db  = davies_bouldin_score(X_scaled[mask_valid], db_labels[mask_valid])
    print(f"  Silhouette Score  : {sil_db:.4f}")
    print(f"  Calinski-Harabasz : {cal_db:.4f}")
    print(f"  Davies-Bouldin    : {dav_db:.4f}")
else:
    sil_db = cal_db = dav_db = 0.0
    print("  DBSCAN hanya menghasilkan 1 cluster → eps perlu disesuaikan")

# k-distance plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(k_dist, color=PALETTE_CAT[7], linewidth=1.5)
ax.axvline(knee_idx, color="red", linestyle="--", label=f"Knee ≈ eps={eps_auto}")
ax.set_title("K-Distance Plot (DBSCAN Tuning)", fontsize=13, fontweight="bold")
ax.set_xlabel("Data Points (terurut)")
ax.set_ylabel("Jarak ke Tetangga ke-5")
ax.legend(); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/06_dbscan_kdistance.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/06_dbscan_kdistance.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 6 – VISUALISASI CLUSTER (PCA 2D & 3D)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 6 – VISUALISASI CLUSTER")
print("="*65)

pca2 = PCA(n_components=2, random_state=42)
X_2d = pca2.fit_transform(X_scaled)
explained_2d = pca2.explained_variance_ratio_.sum() * 100

pca3 = PCA(n_components=3, random_state=42)
X_3d = pca3.fit_transform(X_scaled)
explained_3d = pca3.explained_variance_ratio_.sum() * 100

print(f"  PCA 2D – Variance explained: {explained_2d:.1f}%")
print(f"  PCA 3D – Variance explained: {explained_3d:.1f}%")

def plot_clusters_2d(X_2d, labels, title, filename, explained=None):
    unique_labels = sorted(set(labels))
    n_c = len(unique_labels)
    colors = PALETTE_CLU[:n_c]
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        name = f"Noise" if lbl == -1 else f"Cluster {lbl}"
        col  = (0.5, 0.5, 0.5) if lbl == -1 else colors[i]
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=[col], label=name, s=20, alpha=0.7, edgecolors="none")
    ax.set_title(title, fontsize=13, fontweight="bold")
    xlabel = f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)" if explained else "PC1"
    ylabel = f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)" if explained else "PC2"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=9, markerscale=1.5)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{filename}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Grafik disimpan: {OUT_DIR}/{filename}")

plot_clusters_2d(X_2d, kmeans.labels_,
                 f"K-Means Clustering (k={best_k}) – PCA 2D",
                 "07_kmeans_pca2d.png", explained=True)
plot_clusters_2d(X_2d, agg_labels,
                 f"Agglomerative Clustering (k={best_k}) – PCA 2D",
                 "08_agglomerative_pca2d.png", explained=True)
plot_clusters_2d(X_2d, db_labels,
                 f"DBSCAN Clustering (eps={eps_auto}) – PCA 2D",
                 "09_dbscan_pca2d.png", explained=True)

# ── Visualisasi 3D K-Means ────────────────────────────────────
fig = plt.figure(figsize=(12, 8))
ax3d = fig.add_subplot(111, projection="3d")
unique_labels_km = sorted(set(kmeans.labels_))
colors_3d = PALETTE_CLU[:len(unique_labels_km)]
for i, lbl in enumerate(unique_labels_km):
    mask = kmeans.labels_ == lbl
    ax3d.scatter(X_3d[mask, 0], X_3d[mask, 1], X_3d[mask, 2],
                 c=[colors_3d[i]], label=f"Cluster {lbl}", s=15, alpha=0.6)
ax3d.set_title(f"K-Means Clustering – PCA 3D ({explained_3d:.1f}% variance)",
               fontsize=12, fontweight="bold")
ax3d.set_xlabel("PC1"); ax3d.set_ylabel("PC2"); ax3d.set_zlabel("PC3")
ax3d.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/10_kmeans_pca3d.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/10_kmeans_pca3d.png")

# ── Dendrogram Agglomerative ──────────────────────────────────
print("\n  Membuat dendrogram Agglomerative...")
sample_idx = np.random.choice(len(X_scaled), size=min(200, len(X_scaled)), replace=False)
Z = linkage(X_scaled[sample_idx], method="ward")
fig, ax = plt.subplots(figsize=(14, 6))
dendrogram(Z, ax=ax, truncate_mode="level", p=5,
           color_threshold=0.7*max(Z[:, 2]),
           above_threshold_color="gray", leaf_font_size=7)
ax.set_title("Dendrogram – Agglomerative Clustering (Ward)", fontsize=13, fontweight="bold")
ax.set_xlabel("Sample Index"); ax.set_ylabel("Distance")
ax.axhline(np.percentile(Z[:, 2], 85), color="red", linestyle="--",
           label="Cut threshold")
ax.legend(); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/11_dendrogram.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/11_dendrogram.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 7 – EVALUASI & PERBANDINGAN MODEL
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 7 – EVALUASI DAN PERBANDINGAN MODEL")
print("="*65)

eval_data = {
    "Model": ["K-Means", "Agglomerative", "DBSCAN"],
    "Silhouette Score↑": [sil_km, sil_agg, sil_db],
    "Calinski-Harabasz↑": [cal_km, cal_agg, cal_db],
    "Davies-Bouldin↓": [dav_km, dav_agg, dav_db],
}
eval_df = pd.DataFrame(eval_data)
print(eval_df.to_string(index=False))

best_model = eval_df.loc[eval_df["Silhouette Score↑"].idxmax(), "Model"]
print(f"\n  🏆  Model terbaik berdasarkan Silhouette Score: {best_model}")

# Bar chart evaluasi
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Perbandingan Evaluasi Model Clustering", fontsize=14, fontweight="bold")
metrics  = ["Silhouette Score↑", "Calinski-Harabasz↑", "Davies-Bouldin↓"]
palettes = [PALETTE_CAT[0:3], PALETTE_CAT[3:6], PALETTE_CAT[6:9]]
arrows   = ["↑", "↑", "↓"]

for ax, metric, pal, arr in zip(axes, metrics, palettes, arrows):
    vals   = eval_df[metric].values
    models = eval_df["Model"].tolist()
    bars   = ax.bar(models, vals, color=pal, edgecolor="white", linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + abs(max(vals)-min(vals))*0.02,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(metric, fontsize=11, fontweight="bold")
    ax.set_ylabel("Score")
    ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/12_evaluasi_model.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/12_evaluasi_model.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 8 – ANALISIS MENDALAM CLUSTER TERBAIK (K-MEANS)
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 8 – ANALISIS MENDALAM CLUSTER TERBAIK (K-MEANS)")
print("="*65)

# Gabungkan cluster label ke data asli (sebelum encode)
df_analysis = df_raw.copy()
df_analysis["Cluster"] = kmeans.labels_

# Profil tiap cluster
print("\n[8.1] Profil Cluster – Statistik Deskriptif:")
for c in sorted(df_analysis["Cluster"].unique()):
    sub = df_analysis[df_analysis["Cluster"] == c]
    print(f"\n  📌 Cluster {c} (n={len(sub)})")
    print(f"     Repair Cost → Mean: ${sub['repair_cost'].mean():.2f}"
          f" | Median: ${sub['repair_cost'].median():.2f}"
          f" | Std: ${sub['repair_cost'].std():.2f}")
    for cat in ["defect_type", "severity", "defect_location", "inspection_method"]:
        top = sub[cat].value_counts().idxmax()
        pct = sub[cat].value_counts().iloc[0] / len(sub) * 100
        print(f"     {cat:20s}: dominan '{top}' ({pct:.1f}%)")

# ── Radar Chart profil cluster ────────────────────────────────
df_eng = X_scaled_df.copy()
df_eng["Cluster"] = kmeans.labels_
feature_cols = [c for c in X_scaled_df.columns]
cluster_means = df_eng.groupby("Cluster")[feature_cols].mean()

# Normalisasi ke [0,1] untuk radar
cm_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min() + 1e-9)
N_feat   = len(feature_cols)
angles   = np.linspace(0, 2 * np.pi, N_feat, endpoint=False).tolist()
angles  += angles[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"polar": True})
colors_radar = PALETTE_CLU[:best_k]
for i, row in cm_norm.iterrows():
    vals = row.tolist() + row.tolist()[:1]
    ax.plot(angles, vals, "o-", linewidth=2, label=f"Cluster {i}",
            color=colors_radar[i])
    ax.fill(angles, vals, alpha=0.12, color=colors_radar[i])

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_thetagrids(np.degrees(angles[:-1]),
                  [f.replace("_", "\n") for f in feature_cols], fontsize=8)
ax.set_title("Radar Chart – Profil Fitur per Cluster\n(nilai dinormalisasi)",
             fontsize=13, fontweight="bold", pad=30)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/13_radar_cluster_profile.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/13_radar_cluster_profile.png")

# ── Feature Importance via PCA Loadings (pengganti SHAP) ─────
print("\n[8.2] Analisis Feature Importance via PCA Loadings:")
pca_full = PCA(random_state=42)
pca_full.fit(X_scaled)
loadings = pd.DataFrame(pca_full.components_[:3].T,
                         index=feature_cols,
                         columns=["PC1", "PC2", "PC3"])
loadings["Importance"] = loadings.abs().mean(axis=1)
loadings_sorted = loadings.sort_values("Importance", ascending=False)
print(loadings_sorted.round(4).to_string())

# Visualisasi loadings
fig, ax = plt.subplots(figsize=(12, 6))
colors_imp = PALETTE_CLU[:len(loadings_sorted)]
bars = ax.barh(loadings_sorted.index, loadings_sorted["Importance"],
               color=colors_imp, edgecolor="white")
ax.set_title("Feature Importance berdasarkan PCA Loadings\n"
             "(rata-rata |loading| dari PC1, PC2, PC3)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Mean Absolute Loading")
for bar, val in zip(bars, loadings_sorted["Importance"]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=9)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/14_feature_importance_pca.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/14_feature_importance_pca.png")

# ── Distribusi repair_cost per cluster ────────────────────────
fig, axes = plt.subplots(1, best_k, figsize=(5*best_k, 5), sharey=True)
if best_k == 1:
    axes = [axes]
fig.suptitle("Distribusi Repair Cost per Cluster (K-Means)",
             fontsize=13, fontweight="bold")
for i, ax in enumerate(axes):
    sub = df_analysis[df_analysis["Cluster"] == i]["repair_cost"]
    ax.hist(sub, bins=20, color=PALETTE_CLU[i], edgecolor="white", linewidth=0.5)
    ax.set_title(f"Cluster {i}\n(n={len(sub)})", fontweight="bold")
    ax.set_xlabel("Repair Cost"); ax.set_ylabel("Count")
    ax.axvline(sub.mean(), color="red", linestyle="--",
               label=f"Mean=${sub.mean():.0f}")
    ax.legend(fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/15_repair_cost_per_cluster.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/15_repair_cost_per_cluster.png")

# ── Heatmap komposisi cluster vs kategorik ────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Komposisi Kategorik per Cluster (Heatmap)",
             fontsize=14, fontweight="bold")
rgb_cmap2 = matplotlib.colors.LinearSegmentedColormap.from_list(
    "heat2", [(1,1,0.9), PALETTE_CAT[2], PALETTE_CAT[0]], N=256)
for ax, cat in zip(axes.flatten(), cat_cols):
    ct = pd.crosstab(df_analysis["Cluster"], df_analysis[cat], normalize="index") * 100
    sns.heatmap(ct, annot=True, fmt=".1f", cmap=rgb_cmap2,
                ax=ax, linewidths=0.5, annot_kws={"size": 9})
    ax.set_title(cat.replace("_", " ").title(), fontweight="bold")
    ax.set_ylabel("Cluster")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/16_heatmap_cluster_kategorik.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Grafik disimpan: {OUT_DIR}/16_heatmap_cluster_kategorik.png")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 9 – INTERPRETASI BISNIS
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 9 – INTERPRETASI BISNIS")
print("="*65)

for c in sorted(df_analysis["Cluster"].unique()):
    sub = df_analysis[df_analysis["Cluster"] == c]
    dom_severity  = sub["severity"].value_counts().idxmax()
    dom_type      = sub["defect_type"].value_counts().idxmax()
    dom_loc       = sub["defect_location"].value_counts().idxmax()
    dom_method    = sub["inspection_method"].value_counts().idxmax()
    avg_cost      = sub["repair_cost"].mean()

    # Label otomatis berdasarkan profil
    if dom_severity == "Critical" and avg_cost > 600:
        label = "⚠  HIGH RISK – Cacat Kritis Berbiaya Tinggi"
    elif dom_severity == "Minor" and avg_cost < 400:
        label = "✅ LOW RISK – Cacat Ringan Berbiaya Rendah"
    else:
        label = "⚡ MEDIUM RISK – Cacat Sedang"

    print(f"""
  ── Cluster {c} [{label}] ──
     • Ukuran         : {len(sub)} produk ({len(sub)/len(df_analysis)*100:.1f}%)
     • Jenis Cacat    : {dom_type}
     • Tingkat Parah  : {dom_severity}
     • Lokasi Cacat   : {dom_loc}
     • Metode Inspeksi: {dom_method}
     • Rata-rata Biaya: ${avg_cost:.2f}
     • Rekomendasi    : {'Prioritaskan perbaikan proses & inspeksi lebih ketat' 
                         if 'HIGH' in label else 
                         'Monitor rutin & optimasi biaya maintenance'
                         if 'MEDIUM' in label else
                         'Pertahankan standar – efisiensi sudah baik'}""")


# ═══════════════════════════════════════════════════════════════
#  TAHAP 10 – SAVE OUTPUT & SUMMARY
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  TAHAP 10 – SAVE HASIL")
print("="*65)

# Simpan data dengan label cluster
output_csv = f"{OUT_DIR}/hasil_clustering.csv"
df_analysis.to_csv(output_csv, index=False)
print(f"  ✔  Data + label cluster disimpan: {output_csv}")

# Ringkasan evaluasi
eval_df.to_csv(f"{OUT_DIR}/evaluasi_model.csv", index=False)
print(f"  ✔  Evaluasi model disimpan: {OUT_DIR}/evaluasi_model.csv")

print(f"""
╔══════════════════════════════════════════════════════════════╗
║              RINGKASAN AKHIR                                 ║
╠══════════════════════════════════════════════════════════════╣
║  Dataset          : defects_data.csv (1000 baris × 8 kolom) ║
║  Fitur Akhir      : {df.shape[1]} fitur setelah feature engineering       ║
║  Model Terbaik    : {best_model:<20s} (Silhouette={max(sil_km,sil_agg,sil_db):.4f})  ║
║  Jumlah Cluster   : {best_k:<2d}                                          ║
╠══════════════════════════════════════════════════════════════╣
║  EVALUASI K-MEANS                                            ║
║  • Silhouette Score  : {sil_km:.4f}                              ║
║  • Calinski-Harabasz : {cal_km:.1f}                            ║
║  • Davies-Bouldin    : {dav_km:.4f}                              ║
╠══════════════════════════════════════════════════════════════╣
║  OUTPUT tersimpan di folder: {OUT_DIR:<30s}  ║
╚══════════════════════════════════════════════════════════════╝
""")
print("  ✅  Semua proses selesai! Cek folder output_clustering/")
