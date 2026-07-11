"""
Rising Waters — Exploratory Data Analysis & Visualization
==========================================================
Comprehensive EDA script that generates all analysis plots
and prints descriptive statistics for the flood prediction dataset.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ────────────────────────────────────────────────────────────

DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "floods.csv")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Style settings
plt.rcParams.update({
    "figure.figsize": (12, 8),
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})
sns.set_style("whitegrid")
PALETTE = ["#2196F3", "#FF5722"]  # Blue (NO), Red (YES)

# ── Load Dataset ─────────────────────────────────────────────────────────────

print("=" * 70)
print("  RISING WATERS — Exploratory Data Analysis")
print("=" * 70)

df = pd.read_csv(DATASET_PATH)

print(f"\n📂 Dataset loaded: {DATASET_PATH}")
print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")

# ── 1. Descriptive Statistics ────────────────────────────────────────────────

print("─" * 70)
print("1. DESCRIPTIVE STATISTICS")
print("─" * 70)

print("\n📋 Data Types:")
print(df.dtypes)

print("\n📋 First 5 Rows:")
print(df.head())

print("\n📋 Statistical Summary:")
print(df.describe())

print("\n📋 Missing Values:")
missing = df.isnull().sum()
print(missing[missing > 0])
print(f"   Total missing: {df.isnull().sum().sum()} / {df.size} ({df.isnull().sum().sum()/df.size*100:.2f}%)")

print("\n📋 Target Distribution:")
print(df["FLOODS"].value_counts())
print(f"   Flood rate: {(df['FLOODS'] == 'YES').sum() / len(df) * 100:.1f}%")

# ── 2. Class Distribution ───────────────────────────────────────────────────

print("\n─" * 70)
print("2. CLASS DISTRIBUTION")
print("─" * 70)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Bar chart
counts = df["FLOODS"].value_counts()
axes[0].bar(counts.index, counts.values, color=PALETTE, edgecolor="white", linewidth=2)
axes[0].set_title("Flood Event Distribution (Bar Chart)", fontweight="bold")
axes[0].set_xlabel("Flood Occurrence")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold", fontsize=13)

# Pie chart
axes[1].pie(counts.values, labels=counts.index, colors=PALETTE,
            autopct="%1.1f%%", startangle=90, textprops={"fontsize": 13},
            explode=(0.05, 0.05), shadow=True)
axes[1].set_title("Flood Event Distribution (Pie Chart)", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_class_distribution.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 01_class_distribution.png")

# ── 3. Univariate Analysis — Distribution Plots ─────────────────────────────

print("\n─" * 70)
print("3. UNIVARIATE ANALYSIS — Distribution Plots")
print("─" * 70)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

fig, axes = plt.subplots(3, 4, figsize=(22, 16))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    ax = axes[i]
    sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#1976D2", edgecolor="white", alpha=0.7)
    ax.set_title(f"Distribution of {col}", fontweight="bold")
    ax.axvline(df[col].mean(), color="#FF5722", linestyle="--", label=f"Mean: {df[col].mean():.1f}")
    ax.axvline(df[col].median(), color="#4CAF50", linestyle="-.", label=f"Median: {df[col].median():.1f}")
    ax.legend(fontsize=8)

# Hide unused subplots
for j in range(len(numeric_cols), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Univariate Analysis — Feature Distributions", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "02_univariate_distributions.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 02_univariate_distributions.png")

# ── 4. Bivariate Analysis — Box Plots by Flood Class ────────────────────────

print("\n─" * 70)
print("4. BIVARIATE ANALYSIS — Box Plots by Flood Class")
print("─" * 70)

fig, axes = plt.subplots(3, 4, figsize=(22, 16))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    ax = axes[i]
    sns.boxplot(x="FLOODS", y=col, data=df, ax=ax, palette=PALETTE,
                hue="FLOODS", legend=False)
    ax.set_title(f"{col} by Flood Class", fontweight="bold")

for j in range(len(numeric_cols), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Bivariate Analysis — Features by Flood Occurrence", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_bivariate_boxplots.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 03_bivariate_boxplots.png")

# ── 5. Multivariate Analysis — Correlation Heatmap ──────────────────────────

print("\n─" * 70)
print("5. MULTIVARIATE ANALYSIS — Correlation Heatmap")
print("─" * 70)

# Encode FLOODS for correlation
df_encoded = df.copy()
df_encoded["FLOODS_encoded"] = (df_encoded["FLOODS"] == "YES").astype(int)

corr_matrix = df_encoded[numeric_cols + ["FLOODS_encoded"]].corr()

fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
cmap = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0, annot=True,
            fmt=".2f", square=True, linewidths=1, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "04_correlation_heatmap.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 04_correlation_heatmap.png")

# ── 6. Outlier Detection — Box Plots ────────────────────────────────────────

print("\n─" * 70)
print("6. OUTLIER DETECTION — Box Plots")
print("─" * 70)

fig, axes = plt.subplots(2, 5, figsize=(24, 10))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    ax = axes[i]
    bp = ax.boxplot(df[col].dropna(), patch_artist=True)
    bp["boxes"][0].set_facecolor("#42A5F5")
    bp["boxes"][0].set_edgecolor("#1565C0")
    bp["medians"][0].set_color("#FF5722")
    bp["medians"][0].set_linewidth(2)
    ax.set_title(col, fontweight="bold")

    # Count outliers using IQR
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
    ax.text(0.5, 0.02, f"Outliers: {outliers}", transform=ax.transAxes,
            ha="center", fontsize=10, color="#D32F2F", fontweight="bold")

for j in range(len(numeric_cols), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Outlier Detection — Box Plots", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "05_outlier_boxplots.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 05_outlier_boxplots.png")

# ── 7. Pairplot (Subset of Key Features) ────────────────────────────────────

print("\n─" * 70)
print("7. PAIRPLOT — Key Features")
print("─" * 70)

key_features = ["AnnualRainfall", "MonsoonRainfall", "Humidity", "RiverDischarge", "FLOODS"]
g = sns.pairplot(df[key_features].dropna(), hue="FLOODS", palette=PALETTE,
                 diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20})
g.figure.suptitle("Pairplot — Key Features by Flood Class", y=1.02, fontsize=16, fontweight="bold")
plt.savefig(os.path.join(PLOTS_DIR, "06_pairplot.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 06_pairplot.png")

# ── 8. Feature Importance Preview (Mean values by class) ─────────────────────

print("\n─" * 70)
print("8. FEATURE MEANS BY CLASS")
print("─" * 70)

means = df.groupby("FLOODS")[numeric_cols].mean()
print(means.T)

fig, ax = plt.subplots(figsize=(14, 7))
means.T.plot(kind="barh", ax=ax, color=PALETTE, edgecolor="white", linewidth=1)
ax.set_title("Mean Feature Values by Flood Class", fontsize=16, fontweight="bold")
ax.set_xlabel("Mean Value")
ax.legend(title="FLOODS", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "07_feature_means_by_class.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 07_feature_means_by_class.png")

# ── Summary ──────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  EDA COMPLETE — All plots saved to: notebooks/plots/")
print("=" * 70)
