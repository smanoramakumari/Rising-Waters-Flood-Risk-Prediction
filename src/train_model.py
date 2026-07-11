"""
Rising Waters — Model Training & Evaluation
=============================================
Trains Decision Tree, Random Forest, KNN, and XGBoost classifiers.
Evaluates each model and saves the best-performing one for deployment.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc
)
import joblib
import warnings
warnings.filterwarnings("ignore")

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import preprocess_pipeline

# ── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "data", "floods.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "notebooks", "plots")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Preprocess Data ──────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_pipeline(
    DATASET_PATH, scaler_save_path=SCALER_PATH
)

# ── Define Models ────────────────────────────────────────────────────────────

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10, min_samples_split=5, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=3, random_state=42, n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=7, weights="distance", n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric="logloss", verbosity=0
    ),
}

# ── Train & Evaluate ────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  MODEL TRAINING & EVALUATION")
print("=" * 70)

results = {}
model_objects = {}

for name, model in models.items():
    print(f"\n{'─' * 70}")
    print(f"  📊 Training: {name}")
    print(f"{'─' * 70}")

    # Train
    model.fit(X_train, y_train)
    model_objects[name] = model

    # Predict
    y_pred = model.predict(X_test)

    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No Flood", "Flood"])

    results[name] = {
        "accuracy": acc,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }

    print(f"\n  Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n  Classification Report:\n{report}")

# ── Comparison Summary ──────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  MODEL COMPARISON SUMMARY")
print("=" * 70)

comparison_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": [r["accuracy"] for r in results.values()],
    "Accuracy (%)": [f"{r['accuracy'] * 100:.2f}%" for r in results.values()],
}).sort_values("Accuracy", ascending=False)

print(f"\n{comparison_df.to_string(index=False)}")

# ── Plot: Model Comparison ──────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#1976D2", "#388E3C", "#F57C00", "#D32F2F"]
bars = ax.bar(comparison_df["Model"], comparison_df["Accuracy"], color=colors,
              edgecolor="white", linewidth=2)

for bar, acc in zip(bars, comparison_df["Accuracy"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{acc:.4f}", ha="center", fontweight="bold", fontsize=12)

ax.set_ylim(0.8, 1.02)
ax.set_title("Model Accuracy Comparison", fontsize=16, fontweight="bold")
ax.set_ylabel("Accuracy Score")
ax.set_xlabel("Classification Model")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "08_model_comparison.png"), bbox_inches="tight")
plt.close()
print("\n   ✅ Saved: 08_model_comparison.png")

# ── Plot: Confusion Matrices ────────────────────────────────────────────────

fig, axes = plt.subplots(1, 4, figsize=(24, 5))
for i, (name, result) in enumerate(results.items()):
    ax = axes[i]
    sns.heatmap(result["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Flood", "Flood"], yticklabels=["No Flood", "Flood"],
                ax=ax, cbar=False, annot_kws={"fontsize": 14})
    ax.set_title(f"{name}\nAcc: {result['accuracy']:.4f}", fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

plt.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "09_confusion_matrices.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 09_confusion_matrices.png")

# ── Plot: Feature Importance (for tree-based models) ─────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
tree_models = ["Decision Tree", "Random Forest", "XGBoost"]

for i, name in enumerate(tree_models):
    ax = axes[i]
    model = model_objects[name]
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    ax.barh(range(len(feature_names)),
            importances[indices],
            color=colors[i], edgecolor="white", alpha=0.85)
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels([feature_names[j] for j in indices])
    ax.set_title(f"{name}\nFeature Importance", fontweight="bold")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()

plt.suptitle("Feature Importance — Tree-Based Models", fontsize=16, fontweight="bold", y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "10_feature_importance.png"), bbox_inches="tight")
plt.close()
print("   ✅ Saved: 10_feature_importance.png")

# ── Select & Save Best Model ────────────────────────────────────────────────

best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = model_objects[best_name]
best_accuracy = results[best_name]["accuracy"]

print(f"\n{'=' * 70}")
print(f"  🏆 BEST MODEL: {best_name}")
print(f"     Accuracy: {best_accuracy:.4f} ({best_accuracy * 100:.2f}%)")
print(f"{'=' * 70}")

# Save model
joblib.dump(best_model, MODEL_PATH)
print(f"\n   💾 Model saved: {MODEL_PATH}")
print(f"   💾 Scaler saved: {SCALER_PATH}")

# Save a metadata file
metadata = {
    "best_model": best_name,
    "accuracy": best_accuracy,
    "features": feature_names,
    "n_features": len(feature_names),
    "all_results": {k: v["accuracy"] for k, v in results.items()},
}
joblib.dump(metadata, os.path.join(MODELS_DIR, "metadata.pkl"))
print(f"   💾 Metadata saved: {os.path.join(MODELS_DIR, 'metadata.pkl')}")

print(f"\n{'=' * 70}")
print(f"  TRAINING COMPLETE")
print(f"{'=' * 70}")
