
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from common import CLASSIFIERS, REPS, RES_DIR, load_label_names

ap = argparse.ArgumentParser()
ap.add_argument("--show", action="store_true")
ap.add_argument("--cm-rep", default="hybrid", choices=list(REPS))
ap.add_argument("--cm-clf", default="SVM", choices=CLASSIFIERS)
args = ap.parse_args()

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 12})

# CV bar chart
cv_default = pd.read_csv(RES_DIR / "cv_default.csv")
series = {}  # label -> (means, stds)
for rep_key, label in REPS.items():
    d = cv_default[cv_default.representation == rep_key].set_index("classifier").reindex(CLASSIFIERS)
    if d["cv_accuracy_mean"].notna().all():
        series[label] = (d["cv_accuracy_mean"].values, d["cv_accuracy_std"].values)

nested_path = RES_DIR / "cv_tuned_nested.csv"
if nested_path.exists():
    nested = pd.read_csv(nested_path)
    d = nested[nested.representation == "hybrid"].set_index("classifier").reindex(CLASSIFIERS)
    if d["cv_accuracy_mean"].notna().all():
        series["Hybride (réglé, CV imbriquée)"] = (d["cv_accuracy_mean"].values,
                                                   d["cv_accuracy_std"].values)

fig, ax = plt.subplots(figsize=(13, 6))
n = len(series)
width = 0.8 / n
x = np.arange(len(CLASSIFIERS))
for i, (label, (means, stds)) in enumerate(series.items()):
    ax.bar(x + (i - (n - 1) / 2) * width, means, width, yerr=stds, capsize=3,
           label=label, edgecolor="black", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(CLASSIFIERS)
ax.set_ylabel("Exactitude moyenne (CV 5x5)")
ax.set_title("Validation croisée sur les livres d'entraînement (barres d'erreur = écart-type)",
             fontsize=14, fontweight="bold", pad=15)
lo = min(m.min() - s.max() for m, s in series.values())
ax.set_ylim(max(0.0, lo - 0.05), 1.02)
ax.legend(loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig(RES_DIR / "cv_bar_chart.png", dpi=300)
print(f"Saved {RES_DIR / 'cv_bar_chart.png'}")

# test confusion matrix
names = load_label_names()
preds = pd.read_csv(RES_DIR / "test_predictions.csv")
sel = preds[(preds.representation == args.cm_rep) & (preds.classifier == args.cm_clf)]
cm = np.array([[((sel.true_label == t) & (sel.pred_label == p)).sum() for p in names]
               for t in names])

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            annot_kws={"size": 20, "weight": "bold"},
            xticklabels=[f"Prédit : {n}" for n in names],
            yticklabels=[f"Réel : {n}" for n in names], ax=ax)
ax.set_title(f"Matrice de confusion sur le test\n({REPS[args.cm_rep]}, {args.cm_clf})",
             fontsize=14, fontweight="bold", pad=15)
plt.ylabel("Classe réelle", fontsize=12, fontweight="bold")
plt.xlabel("Classe prédite", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(RES_DIR / "test_confusion_matrix.png", dpi=300)
print(f"Saved {RES_DIR / 'test_confusion_matrix.png'}")

if args.show:
    plt.show()