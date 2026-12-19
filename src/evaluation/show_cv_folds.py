
import argparse
import json

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from common import (CLASSIFIERS, REPS, RES_DIR, SEED, default_models,
                    load_label_names, load_representations)

ap = argparse.ArgumentParser()
ap.add_argument("--rep", default="hybrid", choices=list(REPS))
ap.add_argument("--clf", default="SVM", choices=CLASSIFIERS)
ap.add_argument("--params", default="tuned", choices=["tuned", "default"])
args = ap.parse_args()

reps, y_train, _ = load_representations()
X_train = reps[args.rep][0]
names = load_label_names()

model = default_models()[args.clf]
if args.params == "tuned":
    with open(RES_DIR / "best_params.json", encoding="utf-8") as f:
        params = json.load(f)[args.rep][args.clf]["params"]
    model.set_params(**params)
    print(f"Tuned parameters: {params}")
print(f"{args.clf} on {REPS[args.rep]} ({args.params} parameters), "
      f"{len(y_train)} training books\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
accuracies = []
for fold, (tr, va) in enumerate(cv.split(X_train, y_train), start=1):
    m = clone(model).fit(X_train[tr], y_train[tr])
    preds = m.predict(X_train[va])
    acc = accuracy_score(y_train[va], preds)
    cm = confusion_matrix(y_train[va], preds, labels=list(range(len(names))))
    accuracies.append(acc)

    print(f"--- Fold {fold} ---")
    print(f"Train: {len(tr)} books | Validation: {len(va)} books")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"{'':16s}" + "".join(f"Pred {n[:9]:<11s}" for n in names))
    for i, n in enumerate(names):
        print(f"{'Actual ' + n[:9]:<16s}" + "".join(f"{cm[i][j]:<16d}" for j in range(len(names))))
    print()

print("=" * 50)
print(f"Average accuracy: {np.mean(accuracies) * 100:.2f}% "
      f"(std {np.std(accuracies) * 100:.2f})")