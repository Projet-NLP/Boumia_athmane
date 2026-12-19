
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate)

from common import (CLASSIFIERS, PARAM_GRIDS, REPS, RES_DIR, SCORING, SEED,
                    default_models, load_label_names, load_meta,
                    load_representations, prediction_rows, test_metrics)


def summarize(scores):
    row = {}
    for key in SCORING:
        vals = scores[f"test_{key}"]
        row[f"cv_{key}_mean"] = float(np.mean(vals))
        row[f"cv_{key}_std"] = float(np.std(vals))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="+", default=list(REPS), choices=list(REPS))
    ap.add_argument("--skip-nested", action="store_true",
                    help="skip the (slow) nested CV of the tuned models")
    args = ap.parse_args()

    print("Loading vectorized data...")
    reps, y_train, y_test = load_representations()
    label_names = load_label_names()
    meta_test = load_meta("test")
    RES_DIR.mkdir(exist_ok=True)

    outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    default_rows, nested_rows, tuned_test_rows, tuned_preds = [], [], [], []
    best_params = {}

    for rep_key in args.reps:
        X_train, X_test = reps[rep_key]
        best_params[rep_key] = {}
        print(f"\n{'=' * 70}\n{REPS[rep_key]}\n{'=' * 70}")

        for name in CLASSIFIERS:
            base = default_models()[name]

            
            sc = cross_validate(clone(base), X_train, y_train, cv=outer_cv,
                                scoring=SCORING, n_jobs=-1)
            row = {"representation": rep_key, "classifier": name, **summarize(sc)}
            default_rows.append(row)
            print(f"  {name:20s} default | CV acc: {row['cv_accuracy_mean']:.4f} "
                  f"± {row['cv_accuracy_std']:.4f}")

            
            if not args.skip_nested:
                est = GridSearchCV(clone(base), PARAM_GRIDS[name], cv=inner_cv,
                                   scoring="f1_weighted", n_jobs=1)
                sc = cross_validate(est, X_train, y_train, cv=outer_cv,
                                    scoring=SCORING, n_jobs=-1)
                row = {"representation": rep_key, "classifier": name, **summarize(sc)}
                nested_rows.append(row)
                print(f"  {name:20s} tuned   | CV acc: {row['cv_accuracy_mean']:.4f} "
                      f"± {row['cv_accuracy_std']:.4f}  (nested)")

            
            gs = GridSearchCV(clone(base), PARAM_GRIDS[name], cv=inner_cv,
                              scoring="f1_weighted", n_jobs=-1, refit=True)
            gs.fit(X_train, y_train)
            best_params[rep_key][name] = {
                "params": gs.best_params_,
                "inner_cv_f1": float(gs.best_score_),
            }
            y_pred = gs.predict(X_test)
            m = test_metrics(y_test, y_pred)
            n_ok = int((y_pred == y_test).sum())
            tuned_test_rows.append({"representation": rep_key, "classifier": name,
                                    "correct": n_ok, "n_test": len(y_test), **m})
            tuned_preds += prediction_rows(rep_key, name, "tuned", meta_test,
                                           y_test, y_pred, label_names)
            print(f"  {name:20s} best params: {gs.best_params_} | "
                  f"test acc: {m['accuracy']:.4f} ({n_ok}/{len(y_test)})")

    # save 
    def save(rows, filename):
        if rows:
            pd.DataFrame(rows).round(4).to_csv(RES_DIR / filename, index=False)

    save(default_rows, "cv_default.csv")
    save(nested_rows, "cv_tuned_nested.csv")
    save(tuned_test_rows, "test_tuned.csv")
    pd.DataFrame(tuned_preds).to_csv(RES_DIR / "test_predictions_tuned.csv",
                                     index=False, encoding="utf-8-sig")
    with open(RES_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, default=str)

    print("\n" + "=" * 80)
    print("SUMMARY (accuracy, mean ± std over 25 folds)")
    print("=" * 80)
    for title, rows in (("DEFAULT parameters", default_rows),
                        ("TUNED (nested CV)", nested_rows)):
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["accuracy"] = df.apply(
            lambda r: f"{100 * r.cv_accuracy_mean:.1f} ± {100 * r.cv_accuracy_std:.1f}", axis=1)
        table = df.pivot(index="classifier", columns="representation", values="accuracy")
        table = table.reindex(CLASSIFIERS)[[r for r in REPS if r in table.columns]]
        print(f"\n{title}\n{table.to_markdown()}")

    print("\nTUNED models on the test set")
    df = pd.DataFrame(tuned_test_rows)
    df["acc"] = df["correct"].astype(str) + "/" + df["n_test"].astype(str)
    print(df.pivot(index="classifier", columns="representation", values="acc")
          .reindex(CLASSIFIERS).to_markdown())
    print("\nFiles saved in results/")


if __name__ == "__main__":
    main()