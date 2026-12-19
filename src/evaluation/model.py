
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))



from common import (CLASSIFIERS, REPS, RES_DIR, default_models, load_label_names,
                    load_meta, load_representations, prediction_rows, test_metrics)

print("Loading vectorized data...")
reps, y_train, y_test = load_representations()
label_names = load_label_names()
meta_test = load_meta("test")

results, predictions = [], []
for rep_key, (X_train, X_test) in reps.items():
    print(f"\n--- {REPS[rep_key]} ---")
    models = default_models()
    for name in CLASSIFIERS:
        model = models[name]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        m = test_metrics(y_test, y_pred)
        m["train_accuracy"] = float((model.predict(X_train) == y_train).mean())
        n_ok = int((y_pred == y_test).sum())
        print(f"  {name:20s} | Acc: {m['accuracy']:.4f} ({n_ok}/{len(y_test)}) "
              f"| P: {m['precision']:.4f} | R: {m['recall']:.4f} | F1: {m['f1']:.4f}")
        results.append({"representation": rep_key, "classifier": name,
                        "correct": n_ok, "n_test": len(y_test), **m})
        predictions += prediction_rows(rep_key, name, "default", meta_test,
                                       y_test, y_pred, label_names)

RES_DIR.mkdir(exist_ok=True)
df = pd.DataFrame(results).round(4)
df.to_csv(RES_DIR / "test_default.csv", index=False)
pred_df = pd.DataFrame(predictions)
pred_df.to_csv(RES_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 80)
print("TEST RESULTS (default parameters), saved to results/test_default.csv")
print("=" * 80)
print(df.to_markdown(index=False))

errors = pred_df[(~pred_df["correct"])]
print("\nMisclassified test books:")
if errors.empty:
    print("  none")
else:
    for _, r in errors.iterrows():
        print(f"  [{r['representation']} / {r['classifier']}] {r['title']} "
              f"(true: {r['true_label']}, predicted: {r['pred_label']})")