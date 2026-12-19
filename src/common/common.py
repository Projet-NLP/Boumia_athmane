
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
VEC_DIR = Path("data/vectorized")
RES_DIR = Path("results")


REPS = {"tfidf": "TF-IDF seul", "fasttext": "FastText seul", "hybrid": "Hybride"}
CLASSIFIERS = ["SVM", "Decision Tree", "Random Forest", "KNN", "Logistic Regression"]

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted",
    "f1": "f1_weighted",
}


def default_models():
    """Default-parameter classifiers (the ones described in section 5.2)."""
    return {
        "SVM": SVC(kernel="linear", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    }


PARAM_GRIDS = {
    "SVM": {"kernel": ["linear", "rbf"], "C": [0.1, 1, 10]},
    "Decision Tree": {"max_depth": [5, 10, 20, None], "min_samples_split": [2, 5, 10]},
    "Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [10, 20, None]},
    "KNN": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
    "Logistic Regression": {"C": [0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
}


def load_representations():
    """Return ({rep: (X_train, X_test)}, y_train, y_test)."""
    y_train = np.load(VEC_DIR / "y_train.npy")
    y_test = np.load(VEC_DIR / "y_test.npy")
    reps = {
        "tfidf": (
            load_npz(VEC_DIR / "X_train_tfidf.npz").tocsr(),
            load_npz(VEC_DIR / "X_test_tfidf.npz").tocsr(),
        ),
        "fasttext": (
            np.load(VEC_DIR / "X_train_fasttext.npy"),
            np.load(VEC_DIR / "X_test_fasttext.npy"),
        ),
        "hybrid": (
            load_npz(VEC_DIR / "X_train_hybrid.npz").tocsr(),
            load_npz(VEC_DIR / "X_test_hybrid.npz").tocsr(),
        ),
    }
    return reps, y_train, y_test


def load_label_names():
    """List of theme names indexed by numeric label (from label_mapping.json)."""
    with open(VEC_DIR / "label_mapping.json", encoding="utf-8") as f:
        mapping = json.load(f)
    names = [None] * len(mapping)
    for name, idx in mapping.items():
        names[idx] = name
    return names


def load_meta(split):
    """Book metadata (id, title, author, theme) in the same order as the matrices."""
    with open(VEC_DIR / f"books_{split}.json", encoding="utf-8") as f:
        return json.load(f)


def test_metrics(y_true, y_pred):
    """Accuracy + weighted precision/recall/F1 (weighted = averaging used in the report)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def prediction_rows(rep, clf, setting, meta_test, y_true, y_pred, label_names):
    """One row per test book, so errors can be traced back to titles."""
    rows = []
    for book, t, p in zip(meta_test, y_true, y_pred):
        rows.append({
            "representation": rep,
            "classifier": clf,
            "setting": setting,
            "book_id": book["id"],
            "title": book["title"],
            "true_label": label_names[int(t)],
            "pred_label": label_names[int(p)],
            "correct": bool(t == p),
        })
    return rows