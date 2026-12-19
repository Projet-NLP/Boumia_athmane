import json

import numpy as np
from scipy.sparse import load_npz

np.set_printoptions(precision=3, suppress=True, linewidth=150)
D = "data/vectorized"

print("=" * 53)
print("1. LABELS (label_mapping.json)")
print("=" * 53)
with open(f"{D}/label_mapping.json", "r", encoding="utf-8") as f:
    mapping = json.load(f)
print("Themes and their numeric IDs:", mapping)
y_train = np.load(f"{D}/y_train.npy")
y_test = np.load(f"{D}/y_test.npy")
print(f"First 10 labels in y_train: {y_train[:10]}")
print(f"First 10 labels in y_test:  {y_test[:10]}")

print("\n" + "=" * 53)
print("2. FASTTEXT MATRIX (X_train_fasttext.npy)")
print("=" * 53)
X_ft = np.load(f"{D}/X_train_fasttext.npy")
ft_dim = X_ft.shape[1]
print(f"Matrix shape: {X_ft.shape} (books x {ft_dim} dimensions)")
print(f"First 15 values of the first book's vector:\n{X_ft[0, :15]}")

print("\n" + "=" * 53)
print("3. TF-IDF MATRIX (X_train_tfidf.npz)")
print("=" * 53)
X_tfidf = load_npz(f"{D}/X_train_tfidf.npz").tocsr()
print(f"Matrix shape: {X_tfidf.shape}")

print("\n" + "=" * 53)
print("4. HYBRID MATRIX (X_train_hybrid.npz)")
print("=" * 53)
X_h = load_npz(f"{D}/X_train_hybrid.npz").tocsr()
n_tfidf = X_h.shape[1] - ft_dim
print(f"Matrix shape: {X_h.shape} (books x [{n_tfidf} TF-IDF + {ft_dim} FastText])")
row = X_h[0].toarray()[0]
nz = np.nonzero(row)[0]
print(f"Non-zero features in book 1: {len(nz)} out of {X_h.shape[1]}")
print("\nFirst 10 active features (column : value):")
for idx in nz[:10]:
    kind = "TF-IDF" if idx < n_tfidf else "FastText"
    print(f"  Column {idx} ({kind}) : {row[idx]:.3f}")
print(f"\nBlock norms of book 1: TF-IDF = {np.linalg.norm(row[:n_tfidf]):.3f}, "
      f"FastText = {np.linalg.norm(row[n_tfidf:]):.3f}")