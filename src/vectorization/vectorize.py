import json
import os
import zlib

import numpy as np
import pandas as pd
from gensim.models import FastText
from scipy.sparse import hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, normalize

INPUT_FILE = "data/processed/student_4_preprocessed.jsonl"
OUTPUT_DIR = "data/vectorized"
MAX_FEATURES = 5000  # To avoid Curse of Dimensionality
FT_DIM = 200
FT_EPOCHS = 30
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


def stable_hash(s):
    """Deterministic hash. Gensim's default uses Python's hash(), which changes
    between launches unless PYTHONHASHSEED is set."""
    return zlib.crc32(str(s).encode("utf-8"))


def load_data(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    df = pd.DataFrame(data)

    df = df[df["status"] == "ok"]
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()
    return train_df, test_df


def vectorize_fasttext(train_df, test_df):
    """FastText (sub-word embeddings), trained on the training books only."""
    print(f"  -> Training FastText ({FT_DIM} dimensions, {FT_EPOCHS} epochs)...")
    train_sentences = train_df["tokens"].tolist()

    # workers=1 + seed + stable hashfxn => identical vectors at every run
    ft_model = FastText(
        vector_size=FT_DIM, window=5, min_count=1,
        workers=1, seed=SEED, hashfxn=stable_hash,
    )
    ft_model.build_vocab(corpus_iterable=train_sentences)
    ft_model.train(corpus_iterable=train_sentences,
                   total_examples=len(train_sentences), epochs=FT_EPOCHS)

    def get_doc_vector(tokens):
        if not tokens:
            return np.zeros(ft_model.vector_size)
        return np.mean([ft_model.wv[word] for word in tokens], axis=0)

    X_train_ft = np.array([get_doc_vector(t) for t in train_df["tokens"]])
    X_test_ft = np.array([get_doc_vector(t) for t in test_df["tokens"]])
    return X_train_ft, X_test_ft


def vectorize_tfidf(train_df, test_df):
    """TF-IDF (unigrams + bigrams); vocabulary and IDF learned on train only."""
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, min_df=2, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(train_df["text_clean"])
    X_test_tfidf = vectorizer.transform(test_df["text_clean"])
    return X_train_tfidf, X_test_tfidf


def vectorize_hybrid(X_train_tfidf, X_test_tfidf, X_train_ft, X_test_ft):
    """Hybrid = TF-IDF block and raw FastText block side by side (no extra normalisation)."""
    X_train_hybrid = hstack([X_train_tfidf, X_train_ft]).tocsr()
    X_test_hybrid = hstack([X_test_tfidf, X_test_ft]).tocsr()
    return X_train_hybrid, X_test_hybrid


def vectorize_hybrid_norm(X_train_tfidf, X_test_tfidf, X_train_ft, X_test_ft):
    """Hybrid v2 = TF-IDF block + L2-normalised FastText block (both blocks have norm 1)."""
    X_train_h = hstack([X_train_tfidf, normalize(X_train_ft, norm="l2")]).tocsr()
    X_test_h = hstack([X_test_tfidf, normalize(X_test_ft, norm="l2")]).tocsr()
    return X_train_h, X_test_h


def compute_stats(train_df, test_df, X_train_tfidf, X_train_ft, X_train_hybrid):
    """Numbers quoted in the report (OOV, density, block norms), computed from the data."""
    train_vocab = {t for toks in train_df["tokens"] for t in toks}
    test_tokens = [t for toks in test_df["tokens"] for t in toks]
    oov_occ = sum(t not in train_vocab for t in test_tokens)
    distinct_test = set(test_tokens)
    oov_distinct = len(distinct_test - train_vocab)
    per_book = [
        np.mean([t not in train_vocab for t in toks]) if toks else 0.0
        for toks in test_df["tokens"]
    ]
    tfidf_norms = np.sqrt(np.asarray(X_train_tfidf.multiply(X_train_tfidf).sum(axis=1)).ravel())
    ft_norms = np.linalg.norm(X_train_ft, axis=1)
    n_rows, n_cols = X_train_hybrid.shape
    return {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_vocab_size": len(train_vocab),
        "test_tokens": len(test_tokens),
        "oov_occurrences": int(oov_occ),
        "oov_rate_occurrences": oov_occ / len(test_tokens),
        "test_distinct_words": len(distinct_test),
        "oov_distinct": oov_distinct,
        "oov_rate_distinct": oov_distinct / len(distinct_test),
        "oov_rate_mean_per_book": float(np.mean(per_book)),
        "hybrid_shape_train": [int(n_rows), int(n_cols)],
        "hybrid_density_train": X_train_hybrid.nnz / (n_rows * n_cols),
        "tfidf_nonzero_terms_per_train_book": float(np.mean(np.diff(X_train_tfidf.tocsr().indptr))),
        "tfidf_block_mean_norm": float(tfidf_norms.mean()),
        "fasttext_block_mean_norm": float(ft_norms.mean()),
    }


def main():
    print("Loading preprocessed data...")
    train_df, test_df = load_data(INPUT_FILE)
    print(f"Train instances: {len(train_df)} | Test instances: {len(test_df)}")

    # Labels
    print("\nEncoding and saving target labels...")
    le = LabelEncoder()
    le.fit(pd.concat([train_df["theme"], test_df["theme"]]))
    np.save(f"{OUTPUT_DIR}/y_train.npy", le.transform(train_df["theme"]))
    np.save(f"{OUTPUT_DIR}/y_test.npy", le.transform(test_df["theme"]))
    label_mapping = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
    with open(f"{OUTPUT_DIR}/label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label_mapping, f, ensure_ascii=False, indent=4)

    
    for split, df in (("train", train_df), ("test", test_df)):
        meta = df[["id", "title", "author", "theme"]].to_dict(orient="records")
        with open(f"{OUTPUT_DIR}/books_{split}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    # FastText
    print("\n[1/3] FastText embeddings")
    X_train_ft, X_test_ft = vectorize_fasttext(train_df, test_df)
    np.save(f"{OUTPUT_DIR}/X_train_fasttext.npy", X_train_ft)
    np.save(f"{OUTPUT_DIR}/X_test_fasttext.npy", X_test_ft)
    print(f"      Shape: {X_train_ft.shape}")

    # TF-IDF alone
    print("\n[2/3] TF-IDF (unigrams + bigrams)")
    X_train_tfidf, X_test_tfidf = vectorize_tfidf(train_df, test_df)
    save_npz(f"{OUTPUT_DIR}/X_train_tfidf.npz", X_train_tfidf)
    save_npz(f"{OUTPUT_DIR}/X_test_tfidf.npz", X_test_tfidf)
    print(f"      Shape: {X_train_tfidf.shape}")

    # Hybrid
    print("\n[3/3] Hybrid (TF-IDF + FastText)")
    X_train_hybrid, X_test_hybrid = vectorize_hybrid(
        X_train_tfidf, X_test_tfidf, X_train_ft, X_test_ft)
    save_npz(f"{OUTPUT_DIR}/X_train_hybrid.npz", X_train_hybrid)
    save_npz(f"{OUTPUT_DIR}/X_test_hybrid.npz", X_test_hybrid)
    print(f"      Shape: {X_train_hybrid.shape}")

    
    print("\n[extra] Hybrid with L2-normalised FastText block")
    X_train_hn, X_test_hn = vectorize_hybrid_norm(
        X_train_tfidf, X_test_tfidf, X_train_ft, X_test_ft)
    save_npz(f"{OUTPUT_DIR}/X_train_hybrid_norm.npz", X_train_hn)
    save_npz(f"{OUTPUT_DIR}/X_test_hybrid_norm.npz", X_test_hn)
    print(f"      Shape: {X_train_hn.shape}")

    # Statistics quoted in the report
    stats = compute_stats(train_df, test_df, X_train_tfidf, X_train_ft, X_train_hybrid)
    with open(f"{OUTPUT_DIR}/vectorization_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("\nStatistics (saved to vectorization_stats.json):")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print(f"\nVectorization complete! All files saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()