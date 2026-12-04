import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score

# =========================================================
# 1. LOAD DATA
# =========================================================
print("Loading vectorized data...")
# Labels
y_train = np.load("data/vectorized/y_train.npy")
y_test = np.load("data/vectorized/y_test.npy")

# FastText Vectors
X_train_ft = np.load("data/vectorized/X_train_fasttext.npy")
X_test_ft = np.load("data/vectorized/X_test_fasttext.npy")

# Hybrid Vectors (TF-IDF + FastText)
X_train_hybrid = load_npz("data/vectorized/X_train_hybrid.npz").tocsr()
X_test_hybrid = load_npz("data/vectorized/X_test_hybrid.npz").tocsr()

# =========================================================
# 2. DEFINE MODELS (From the Article)
# =========================================================
models = {
    "SVM": SVC(kernel='linear', random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

# =========================================================
# 3. EVALUATION FUNCTION
# =========================================================
def evaluate_models(X_train, X_test, method_name):
    results = []
    
    print(f"\n--- Training models on {method_name} ---")
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate Article Metrics (Weighted for multi-class)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Print immediately
        print(f"  {name:20s} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        
        # Save for the final table
        results.append({
            "Vectorization Method": method_name,
            "Classifier": name,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4)
        })
        
    return results

# =========================================================
# 4. MAIN EXECUTION
# =========================================================
if __name__ == "__main__":
    all_results = []
    
    # Test 1: FastText Only
    all_results.extend(evaluate_models(X_train_ft, X_test_ft, "FastText Only"))
    
    # Test 2: Hybrid Method (TF-IDF + FastText)
    all_results.extend(evaluate_models(X_train_hybrid, X_test_hybrid, "Hybrid (TF-IDF + FastText)"))

    # =========================================================
    # 5. FINAL REPORT
    # =========================================================
    results_df = pd.DataFrame(all_results)
    
    # Save to CSV
    results_df.to_csv("data/vectorized/final_results.csv", index=False)
    
    print("\n" + "="*80)
    print("FINAL RESULTS (Saved to data/vectorized/final_results.csv)")
    print("="*80)
    print(results_df.to_markdown(index=False))