# trainedmodel.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Paths
DATA_PATH = "emails.csv"
OUT_DIR = "ml_model"
OUT_PATH = os.path.join(OUT_DIR, "model.pkl")

os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load CSV
print("Loading", DATA_PATH)
df = pd.read_csv(DATA_PATH, encoding='latin-1', low_memory=False)

# 2. Detect label column 'Prediction' or fallback
label_col = None
if 'Prediction' in df.columns:
    label_col = 'Prediction'
else:
    for c in df.columns[::-1]:
        if df[c].nunique() <= 5 and df[c].dtype in [int, float, object]:
            # heuristic: last small-unique column might be label
            label_col = c
            break

if label_col is None:
    raise SystemExit("Could not detect label column. Ensure 'Prediction' exists.")

print("Using label column:", label_col)

# 3. Select numeric feature columns (all except label)
feature_cols = [c for c in df.columns if c != label_col and 
                (np.issubdtype(df[c].dtype, np.number) or df[c].dtype == 'int64' or df[c].dtype == 'float64')]

if len(feature_cols) == 0:
    raise SystemExit("No numeric feature columns detected. This script expects token-count numeric columns.")

print(f"Found {len(feature_cols)} numeric feature columns (example):", feature_cols[:10])

# 4. Prepare X,y (fill NaN with 0)
X = df[feature_cols].fillna(0).astype(float)
y = df[label_col].astype(int)

# 5. Optional: reduce features if too many (keeps top variance features)
MAX_FEATURES = 1000
if X.shape[1] > MAX_FEATURES:
    print("Selecting top-variance features to speed up training...")
    variances = X.var(axis=0)
    topk = variances.sort_values(ascending=False).head(MAX_FEATURES).index.tolist()
    X = X[topk]
    feature_cols = topk
    print("Selected", len(feature_cols), "features.")

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 7. Train a simple classifier (Logistic Regression or SGD if many features)
print("Training model...")
clf = LogisticRegression(max_iter=1000, solver='liblinear')  # liblinear works well here
clf.fit(X_train, y_train)

# 8. Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print(classification_report(y_test, y_pred))

# 9. Save model + feature list
artifact = {
    'model': clf,
    'feature_columns': feature_cols  # list of column names expected at prediction time
}
joblib.dump(artifact, OUT_PATH)
print("Saved artifact to", OUT_PATH)
print("You can now run the Django app; the view will load ml_model/model.pkl")
