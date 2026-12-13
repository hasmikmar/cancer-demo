"""Train a breast cancer classifier on 10 selected features and save it."""
import json
import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# (dataset column, English label, Armenian label)
FEATURES = [
    ("mean texture",             "Texture Mean",             "Հյուսվածքի Միջին"),
    ("mean area",                "Area Mean",                "Տարածքի Միջին"),
    ("mean concavity",           "Concavity Mean",           "Գոգավորության Միջին"),
    ("area error",               "Area SE",                  "Տարածքի SE"),
    ("concavity error",          "Concavity SE",             "Գոգավորության SE"),
    ("fractal dimension error",  "Fractal Dimension SE",     "Ֆրակտալի չափը SE"),
    ("worst smoothness",         "Smoothness Worst",         "Հարթության վատագույնը"),
    ("worst concavity",          "Concavity Worst",          "Գոգավորության վատագույնը"),
    ("worst symmetry",           "Symmetry Worst",           "Վատագույնը Սիմետրիայի"),
    ("worst fractal dimension",  "Fractal Dimension Worst",  "Ֆրակտալի չափի վատագույնը"),
]

data = load_breast_cancer(as_frame=True)
columns = [f[0] for f in FEATURES]
X = data.data[columns]
y = data.target  # 0 = malignant, 1 = benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train.values, y_train)

pred = model.predict(X_test.values)
acc = accuracy_score(y_test, pred)
print(f"Test accuracy: {acc:.3f}")
print(classification_report(y_test, pred, target_names=data.target_names))

joblib.dump(model, "model.joblib")

meta = {
    "sklearn_version": sklearn.__version__,
    "accuracy": round(float(acc), 4),
    "classes": {"0": "malignant", "1": "benign"},
    "features": [
        {
            "key": f"f{i}",
            "column": col,
            "label_en": en,
            "label_hy": hy,
            "min": round(float(X[col].min()), 4),
            "max": round(float(X[col].max()), 4),
        }
        for i, (col, en, hy) in enumerate(FEATURES)
    ],
}
with open("model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("Saved model.joblib and model_meta.json")
