
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

df = pd.DataFrame({
    "sweetness": [2, 3, 3, 4, 4, 5, 3, 4, 6, 7, 7, 8,
                  8, 9, 6, 7, 5, 6, 7, 8, 8, 9, 7, 6],
    "sourness": [9, 8, 7, 8, 7, 6, 9, 6, 3, 2, 3, 2,
                 1, 1, 4, 3, 4, 3, 2, 3, 2, 1, 4, 2],
    "weight_g": [85, 90, 100, 110, 95, 105, 115, 120,
                 140, 150, 155, 160, 170, 180, 135, 145,
                 170, 190, 200, 210, 220, 230, 195, 185],
    "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8
})

X = df[["sweetness", "sourness", "weight_g"]]
y = df["fruit"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print("Training:", X_train.shape)
print("Testing:", X_test.shape)

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual:", y_test.tolist())
print("Predicted:", y_pred.tolist())
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print(export_text(model, feature_names=["sweetness", "sourness", "weight_g"]))

student = pd.DataFrame({
    "sweetness": [8],
    "sourness": [4],
    "weight_g": [140]
})

print("New student:", model.predict(student)[0])

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/model.joblib")

print("Model saved as model/model.joblib")
