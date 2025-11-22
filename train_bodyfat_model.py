import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. Load merged dataset
df = pd.read_csv("merged_body_dataset.csv")

# Ensure no negative body fat
df["BodyFat_percent"] = df["BodyFat_percent"].clip(lower=0)

# 2. Features and target
feature_cols = [
    "Gender",       # 1 = male, 0 = female
    "Age",
    "Height_cm",
    "Weight_kg",
    "Neck_cm",
    "Waist_cm",
    "Hip_cm",
]
X = df[feature_cols]
y = df["BodyFat_percent"]

# 3. Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Pipeline: scaling + RandomForest
pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(
            n_estimators=300,
            random_state=42,
        )),
    ]
)

pipe.fit(X_train, y_train)

# 5. Evaluate
y_pred = pipe.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Body Fat Model MAE: {mae:.2f} %")
print(f"R²: {r2:.3f}")

# 6. Save model
joblib.dump(pipe, "bodyfat_model.pkl")
print("Saved model as bodyfat_model.pkl")
