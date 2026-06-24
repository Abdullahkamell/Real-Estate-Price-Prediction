import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib

df = pd.read_csv("properties.csv")

X = df.drop("Price", axis=1)
y = df["Price"]

categorical = ["Location", "Property_Type"]
numeric = ["Area", "Bedrooms", "Bathrooms"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numeric)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])

model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model saved successfully")