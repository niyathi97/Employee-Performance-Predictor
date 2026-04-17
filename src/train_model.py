import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv('../data/cleaned_employee_data.csv')

# -----------------------------
# ENCODE CATEGORICAL VARIABLES
# -----------------------------
label_encoders = {}
categorical_cols = ['Gender', 'Department', 'Education']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -----------------------------
# SELECT ONLY REQUIRED FEATURES (IMPORTANT FIX 🔥)
# -----------------------------
selected_features = [
    'Age',
    'Gender',
    'Department',
    'Education',
    'Experience',
    'Salary',
    'Training_Hours',
    'JobSatisfaction'
]

X = df[selected_features]
y = df['Performance_Score']

# -----------------------------
# TRAIN-TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# MODEL
# -----------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train
model.fit(X_train, y_train)

# -----------------------------
# PREDICTION
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# EVALUATION
# -----------------------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse}")
print(f"R2 Score: {r2}")

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, '../models/performance_model.pkl')

print("Model trained and saved successfully!")