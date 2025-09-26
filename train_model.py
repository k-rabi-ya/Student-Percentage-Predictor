import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor

# Load dataset
try:
    df = pd.read_csv('data/student-mat.csv', sep=';')  # UCI dataset uses semicolon
except FileNotFoundError:
    print("❌ Error: 'data/student-mat.csv' not found. Download from https://archive.ics.uci.edu/ml/datasets/Student+Performance")
    exit(1)

# Check required columns
required_columns = ['sex', 'studytime', 'failures', 'absences', 'G1', 'G2', 'G3']
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print(f"❌ Error: Missing columns: {missing_columns}")
    print(f"Available columns: {df.columns.tolist()}")
    print("Ensure 'student-mat.csv' has the required columns. If 'sex' is named differently (e.g., 'gender'), update the code.")
    exit(1)

# Preprocess
df['sex'] = df['sex'].map({'M': 0, 'F': 1})
X = df[['sex', 'studytime', 'failures', 'absences', 'G1', 'G2']]
y = df['G3']

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as model.pkl")