import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
# Load Data
df = pd.read_csv("pubg_data_1000.csv")

# Feature selection
features = ["kd_ratio", "accuracy", "map_type", "match_duration", "win_rate"]
X = pd.get_dummies(df[features])  # one-hot encode map_type
y = df["kills"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Prediction & Evaluation
preds = model.predict(X_test)

# Comparison DataFrame
comparison = pd.DataFrame({
    "Actual": y_test[:10].values,   # showing first 20 for clarity
    "Predicted": preds[:10],
})
comparison["Error"] = abs(comparison["Actual"] - comparison["Predicted"])
print(comparison)

# Mean Absolute Error
print("MAE:", mean_absolute_error(y_test, preds))

# ------------------ Graphs ------------------

# 1. Bar Plot of Actual vs Predicted
plt.figure(figsize=(10,6))
comparison.plot(kind="bar", figsize=(12,6))
plt.title("Actual vs Predicted Kills")
plt.xlabel("Sample Index")
plt.ylabel("Kills")
plt.grid(True)
plt.show()

# 2. Scatter Plot with Line y=x
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=preds)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--")  # ideal line
plt.title("Actual vs Predicted Scatter")
plt.xlabel("Actual Kills")
plt.ylabel("Predicted Kills")
plt.show()

# 3. Error Distribution
plt.figure(figsize=(8,6))
sns.histplot(comparison["Error"], bins=10, kde=True)
plt.title("Error Distribution")
plt.xlabel("Absolute Error")
plt.ylabel("Frequency")
plt.show()
