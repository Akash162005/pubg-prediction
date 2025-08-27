import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# Load Data
df = pd.read_csv("pubg_data_1000.csv")

# Define features and target
features = ["kd_ratio", "accuracy", "match_duration", "win_rate"]  # exclude map_type
target = "kills"

# Store results
map_results = {}

# Loop through each map type
for map_name in df["map_type"].unique():
    print(f"\n--- Map Type: {map_name} ---")
    
    # Filter dataset by map
    map_df = df[df["map_type"] == map_name]
    
    X = map_df[features]
    y = map_df[target]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Prediction
    preds = model.predict(X_test)
    
    # Save MAE
    mae = mean_absolute_error(y_test, preds)
    map_results[map_name] = mae
    
    # Show sample comparison
    comparison = pd.DataFrame({
        "Actual": y_test[:10].values,
        "Predicted": preds[:10]
    })
    comparison["Error"] = abs(comparison["Actual"] - comparison["Predicted"])
    print(comparison)
    print("MAE:", mae)
    
    # Scatter Plot (your code added here)
    plt.figure(figsize=(8,6))
    sns.scatterplot(x=y_test, y=preds)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--")  # ideal line
    plt.title(f"Actual vs Predicted Kills ({map_name})")
    plt.xlabel("Actual Kills")
    plt.ylabel("Predicted Kills")
    plt.show()
    
    # bar graph
    plt.figure(figsize=(10,6))
    comparison.plot(kind="bar", figsize=(12,6))
    plt.title(f"Actual vs Predicted Kills ({map_name})")
    plt.xlabel("Sample Index")
    plt.ylabel("Kills")
    plt.grid(True)
    plt.show()

# ====== Final Summary Bar Graph ======
plt.figure(figsize=(8,6))
sns.barplot(x=list(map_results.keys()), y=list(map_results.values()))
plt.title("Model Performance by Map (MAE)")
plt.xlabel("Map Type")
plt.ylabel("Mean Absolute Error (Lower is Better)")
plt.show()
