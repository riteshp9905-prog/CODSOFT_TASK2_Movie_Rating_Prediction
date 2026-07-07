# ==========================================================
# CODSOFT TASK 2
# MOVIE RATING PREDICTION USING MACHINE LEARNING
# ==========================================================

import pandas as pd

print("=" * 70)
print("      MOVIE RATING PREDICTION USING MACHINE LEARNING")
print("=" * 70)

# Load Dataset
df = pd.read_csv("data/movies.csv", encoding="latin1")

print("\n Dataset Loaded Successfully!")

# First 5 Rows
print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

# Last 5 Rows
print("\n========== LAST 5 ROWS ==========\n")
print(df.tail())

# Shape
print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

# Columns
print("\n========== COLUMN NAMES ==========\n")
print(df.columns.tolist())

# Data Types
print("\n========== DATA TYPES ==========\n")
print(df.dtypes)

# Dataset Information
print("\n========== DATASET INFORMATION ==========\n")
df.info()

# Missing Values
print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# Duplicate Rows
print("\n========== DUPLICATE VALUES ==========\n")
print("Duplicate Rows :", df.duplicated().sum())

# Statistical Summary
print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe(include="all"))

print("\n PART 1 COMPLETED SUCCESSFULLY!")

# ==========================================================
# PART 2 : DATA CLEANING & VISUALIZATION
# ==========================================================

import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "=" * 70)
print("        DATA CLEANING & VISUALIZATION")
print("=" * 70)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Remove rows where Rating is missing
df.dropna(subset=["Rating"], inplace=True)

# Fill missing values
df["Genre"] = df["Genre"].fillna("Unknown")
df["Director"] = df["Director"].fillna("Unknown")
df["Actor 1"] = df["Actor 1"].fillna("Unknown")
df["Actor 2"] = df["Actor 2"].fillna("Unknown")
df["Actor 3"] = df["Actor 3"].fillna("Unknown")

# Clean Year
df["Year"] = df["Year"].astype(str).str.extract(r'(\d{4})')
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

# Clean Duration
df["Duration"] = df["Duration"].astype(str).str.replace(" min", "", regex=False)
df["Duration"] = pd.to_numeric(df["Duration"], errors="coerce")

# Clean Votes
df["Votes"] = df["Votes"].astype(str).str.replace(",", "", regex=False)
df["Votes"] = pd.to_numeric(df["Votes"], errors="coerce")

print("\n Data Cleaning Completed Successfully!")

# ===============================
# Visualization 1 - Rating Distribution
# ===============================

plt.figure(figsize=(8,5))
sns.histplot(df["Rating"], bins=20, kde=True)

plt.title("Movie Rating Distribution")
plt.tight_layout()
plt.savefig("images/rating_distribution.png")
plt.close()

# ===============================
# Visualization 2 - Top 10 Genres
# ===============================

plt.figure(figsize=(10,6))

df["Genre"].value_counts().head(10).plot(kind="bar")

plt.title("Top 10 Movie Genres")
plt.tight_layout()
plt.savefig("images/top_genres.png")
plt.close()

print(" Rating Distribution Graph Saved")
print("Top Genres Graph Saved")

print("\n PART 2 COMPLETED SUCCESSFULLY!")

# ==========================================================
# PART 3 : FEATURE ENGINEERING
# ==========================================================

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

print("\n" + "=" * 70)
print("      FEATURE ENGINEERING & TRAIN TEST SPLIT")
print("=" * 70)

# Remove remaining missing values
df.dropna(inplace=True)

# Encode categorical columns
encoder = LabelEncoder()

categorical_columns = [
    "Genre",
    "Director",
    "Actor 1",
    "Actor 2",
    "Actor 3"
]

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col].astype(str))

print("\nLabel Encoding Completed Successfully!")

# Features & Target
X = df.drop(columns=["Name", "Rating"])
print("\nFeature Order:")
print(X.columns.tolist())
y = df["Rating"]

print("\n========== FEATURES ==========")
print("Features Shape :", X.shape)

print("\n========== TARGET ==========")
print("Target Shape :", y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])

print("\n PART 3 COMPLETED SUCCESSFULLY!")

# ==========================================================
# PART 4 : MODEL TRAINING & EVALUATION
# ==========================================================

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import numpy as np

print("\n" + "=" * 70)
print("      MODEL TRAINING & EVALUATION")
print("=" * 70)

# Train Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\n Model Trained Successfully!")

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print(f"MAE  : {mae:.3f}")
print(f"MSE  : {mse:.3f}")
print(f"RMSE : {rmse:.3f}")
print(f"R² Score : {r2:.3f}")

# Save Model
joblib.dump(model, "model/movie_rating_model.pkl")

print("\n Model Saved Successfully!")

# Feature Importance Graph
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10,6))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("images/feature_importance.png")
plt.close()

print(" Feature Importance Graph Saved")

print("\nPART 4 COMPLETED SUCCESSFULLY!")



# ==========================================================
# PART 5 : MOVIE RATING PREDICTION SYSTEM
# ==========================================================



print("\n" + "=" * 70)
print("         MOVIE RATING PREDICTION SYSTEM")
print("=" * 70)

# User Input
year = int(input("\nEnter Movie Release Year : "))
duration = int(input("Enter Duration (minutes) : "))
votes = int(input("Enter Number of Votes : "))

# ==========================
# Genre Selection
# ==========================

genres = [
    "Action",
    "Comedy",
    "Drama",
    "Romance",
    "Thriller",
    "Horror",
    "Crime",
    "Adventure",
    "Family",
    "Animation"
]

print("\nSelect Genre")
for i, g in enumerate(genres, start=1):
    print(f"{i}. {g}")

while True:
    try:
        choice = int(input("\nEnter Choice (1-10): "))

        if 1 <= choice <= len(genres):
            genre = genres[choice - 1]
            break
        else:
            print("❌ Invalid Choice! Please select between 1 and 10.")

    except ValueError:
        print("❌ Please enter a valid number.")
director = input("Enter Director : ")
actor1 = input("Enter Lead Actor : ")
actor2 = input("Enter Second Actor : ")
actor3 = input("Enter Third Actor : ")

# Safe Encoding
def encode_value(column, value):
    value = str(value).strip().lower()

    mapping = {
        str(v).strip().lower(): k
        for k, v in enumerate(df[column].astype(str).unique())
    }

    return mapping.get(value, -1)

genre = encode_value("Genre", genre)
director = encode_value("Director", director)
actor1 = encode_value("Actor 1", actor1)
actor2 = encode_value("Actor 2", actor2)
actor3 = encode_value("Actor 3", actor3)

# IMPORTANT:
# Feature order MUST match X.columns
sample = pd.DataFrame([[

    year,
    duration,
    genre,
    votes,
    director,
    actor1,
    actor2,
    actor3

]], columns=X.columns)

predicted_rating = model.predict(sample)

print("\n" + "=" * 60)
print(f"⭐ Predicted Movie Rating : {predicted_rating[0]:.2f}/10")
print("=" * 60)

print("\n🎉 CODSOFT TASK 2 COMPLETED SUCCESSFULLY!")