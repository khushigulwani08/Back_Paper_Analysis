import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load data
df = pd.read_csv("data.csv")

# Cleaning
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Feature Engineering
df["Performance_Index"] = df["Internal_Marks"] + df["Assignment_Score"]

# Features & Target
X = df[["Attendance", "Internal_Marks", "Study_Hours", "Previous_Backlogs", "Assignment_Score"]]
y = df["Result"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# K-Fold Validation
scores = cross_val_score(model, X, y, cv=5)
print("Cross Validation Accuracy:", scores.mean())

# Testing
y_pred = model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save Model
pickle.dump(model, open("model.pkl", "wb"))
print("Model saved successfully!")