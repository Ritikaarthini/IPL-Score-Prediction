import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------------
# Load Dataset
# ----------------------------------

data = pd.read_csv("ipl_data.csv")

print("IPL Dataset")
print(data.head())

# ----------------------------------
# Data Cleaning
# ----------------------------------

print("\nMissing Values:")
print(data.isnull().sum())

data = data.drop_duplicates()

# ----------------------------------
# Features and Target
# ----------------------------------

X = data[['CurrentScore']]
y = data['FinalScore']

# ----------------------------------
# Split Dataset
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ----------------------------------
# Create and Train Model
# ----------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# ----------------------------------
# Predictions
# ----------------------------------

predictions = model.predict(X_test)

# ----------------------------------
# Evaluation
# ----------------------------------

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("Mean Squared Error:", round(mse,2))
print("R2 Score:", round(r2,4))

# ----------------------------------
# Model Equation
# ----------------------------------

print("\nLinear Regression Equation")

print(
    "Final Score =",
    round(model.coef_[0],2),
    "* Current Score +",
    round(model.intercept_,2)
)

# ----------------------------------
# New Prediction
# ----------------------------------

score = pd.DataFrame(
    [[95]],
    columns=['CurrentScore']
)

predicted_score = model.predict(score)

print(
    "\nPredicted Final Score for Current Score 95:",
    round(predicted_score[0], 2)
)

# ----------------------------------
# Graph 1
# Dataset Visualization
# ----------------------------------

plt.figure(figsize=(7,5))

plt.scatter(
    X,
    y,
)

plt.plot(
    X,
    model.predict(X)
)

plt.xlabel("Current Score")
plt.ylabel("Final Score")
plt.title("IPL Score Prediction")

plt.show()


