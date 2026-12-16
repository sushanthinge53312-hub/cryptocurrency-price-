from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, Input, LSTM
from tensorflow.keras.models import Sequential
import yfinance as yf

# Step 1: Download Data (Bitcoin in this case)
data = yf.download("BTC-USD", start="2020-01-01", end=datetime.now())
data.reset_index(inplace=True)

# Step 2: Visualize the Data
plt.figure(figsize=(12, 6))
plt.plot(data["Date"], data["Close"], label="BTC Closing Price")
plt.title("Bitcoin Price Over Time")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()

# Step 3: Preprocess Data (Scale the data)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data["Close"].values.reshape(-1, 1))

# Step 4: Prepare Sequences for LSTM
n_steps = 60  # Number of past days to consider for each prediction
X = []
y = []

for i in range(n_steps, len(scaled_data)):
    X.append(scaled_data[i - n_steps : i, 0])  # Last 60 prices
    y.append(scaled_data[i, 0])  # The next day's price

X = np.array(X)
y = np.array(y)

# Step 5: Reshape X for LSTM input (samples, time steps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Step 7: Build the LSTM Model (Updated with Input layer to avoid Keras warning)
model = Sequential([
    Input(shape=(X_train.shape[1], 1)),
    LSTM(units=50, return_sequences=True),
    LSTM(units=50, return_sequences=False),
    Dense(units=1),
])

# Compile and Step 8: Train the Model
model.compile(optimizer="adam", loss="mean_squared_error")
model.fit(X_train, y_train, epochs=10, batch_size=32)

# Step 9: Predict the Test Set Results
predicted_prices = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# Step 10: Calculate Error Metrics
mse = mean_squared_error(y_test_actual, predicted_prices)
mae = mean_absolute_error(y_test_actual, predicted_prices)

print(f"Mean Squared Error (MSE): {mse}")
print(f"Mean Absolute Error (MAE): {mae}")

# Step 11: Visualize Actual vs Predicted Prices
plt.figure(figsize=(12, 6))
plt.plot(
    data["Date"].iloc[-len(y_test) :],
    y_test_actual,
    label="Actual Price",
    color="blue",
)
plt.plot(
    data["Date"].iloc[-len(y_test) :],
    predicted_prices,
    label="Predicted Price",
    color="red",
)
plt.title("Bitcoin Price Prediction using LSTM")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()

# Step 12: Predict the Next Day's Price
last_60_days = scaled_data[-n_steps:].reshape(1, -1, 1)
next_day_prediction = model.predict(last_60_days)
next_day_prediction = scaler.inverse_transform(next_day_prediction)

print(
    "Predicted Bitcoin price for the next day:"
    f" ${next_day_prediction[0][0]:.2f}"
)
