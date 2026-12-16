import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import streamlit as st
st.title("Bitcoin Price Prediction")

def main():
    # 1. Fetch historical Bitcoin data
    print("Downloading historical BTC-USD data...")
    data = yf.download("BTC-USD", start="2020-01-01")
    
    # Handle MultiIndex columns if returned by newer versions of yfinance
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Plot historical closing prices
    plt.figure(figsize=(12, 6))
    plt.plot(data.index, data["Close"], label="BTC Close Price")
    plt.title("Bitcoin (BTC-USD) Historical Closing Price")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(plt)

    # 2. Feature Engineering: Moving Averages
    data["MA7"] = data["Close"].rolling(window=7).mean()
    data["MA30"] = data["Close"].rolling(window=30).mean()
    data.dropna(inplace=True)

    # 3. Time-Series Windowing & Preprocessing
    n_steps = 60
    features = data[["MA7", "MA30"]].values
    target = data["Close"].values

    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(features[i - n_steps : i])
        y.append(target[i])

    X = np.array(X)
    y = np.array(y)

    # Flatten 3D input (samples, n_steps, num_features) to 2D for Linear Regression
    n_samples, _, n_features = X.shape
    X_reshaped = X.reshape(n_samples, n_steps * n_features)

    # Chronological Train-Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_reshaped, y, test_size=0.2, shuffle=False
    )

    # 4. Model Training & Evaluation
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    st.write(f"Mean Squared Error (MSE): {mse:.2f}")
    st.write(f"Mean Absolute Error (MAE): ${mae:.2f}")

    # Plot Actual vs Predicted Prices on Test Set
    test_dates = data.index[n_steps + len(X_train) :]
    plt.figure(figsize=(12, 6))
    plt.plot(test_dates, y_test, label="Actual Price", color="blue")
    plt.plot(test_dates, y_pred, label="Predicted Price", color="red", linestyle="--")
    plt.title("Bitcoin Price Prediction (Linear Regression)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
