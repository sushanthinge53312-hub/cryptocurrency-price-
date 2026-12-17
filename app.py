import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

WINDOW = 30
st.set_page_config(page_title="Cryptocurrency Price Predictor", layout="wide")


@st.cache_data(ttl=3600)
def load(coin, start):
    df = yf.download(coin, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    # keep completed days only (today's candle is still moving)
    return df[df.index.date < pd.Timestamp.now(tz="UTC").date()]


def features(df):
    c = df["Close"]
    d = c.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = -d.clip(upper=0).rolling(14).mean()
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    return pd.DataFrame({
        "return": c.pct_change(),
        "sma": c / c.rolling(20).mean() - 1,
        "ema": c / c.ewm(span=20).mean() - 1,
        "rsi": gain / (gain + loss),
        "macd": macd / c,
        "volume": np.log1p(df["Volume"]).diff(),
    }).replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_resource(ttl=3600, show_spinner="Training three models...")
def train(coin, start):
    df = load(coin, start)
    X = features(df)
    close = df["Close"].reindex(X.index)
    y = (close.shift(-1) / close - 1).iloc[:-1]   # next-day return
    n = len(y)
    a, b = int(n * 0.70), int(n * 0.85)           # train / validation / test
    xs = StandardScaler().fit(X.iloc[:a])
    Z = xs.transform(X)
    scale = y.iloc[:a].std()
    seq = np.array([Z[i - WINDOW + 1:i + 1] for i in range(WINDOW - 1, len(Z))])
    s = WINDOW - 1                                # first row with a full window

    keras.utils.set_random_seed(42)
    lin = LinearRegression().fit(Z[s:a], y.iloc[s:a])
    rf = RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)
    rf.fit(Z[s:a], y.iloc[s:a])
    net = keras.Sequential([
        keras.layers.Input((WINDOW, X.shape[1])),
        keras.layers.LSTM(50, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(50),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1),
    ])
    net.compile(optimizer="adam", loss="mse")
    stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    net.fit(seq[:a - s], y.iloc[s:a] / scale,
            validation_data=(seq[a - s:b - s], y.iloc[a:b] / scale),
            epochs=50, batch_size=64, callbacks=[stop], verbose=0)

    preds = {   # predicted returns for rows s..end
        "LSTM": net.predict(seq, verbose=0).ravel() * scale,
        "Random Forest": rf.predict(Z[s:]),
        "Linear Regression": lin.predict(Z[s:]),
        "Naive (no change)": np.zeros(len(Z) - s),
    }
    return close, y, preds, a - s, b - s, s


st.title("Crypto Price Predictor")
with st.sidebar:
    coin = st.selectbox("Coin", ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "LTC-USD"])
    start = str(st.date_input("Data from", pd.Timestamp("2018-01-01")))
    model = st.selectbox("Model", ["LSTM", "Random Forest", "Linear Regression"])
    fee = st.slider("Trading fee (%)", 0.0, 1.0, 0.1, 0.05) / 100

if len(load(coin, start)) < 400:
    st.error("Not enough data. Choose an earlier start date, or try again in a few minutes.")
    st.stop()

close, y, preds, a, b, s = train(coin, start)
price = close.iloc[s:]
actual_ret = y.iloc[s:].values
base = price.iloc[:-1].values
actual = base * (1 + actual_ret)
dates = price.index[1:]

rows = []
for name, p in preds.items():
    pr, ar = p[:-1][b:], actual_ret[b:]
    est, act = base[b:] * (1 + pr), actual[b:]
    rows.append({
        "Model": name,
        "MAE": mean_absolute_error(act, est),
        "RMSE": np.sqrt(mean_squared_error(act, est)),
        "R² (price)": r2_score(act, est),
        "Up/down accuracy %": np.nan if name.startswith("Naive") else 100 * np.mean((pr > 0) == (ar > 0)),
    })

p = preds[model]
# 80% range from validation-period errors
lo, hi = np.quantile(actual_ret[a:b] - p[:-1][a:b], [0.1, 0.9])
last, nxt = price.iloc[-1], price.iloc[-1] * (1 + p[-1])
c1, c2, c3 = st.columns(3)
c1.metric(f"Last close ({price.index[-1]:%d %b %Y})", f"${last:,.2f}")
c2.metric("Next-day forecast", f"${nxt:,.2f}", f"{p[-1]:+.2%}")
c3.metric("80% likely range", f"${last * (1 + p[-1] + lo):,.0f} to ${last * (1 + p[-1] + hi):,.0f}")

st.subheader("Actual vs predicted (test period)")
est = base[b:] * (1 + p[:-1][b:])
fig = go.Figure()
fig.add_scatter(x=dates[b:], y=actual[b:], name="Actual")
fig.add_scatter(x=dates[b:], y=est, name="Predicted")
st.plotly_chart(fig)

st.subheader("Model comparison")
table = pd.DataFrame(rows).set_index("Model").round(3)
st.dataframe(table)
st.caption("A model is useful only if it beats the naive row.")

st.subheader("Backtest (test period)")
hold = (p[:-1][b:] > 0).astype(float)          # hold the coin if a rise is predicted
trades = np.abs(np.diff(hold, prepend=0))
strategy = np.cumprod((1 + hold * actual_ret[b:]) * (1 - fee * trades))
market = np.cumprod(1 + actual_ret[b:]) * (1 - fee)
bt = go.Figure()
bt.add_scatter(x=dates[b:], y=strategy * 100, name="Model strategy")
bt.add_scatter(x=dates[b:], y=market * 100, name="Buy and hold")
bt.update_layout(yaxis_title="Value of $100")
st.plotly_chart(bt)

out = pd.DataFrame({"date": dates[b:], "actual": actual[b:], "predicted": est})
st.download_button("Download predictions (CSV)", out.to_csv(index=False), f"{coin}_{model}.csv")
st.warning("Estimates for study purposes only. Not financial advice.")
