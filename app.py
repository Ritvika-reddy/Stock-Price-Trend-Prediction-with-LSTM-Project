"""
╔══════════════════════════════════════════════════════════════╗
║   Stock Price Trend Prediction — Streamlit Dashboard          ║
║   LSTM Deep Learning Model                                    ║
╚══════════════════════════════════════════════════════════════╝

Run:   streamlit run app.py
Needs: all_stocks_20060101_to_20180101.csv in the same folder
       (model auto-trains per stock on first selection, then caches)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

st.set_page_config(
    page_title="StockCast | LSTM Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
  html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

  .header-band {
      background: linear-gradient(135deg, #0d1b2a, #1b263b, #0d1b2a);
      border-radius: 12px;
      padding: 2rem 2.5rem;
      margin-bottom: 1.5rem;
      border-left: 4px solid #2980b9;
  }
  .header-band h1 {
      font-family: 'IBM Plex Mono', monospace;
      color: #ffffff;
      font-size: 2rem;
      font-weight: 600;
      margin: 0 0 0.3rem;
  }
  .header-band p { color: #8892a4; margin: 0; font-size: 0.9rem; }
  .header-band .badge {
      display: inline-block;
      background: rgba(41,128,185,0.15);
      border: 1px solid rgba(41,128,185,0.4);
      color: #5dade2;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.7rem;
      padding: 2px 8px;
      border-radius: 4px;
      margin-right: 6px;
  }

  .metric-card {
      background: #0d1b2a;
      border: 1px solid #1e2a3a;
      border-radius: 10px;
      padding: 1rem 1.2rem;
      text-align: center;
  }
  .metric-card .val {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 1.5rem;
      font-weight: 600;
      color: #ffffff;
      line-height: 1;
  }
  .metric-card .lbl {
      font-size: 0.72rem;
      color: #8892a4;
      margin-top: 4px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
  }
  .metric-card.up .val { color: #2ecc71; }
  .metric-card.down .val { color: #e74c3c; }

  .section-title {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.75rem;
      color: #8892a4;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      border-bottom: 1px solid #1e2a3a;
      padding-bottom: 6px;
      margin-bottom: 1rem;
  }

  [data-testid="stSidebar"] { background: #0a0f18 !important; }
  [data-testid="stSidebar"] label { color: #b0b8c4 !important; font-size: 0.82rem !important; }

  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

STOCKS = ['AABA','AAPL','AMZN','AXP','BA','CAT','CSCO','CVX','DIS','GE','GOOGL',
          'GS','HD','IBM','INTC','JNJ','JPM','KO','MCD','MMM','MRK','MSFT','NKE',
          'PFE','PG','TRV','UNH','UTX','VZ','WMT','XOM']

SEQ_LEN = 60


@st.cache_data(show_spinner=False)
def load_data():
    if not os.path.exists("all_stocks_20060101_to_20180101.csv"):
        return None
    df = pd.read_csv("all_stocks_20060101_to_20180101.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Name", "Date"]).reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def get_stock_data(df, ticker):
    stock = df[df["Name"] == ticker].sort_values("Date").ffill().reset_index(drop=True)
    stock["MA20"] = stock["Close"].rolling(20).mean()
    stock["MA50"] = stock["Close"].rolling(50).mean()
    delta = stock["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = delta.clip(upper=0).abs().rolling(14).mean()
    stock["RSI"] = 100 - (100 / (1 + gain / loss))
    return stock


@st.cache_resource(show_spinner=False)
def train_lstm(ticker, close_prices):
    from sklearn.preprocessing import MinMaxScaler
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    import joblib

    tf.random.set_seed(42)
    np.random.seed(42)

    model_path  = f"lstm_model_{ticker}.keras"
    scaler_path = f"scaler_{ticker}.pkl"

    close = close_prices.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close)

    X, y = [], []
    for i in range(SEQ_LEN, len(scaled)):
        X.append(scaled[i - SEQ_LEN:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    split = int(len(X) * 0.80)
    X_train = X[:split].reshape(-1, SEQ_LEN, 1)
    X_test  = X[split:].reshape(-1, SEQ_LEN, 1)
    y_train = y[:split]
    y_test  = y[split:]

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model  = load_model(model_path)
        scaler = joblib.load(scaler_path)
    else:
        model = Sequential([
            Input(shape=(SEQ_LEN, 1)),
            LSTM(64, return_sequences=True), Dropout(0.2),
            LSTM(64, return_sequences=False), Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1)
        ])
        model.compile(optimizer=Adam(0.001), loss="mean_squared_error", metrics=["mae"])
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0)
        ]
        model.fit(X_train, y_train, epochs=20, batch_size=32,
                  validation_split=0.1, callbacks=callbacks, verbose=0)
        model.save(model_path)
        joblib.dump(scaler, scaler_path)

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred   = scaler.inverse_transform(y_pred_scaled).flatten()
    y_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    from sklearn.metrics import mean_squared_error, mean_absolute_error
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    mae  = mean_absolute_error(y_actual, y_pred)
    mape = np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100
    r2   = 1 - np.sum((y_actual - y_pred)**2) / np.sum((y_actual - y_actual.mean())**2)

    return {
        "model": model, "scaler": scaler, "scaled": scaled,
        "y_pred": y_pred, "y_actual": y_actual,
        "split": split, "rmse": rmse, "mae": mae, "mape": mape, "r2": r2
    }


def forecast_future(model, scaler, scaled, days=30):
    last_window = scaled[-SEQ_LEN:].reshape(1, SEQ_LEN, 1)
    preds_scaled = []
    current = last_window.copy()
    for _ in range(days):
        next_pred = model.predict(current, verbose=0)[0, 0]
        preds_scaled.append(next_pred)
        current = np.append(current[:, 1:, :], [[[next_pred]]], axis=1)
    return scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()


st.markdown("""
<div class="header-band">
  <div style="margin-bottom:10px;">
    <span class="badge">LSTM</span>
    <span class="badge">TensorFlow / Keras</span>
    <span class="badge">31 Stocks</span>
  </div>
  <h1>📈 StockCast</h1>
  <p>Deep learning stock price prediction · 12 years of historical data (2006–2017) · 31 Dow Jones stocks</p>
</div>
""", unsafe_allow_html=True)

df = load_data()
if df is None:
    st.error("⚠️ Dataset not found. Place `all_stocks_20060101_to_20180101.csv` in the same folder as `app.py`.")
    st.stop()

with st.sidebar:
    st.markdown("### 📊 Stock Selection")
    ticker = st.selectbox("Choose a stock", STOCKS, index=STOCKS.index("AAPL"))

    stock_data = get_stock_data(df, ticker)

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    forecast_days = st.slider("Forecast horizon (days)", 7, 60, 30, step=1)
    show_ma   = st.checkbox("Show Moving Averages", value=True)
    show_rsi  = st.checkbox("Show RSI indicator", value=True)

    st.markdown("---")
    st.markdown("### 📅 Stock Info")
    st.markdown(f"**Ticker:** `{ticker}`")
    st.markdown(f"**Data range:** {stock_data['Date'].min().date()} → {stock_data['Date'].max().date()}")
    st.markdown(f"**Trading days:** {len(stock_data):,}")
    st.markdown(f"**Last price:** ${stock_data['Close'].iloc[-1]:.2f}")

    train_btn = st.button("🚀 Train / Load LSTM Model", use_container_width=True, type="primary")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Prediction & Forecast", "📊 Technical Analysis",
                                    "🔍 Model Performance", "ℹ️ About"])

if "results" not in st.session_state:
    st.session_state.results = {}

with tab1:
    if train_btn or ticker in st.session_state.results:
        if train_btn:
            with st.spinner(f"Training LSTM on {ticker}... this takes ~20-40 seconds"):
                results = train_lstm(ticker, stock_data["Close"].values)
                st.session_state.results[ticker] = results
        results = st.session_state.results.get(ticker)

        if results:
            future_preds = forecast_future(results["model"], results["scaler"],
                                            results["scaled"], days=forecast_days)
            last_price = stock_data["Close"].iloc[-1]
            forecast_change = (future_preds[-1] / last_price - 1) * 100
            trend_up = forecast_change >= 0

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.markdown(f'<div class="metric-card"><div class="val">${last_price:.2f}</div><div class="lbl">Last Close Price</div></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="metric-card"><div class="val">${results["rmse"]:.2f}</div><div class="lbl">RMSE</div></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="metric-card"><div class="val">{results["mape"]:.2f}%</div><div class="lbl">MAPE</div></div>', unsafe_allow_html=True)
            m4.markdown(f'<div class="metric-card"><div class="val">{results["r2"]:.4f}</div><div class="lbl">R² Score</div></div>', unsafe_allow_html=True)
            trend_class = "up" if trend_up else "down"
            arrow = "▲" if trend_up else "▼"
            m5.markdown(f'<div class="metric-card {trend_class}"><div class="val">{arrow} {forecast_change:+.2f}%</div><div class="lbl">{forecast_days}-Day Forecast</div></div>', unsafe_allow_html=True)

            st.markdown("---")

            train_end_idx = len(stock_data) - len(results["y_actual"])
            test_dates    = stock_data["Date"].iloc[train_end_idx:train_end_idx+len(results["y_actual"])].values
            last_date     = stock_data["Date"].iloc[-1]
            future_dates  = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                           periods=forecast_days, freq="B")

            fig, ax = plt.subplots(figsize=(14, 6), facecolor="#0d1b2a")
            ax.set_facecolor("#0d1b2a")

            recent = stock_data[stock_data["Date"] >= (last_date - pd.Timedelta(days=540))]
            ax.plot(recent["Date"], recent["Close"], color="#bdc3c7", linewidth=1, alpha=0.6, label="Historical Close")
            ax.plot(test_dates, results["y_actual"], color="#3498db", linewidth=1.8, label="Actual (Test)")
            ax.plot(test_dates, results["y_pred"], color="#e74c3c", linewidth=1.5, linestyle="--", label="LSTM Predicted")
            ax.plot(future_dates, future_preds, color="#2ecc71", linewidth=2, linestyle="--",
                    marker="o", markersize=3, label=f"{forecast_days}-Day Forecast")
            ax.fill_between(future_dates, future_preds*0.95, future_preds*1.05,
                            alpha=0.15, color="#2ecc71")
            ax.axvline(last_date, color="white", linewidth=1, linestyle=":", alpha=0.5)

            ax.set_title(f"{ticker} — LSTM Price Prediction & {forecast_days}-Day Forecast",
                        color="white", fontsize=13, fontweight="bold", pad=10)
            ax.set_ylabel("Price ($)", color="#8892a4")
            ax.tick_params(colors="#8892a4")
            for spine in ax.spines.values():
                spine.set_color("#1e2a3a")
            ax.legend(facecolor="#0d1b2a", labelcolor="#cbd5e1", framealpha=0.6, fontsize=9)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x:.0f}"))
            fig.patch.set_facecolor("#0d1b2a")
            st.pyplot(fig, use_container_width=True)
            plt.close()

            st.caption(f"⚠️ Forecasts beyond a few days compound prediction error — treat the "
                      f"{forecast_days}-day projection as a directional signal, not a precise price target.")

            with st.expander("📋 View detailed forecast table"):
                forecast_df = pd.DataFrame({
                    "Date": future_dates.date,
                    "Predicted Price": future_preds.round(2),
                    "Change from Last Close": (future_preds / last_price - 1) * 100
                })
                forecast_df["Change from Last Close"] = forecast_df["Change from Last Close"].round(2).astype(str) + "%"
                st.dataframe(forecast_df, use_container_width=True, height=300)

                csv_out = forecast_df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download forecast CSV", csv_out,
                                   f"{ticker}_forecast.csv", "text/csv")
    else:
        st.info(f"👈 Click **Train / Load LSTM Model** in the sidebar to generate predictions for **{ticker}**.")
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**🤖 LSTM Model**")
            st.caption("2-layer stacked LSTM with dropout, trained on 60-day sliding windows.")
        with c2:
            st.markdown("**📅 Forecast Horizon**")
            st.caption("Adjust the slider in the sidebar — predict 7 to 60 days into the future.")
        with c3:
            st.markdown("**⚡ Cached Models**")
            st.caption("Each stock's model is trained once and cached for instant reuse.")


with tab2:
    st.markdown('<p class="section-title">Technical Indicators</p>', unsafe_allow_html=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True, facecolor="#0d1b2a")
    plot_data = stock_data[stock_data["Date"] >= (stock_data["Date"].max() - pd.Timedelta(days=730))]

    for ax in axes:
        ax.set_facecolor("#0d1b2a")
        ax.tick_params(colors="#8892a4")
        for spine in ax.spines.values():
            spine.set_color("#1e2a3a")

    axes[0].plot(plot_data["Date"], plot_data["Close"], color="#bdc3c7", linewidth=1, label="Close")
    if show_ma:
        axes[0].plot(plot_data["Date"], plot_data["MA20"], color="#f39c12", linewidth=1.2, label="MA20")
        axes[0].plot(plot_data["Date"], plot_data["MA50"], color="#3498db", linewidth=1.2, label="MA50")
    axes[0].set_title(f"{ticker} — Price & Moving Averages", color="white", fontweight="bold")
    axes[0].set_ylabel("Price ($)", color="#8892a4")
    axes[0].legend(facecolor="#0d1b2a", labelcolor="#cbd5e1", fontsize=8)

    colors_v = ["#2ecc71" if c >= o else "#e74c3c"
                for c, o in zip(plot_data["Close"], plot_data["Open"])]
    axes[1].bar(plot_data["Date"], plot_data["Volume"]/1e6, color=colors_v, alpha=0.7, width=1)
    axes[1].set_title(f"{ticker} — Volume", color="white", fontweight="bold")
    axes[1].set_ylabel("Volume (M)", color="#8892a4")

    if show_rsi:
        axes[2].plot(plot_data["Date"], plot_data["RSI"], color="#9b59b6", linewidth=1)
        axes[2].axhline(70, color="#e74c3c", linewidth=1, linestyle="--", label="Overbought")
        axes[2].axhline(30, color="#2ecc71", linewidth=1, linestyle="--", label="Oversold")
        axes[2].fill_between(plot_data["Date"], plot_data["RSI"], 70,
                             where=(plot_data["RSI"]>=70), alpha=0.2, color="#e74c3c")
        axes[2].fill_between(plot_data["Date"], plot_data["RSI"], 30,
                             where=(plot_data["RSI"]<=30), alpha=0.2, color="#2ecc71")
        axes[2].set_ylim(0, 100)
        axes[2].legend(facecolor="#0d1b2a", labelcolor="#cbd5e1", fontsize=8)
    axes[2].set_title(f"{ticker} — RSI (14-day)", color="white", fontweight="bold")
    axes[2].set_ylabel("RSI", color="#8892a4")

    fig.patch.set_facecolor("#0d1b2a")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    current_rsi = stock_data["RSI"].iloc[-1]
    rsi_signal = "Overbought 🔴" if current_rsi >= 70 else "Oversold 🟢" if current_rsi <= 30 else "Neutral ⚪"
    c1.metric("Current Price", f"${stock_data['Close'].iloc[-1]:.2f}")
    c2.metric("MA20", f"${stock_data['MA20'].iloc[-1]:.2f}")
    c3.metric("MA50", f"${stock_data['MA50'].iloc[-1]:.2f}")
    c4.metric("RSI", f"{current_rsi:.1f}", rsi_signal)


with tab3:
    st.markdown('<p class="section-title">Model Performance Details</p>', unsafe_allow_html=True)

    if ticker in st.session_state.results:
        results = st.session_state.results[ticker]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RMSE", f"${results['rmse']:.4f}")
        m2.metric("MAE",  f"${results['mae']:.4f}")
        m3.metric("MAPE", f"{results['mape']:.4f}%")
        m4.metric("R² Score", f"{results['r2']:.4f}")

        st.markdown("---")

        errors = results["y_pred"] - results["y_actual"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor="#0d1b2a")

        axes[0].hist(errors, bins=40, color="#3498db", alpha=0.8, edgecolor="#0d1b2a")
        axes[0].axvline(0, color="white", linewidth=1, linestyle="--")
        axes[0].set_facecolor("#0d1b2a")
        axes[0].set_title("Prediction Error Distribution", color="white", fontweight="bold")
        axes[0].set_xlabel("Error ($)", color="#8892a4")
        axes[0].tick_params(colors="#8892a4")

        axes[1].scatter(results["y_actual"], results["y_pred"], alpha=0.4, color="#3498db", s=10)
        perfect = np.linspace(results["y_actual"].min(), results["y_actual"].max(), 50)
        axes[1].plot(perfect, perfect, color="#e74c3c", linewidth=2, linestyle="--")
        axes[1].set_facecolor("#0d1b2a")
        axes[1].set_title("Actual vs Predicted", color="white", fontweight="bold")
        axes[1].set_xlabel("Actual ($)", color="#8892a4")
        axes[1].set_ylabel("Predicted ($)", color="#8892a4")
        axes[1].tick_params(colors="#8892a4")
        for ax in axes:
            for spine in ax.spines.values():
                spine.set_color("#1e2a3a")

        fig.patch.set_facecolor("#0d1b2a")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
    else:
        st.info(f"Train the model for **{ticker}** first (Prediction tab) to see performance metrics here.")


with tab4:
    st.markdown('<p class="section-title">Project Overview</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Project:** Stock Price Trend Prediction with LSTM
**Objective:** Predict future stock prices using historical trends
**Dataset:** 31 Dow Jones stocks, 2006–2017 (93,612 rows)

---
**Pipeline:**
1. **EDA** — Price trends, returns, correlation, volatility across 31 stocks
2. **Preprocessing** — MinMaxScaler, 60-day sliding windows, chronological split
3. **LSTM Training** — 2-layer stacked LSTM with dropout
4. **Evaluation** — RMSE, MAE, MAPE, R², 30-day forecasting
5. **Deployment** — This Streamlit dashboard

---
**Tools:** `Python` · `TensorFlow/Keras` · `Pandas` · `Scikit-learn` · `Streamlit` · `Matplotlib`
        """)
    with c2:
        st.markdown("""
**Model:** Stacked LSTM (64 → 64 → 32 → 1)
**Input:** 60-day historical closing prices
**Output:** Next-day price prediction

| Metric | Typical Result (AAPL) |
|--------|----------------------|
| RMSE | ~$4-5 |
| MAE | ~$3-4 |
| MAPE | ~2-3% |
| R² | ~0.96 |

---
**Why LSTM?**
LSTM networks maintain memory across time steps, making them ideal
for sequential data like stock prices where past patterns inform
future movements.

**Why MinMaxScaler?**
LSTM's internal activations (tanh/sigmoid) work best with inputs
scaled between 0 and 1.
        """)

    st.markdown("---")
    st.markdown("""
<p style="color:#8892a4;font-size:0.8rem;text-align:center;">
  Stock Price Trend Prediction with LSTM · Deep Learning Project ·
  <span style="font-family:'IBM Plex Mono',monospace;">31 stocks · 2006-2017</span>
</p>
""", unsafe_allow_html=True)
