# 📈 Stock Price Trend Prediction with LSTM

> A Deep Learning project that predicts future stock prices using historical price patterns — built with Python, TensorFlow/Keras, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.9-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?style=flat-square&logo=keras)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Overview

This project builds a complete end-to-end **deep learning pipeline** for predicting stock closing prices using **LSTM (Long Short-Term Memory)** neural networks — a type of recurrent neural network specifically designed for sequential data like time series.

The dataset covers **12 years (2006–2017)** of daily trading records for **31 Dow Jones companies**, with **AAPL (Apple Inc.)** used as the primary stock for model training and evaluation.

The project covers the full ML lifecycle:

- Exploratory Data Analysis across all 31 stocks
- Time-series preprocessing with sliding windows
- LSTM model training with early stopping
- Evaluation using regression metrics (RMSE, MAE, MAPE, R²)
- 30-day future price forecasting
- Interactive Streamlit web dashboard

---

## 🎯 Objective

Predict the next-day closing price of a stock using the past 60 days of price history, and extend the model to generate multi-day future forecasts.

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| File | `all_stocks_20060101_to_20180101.csv` |
| Total rows | 93,612 |
| Columns | Date, Open, High, Low, Close, Volume, Name |
| Stocks | 31 (Dow Jones components) |
| Date range | January 2006 — December 2017 |
| Primary stock | AAPL — 3,019 trading days |
| Missing values | 55 minor gaps, handled with forward fill |

---

## 🏗️ Project Pipeline

```
Raw Data
    │
    ▼
Phase 1 ── Exploratory Data Analysis
           • Price trends for all 31 stocks
           • AAPL deep dive (OHLCV, returns, volume)
           • Moving averages (MA20, MA50, MA200)
           • Correlation heatmap across 31 stocks
           • Volatility and performance comparison
    │
    ▼
Phase 2 ── Data Preprocessing
           • MinMaxScaler normalization (0 to 1)
           • 60-day sliding window sequences
           • Chronological 80/20 split — NO shuffle
           • 3D reshape for LSTM: [samples, 60, 1]
    │
    ▼
Phase 3 ── LSTM Model Training
           • Stacked LSTM architecture (64 → 64 → 32 → 1)
           • Adam optimizer, MSE loss
           • EarlyStopping + ReduceLROnPlateau callbacks
           • 52,033 trainable parameters
    │
    ▼
Phase 4 ── Evaluation & Forecasting
           • RMSE, MAE, MAPE, R² on test set
           • Predicted vs actual price plots
           • Residual error analysis
           • 30-day recursive future forecast
           • Technical indicator overlay (RSI, MA)
    │
    ▼
Phase 5 ── Streamlit Dashboard
           • Multi-stock selector (all 31 tickers)
           • Live LSTM training with per-stock caching
           • Adjustable forecast horizon (7 to 60 days)
           • Technical analysis charts
```

---

## 🧠 LSTM Architecture

```
Input Layer       →  Shape: (60 timesteps, 1 feature)
LSTM Layer 1      →  64 units, return_sequences=True
Dropout           →  0.2 (prevents overfitting)
LSTM Layer 2      →  64 units, return_sequences=False
Dropout           →  0.2
Dense Layer       →  32 neurons, ReLU activation
Output Layer      →  1 neuron (predicted next-day price)

Total parameters  :  52,033
Optimizer         :  Adam (learning_rate = 0.001)
Loss function     :  Mean Squared Error (MSE)
```

---

## 📈 Model Results (AAPL — Test Set)

| Metric | Value | What it means |
|--------|-------|----------------|
| **RMSE** | $4.83 | Average magnitude of prediction error |
| **MAE** | $3.73 | Predictions off by ~$3.73 on average |
| **MAPE** | 2.95% | Within ~3% of the actual closing price |
| **R²** | 0.9604 | Model explains 96% of price variance |

> Evaluated on the held-out test set: **August 2015 to December 2017 (592 trading days)**
> using a strict chronological split with zero data leakage.

> ⚠️ **Important:** The 30-day forecast is a directional trend signal, not a precise price target. Errors compound with each recursive prediction step.

---

## 🔑 Key Findings

**1. LSTM effectively captures sequential price patterns**
The R² of 0.9604 confirms the model learned meaningful temporal dependencies from 60-day windows of historical data.

**2. Strong performance with only price data**
MAPE of 2.95% was achieved using only closing prices — no news, sentiment, or macro data was used.

**3. Chronological splitting is mandatory**
Shuffling time-series data causes data leakage — the model would "see the future" during training, producing inflated and unrealistic scores.

**4. MinMaxScaler is preferred over StandardScaler for LSTM**
LSTM's sigmoid and tanh activations work best with inputs in the range [0, 1], making MinMaxScaler the correct choice.

**5. Long-horizon forecasts compound error**
Each recursive prediction feeds the model's own prior guess as input. Predictions beyond 5–10 days should be treated as directional signals only.

---

## 🖥️ Streamlit Dashboard (StockCast)

The deployed app has 4 tabs:

| Tab | What it shows |
|-----|---------------|
| 📈 Prediction & Forecast | Stock selector for all 31 tickers, forecast horizon slider (7–60 days), LSTM prediction chart with historical data and future forecast overlay |
| 📊 Technical Analysis | Price with MA20/MA50, Volume bar chart (green = up day, red = down day), RSI with overbought/oversold zones |
| 🔍 Model Performance | RMSE, MAE, MAPE, R² metrics, prediction error distribution, actual vs predicted scatter plot |
| ℹ️ About | Full pipeline summary, architecture explanation, metric descriptions |

**Key feature — Per-stock model caching:**
When you select a stock and train the model, it saves `lstm_model_{TICKER}.keras` and `scaler_{TICKER}.pkl` locally. Switching stocks trains a fresh model for that ticker; switching back loads the cached model instantly without retraining.

---

## 📁 Project Structure

```
stock-price-prediction-lstm/
│
├── Phase1_EDA_StockPrices.ipynb             ← EDA — 7 plots, 31 stocks
├── Phase2_Preprocessing_LSTM.ipynb          ← Scaling, windowing, split — 3 plots
├── Phase3_LSTM_Training.ipynb               ← Model build and training — 4 plots
├── Phase4_Evaluation_Forecast.ipynb         ← Evaluation + forecast — 4 plots
│
├── app.py                                   ← Streamlit dashboard
├── requirements.txt                         ← Python dependencies
│
├── lstm_model.keras                         ← Saved LSTM model (after training)
├── scaler_stock.pkl                         ← Fitted MinMaxScaler
│
├── all_stocks_20060101_to_20180101.csv      ← Dataset
├── StockPrediction_ProjectReport.pdf        ← 2-page project report
└── README.md                                ← This file
```

---

## 🚀 How to Run

**Step 1 — Clone the repo**
```
git clone https://github.com/your-username/stock-price-prediction-lstm.git
cd stock-price-prediction-lstm
```

**Step 2 — Install dependencies**
```
pip install -r requirements.txt
```

**Step 3 — Add the dataset**

Place `all_stocks_20060101_to_20180101.csv` in the project root folder.

**Step 4 — Run the notebooks in order**
```
Phase1_EDA_StockPrices.ipynb
Phase2_Preprocessing_LSTM.ipynb
Phase3_LSTM_Training.ipynb
Phase4_Evaluation_Forecast.ipynb
```

**Step 5 — Launch the dashboard**
```
streamlit run app.py
```

Select any stock from the sidebar dropdown and click **Train / Load LSTM Model**. The first run per stock takes around 20–40 seconds. After that, it loads from cache instantly.

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Select `app.py` as the main file
5. Click **Deploy** — get a public URL like `https://your-name-stockcast.streamlit.app`

---

## 📊 All Visualizations Generated

| Phase | Chart | Description |
|-------|-------|-------------|
| EDA | All-stocks price grid | Closing price history for all 31 stocks, 2008 crisis marked |
| EDA | AAPL OHLCV analysis | 5-panel deep dive — price, volume, yearly box plot |
| EDA | Daily returns | Distribution histogram, timeline bar chart, cumulative return |
| EDA | Moving averages | MA20, MA50, MA200 — full period and 2015–2017 zoomed |
| EDA | Correlation heatmap | 31×31 stock price correlation matrix |
| EDA | Performance comparison | Total return rebased to 100 and bar chart |
| EDA | Volatility analysis | Rolling 30-day and annualised volatility per stock |
| Preprocessing | MinMax scaling | Original price vs scaled (0–1) side by side |
| Preprocessing | Train/test split | Blue training period vs red test period clearly marked |
| Preprocessing | Technical indicators | Close + MA20/MA50 + Volume + RSI combined |
| Training | LSTM architecture | Layer-by-layer model diagram with shapes |
| Training | Loss curves | Training vs validation loss + learning rate schedule |
| Training | Predictions vs actual | Full history and zoomed test period comparison |
| Training | Error analysis | Error over time, distribution, actual vs predicted scatter |
| Evaluation | 30-day forecast | Future price projection with ±5% confidence band |
| Evaluation | Indicators overlay | Predictions combined with MA20/MA50 and RSI |

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.9 |
| Deep Learning | TensorFlow 2.15, Keras |
| Data | Pandas, NumPy |
| Preprocessing | Scikit-learn (MinMaxScaler) |
| Evaluation | Scikit-learn (MSE, MAE), custom MAPE |
| Visualization | Matplotlib, Seaborn |
| Deployment | Streamlit |
| Model saving | Keras `.keras` format, Joblib |

---

## 💡 Why These Design Choices?

**Why LSTM over a simple neural network?**
Standard neural networks treat each input independently. LSTM maintains a memory state across 60 time steps using forget, input, and output gates — allowing it to learn that "the price 3 weeks ago matters for predicting today."

**Why MinMaxScaler and not StandardScaler?**
LSTM's internal sigmoid and tanh activations work best with data in [0, 1]. StandardScaler produces values centered around 0 with an unbounded range, which does not align with these activation functions.

**Why no shuffle in the train-test split?**
Stock prices are causal — today depends on yesterday. If you shuffle, day 1000 could be in training while day 999 is in test. The model would have already seen "the future" during training, producing inflated scores that would fail in real deployment.

**Why a 60-day lookback window?**
60 trading days is approximately 3 months — enough to capture medium-term trends and seasonal patterns while keeping the model computationally efficient.

**Why recursive forecasting for multi-day predictions?**
Since the model only predicts one day ahead, future predictions are generated by feeding each output back as the next input. This is the standard approach, but it means prediction error accumulates — which is why long forecasts are directional rather than precise.

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgements

- Dataset: Historical Dow Jones stock price data (2006–2017)
- LSTM time-series forecasting methodology based on standard deep learning best practices

---
