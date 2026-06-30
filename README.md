# 📈 StockCast — LSTM Stock Price Predictor

## Quick Start

1. Place `all_stocks_20060101_to_20180101.csv` in this same folder
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run:
   ```
   streamlit run app.py
   ```
4. Select a stock from the sidebar dropdown and click **Train / Load LSTM Model**
   (first run per stock takes ~20-40 seconds, then it's cached)

## Features

- Dropdown to select any of 31 Dow Jones stocks
- Adjustable forecast horizon (7-60 days)
- LSTM price prediction with RMSE / MAE / MAPE / R² metrics
- Technical analysis tab: Moving Averages (MA20, MA50), RSI, Volume
- Downloadable forecast CSV
- Model performance tab with error distribution and scatter plots

## Deploy on Streamlit Cloud (Free)

1. Push this folder to GitHub (include the CSV or fetch it from a public URL)
2. Go to share.streamlit.io → connect repo → select app.py → Deploy
