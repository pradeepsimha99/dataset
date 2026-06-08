
# MERGED VERSION
# Fixes:
# 1. Dropdown no longer resets dashboard
# 2. Analysis persists using session_state
# 3. MA10 / MA50 visibility improved
# 4. All original analytics retained

import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import time

st.set_page_config(page_title="Stock Market Prediction Dashboard", page_icon="📈", layout="wide")

try:
    model = joblib.load("stock_prediction_model.pkl")
    features = joblib.load("model_features.pkl")
except Exception as e:
    st.error(f"Error Loading Model: {e}")
    st.stop()

def add_features(df):
    df["Date"] = pd.to_datetime(df["Date"])

    df["MA_10"] = df["Adj Close"].rolling(10).mean()
    df["MA_50"] = df["Adj Close"].rolling(50).mean()

    df["Daily_Return"] = df["Adj Close"].pct_change()
    df["Return_5"] = df["Adj Close"].pct_change(5)
    df["Return_10"] = df["Adj Close"].pct_change(10)

    delta = df["Adj Close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Adj Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Adj Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    return df.dropna()

st.title("📈 Stock Market Prediction Dashboard")

st.markdown("Upload any stock CSV file and let the AI model predict whether the stock may move UP or DOWN.")

st.sidebar.header("Controls")

uploaded_file = st.sidebar.file_uploader("Upload Stock CSV", type=["csv"])
predict_button = st.sidebar.button("🚀 Analyze Stock")
reset_button = st.sidebar.button("🔄 Reset Analysis")

if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False

if "stock_df" not in st.session_state:
    st.session_state.stock_df = None

if predict_button and uploaded_file is not None:

    with st.spinner("Analyzing Stock Data..."):
        progress_bar = st.progress(0)

        for i in range(100):
            time.sleep(0.01)
            progress_bar.progress(i + 1)

        df = pd.read_csv(uploaded_file)
        df = add_features(df)
        df = df.sort_values("Date").reset_index(drop=True)

        st.session_state.stock_df = df
        st.session_state.analysis_done = True

        progress_bar.empty()

if reset_button:
    st.session_state.analysis_done = False
    st.session_state.stock_df = None
    st.rerun()

if st.session_state.analysis_done and st.session_state.stock_df is not None:

    df = st.session_state.stock_df

    st.success("Analysis Completed Successfully ✅")

    st.subheader("Dataset Preview")
    st.dataframe(df.tail(10), use_container_width=True)

    st.subheader("📈 Stock Price Analysis")

    period = st.selectbox(
        "Select Chart Period",
        ["6 Months", "1 Year", "3 Years", "5 Years", "All Data"]
    )

    chart_df = df.copy().sort_values("Date")

    if period == "6 Months":
        chart_df = chart_df.tail(126)
    elif period == "1 Year":
        chart_df = chart_df.tail(252)
    elif period == "3 Years":
        chart_df = chart_df.tail(756)
    elif period == "5 Years":
        chart_df = chart_df.tail(1260)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=chart_df["Date"],
        y=chart_df["Adj Close"],
        mode="lines",
        name="Adj Close",
        line=dict(width=3)
    ))

    fig.add_trace(go.Scatter(
        x=chart_df["Date"],
        y=chart_df["MA_10"],
        mode="lines",
        name="MA 10",
        line=dict(color="red", width=4)
    ))

    fig.add_trace(go.Scatter(
        x=chart_df["Date"],
        y=chart_df["MA_50"],
        mode="lines",
        name="MA 50",
        line=dict(color="green", width=2, dash="dash")
    ))

    fig.update_layout(
        title="Price vs MA10 vs MA50",
        height=700,
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Price"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 RSI Indicator")
    st.line_chart(chart_df.set_index("Date")["RSI"])

    st.subheader("📉 MACD Indicator")
    st.line_chart(chart_df.set_index("Date")[["MACD", "MACD_Signal"]])

    latest_row = df.iloc[-1:]
    X = latest_row[features]

    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]
    confidence = round(max(probability) * 100, 2)

    st.subheader("🤖 AI Prediction")

    if prediction == 1:
        st.success(f"Prediction: UP ↑ | Confidence: {confidence}%")
    else:
        st.error(f"Prediction: DOWN ↓ | Confidence: {confidence}%")

    price = round(latest_row["Adj Close"].values[0], 2)
    rsi_value = round(latest_row["RSI"].values[0], 2)
    macd_value = round(latest_row["MACD"].values[0], 2)

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Price", f"${price}")
    c2.metric("RSI", rsi_value)
    c3.metric("MACD", macd_value)

    signal_value = latest_row["MACD_Signal"].values[0]

    st.subheader("🏆 Overall Signal")

    bullish_score = 0
    if prediction == 1:
        bullish_score += 1
    if rsi_value < 70:
        bullish_score += 1
    if macd_value > signal_value:
        bullish_score += 1

    if bullish_score >= 2:
        st.success("🟢 Overall Signal: BULLISH")
    else:
        st.error("🔴 Overall Signal: BEARISH")

    up_prob = round(probability[1] * 100, 2)
    down_prob = round(probability[0] * 100, 2)

    st.subheader("🎯 Prediction Probabilities")
    st.write(f"📈 UP: {up_prob}%")
    st.progress(int(up_prob))

    st.write(f"📉 DOWN: {down_prob}%")
    st.progress(int(down_prob))

    report = f"""
Stock Prediction Report

Prediction: {'UP' if prediction == 1 else 'DOWN'}
Confidence: {confidence}%
Current Price: ${price}
RSI: {rsi_value}
MACD: {macd_value}
"""

    st.download_button(
        "📥 Download Report",
        report,
        file_name="stock_report.txt",
        mime="text/plain"
    )

else:
    st.info("📂 Upload a CSV file and click 'Predict Stock' to start.")
