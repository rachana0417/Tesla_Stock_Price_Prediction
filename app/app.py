import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

st.set_page_config(page_title="Tesla Stock Prediction", layout="centered")

st.title("📈 Tesla Stock Price Prediction")
st.write("LSTM-based Deep Learning Model")

# Load data
df = pd.read_csv("../data/TSLA.csv")
data = df[['Adj Close']]

scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

# Load model
model = load_model("../models/lstm_tesla_model.h5")

# Forecast function
def forecast(model, last_data, days):
    predictions = []
    current = last_data.copy()

    for _ in range(days):
        pred = model.predict(current.reshape(1,60,1))
        predictions.append(pred[0,0])
        current = np.append(current[1:], pred)

    return scaler.inverse_transform(np.array(predictions).reshape(-1,1))

st.subheader("Select Forecast Duration")
days = st.selectbox("Days to Predict", [1, 5, 10])

if st.button("Predict"):
    last_60 = scaled_data[-60:]
    prediction = forecast(model, last_60, days)

    st.success(f"Predicted Prices for next {days} days")
    st.write(prediction.flatten())

    plt.figure(figsize=(8,4))
    plt.plot(prediction, marker='o')
    plt.title("Predicted Closing Prices")
    plt.xlabel("Days")
    plt.ylabel("Price")
    st.pyplot(plt)
