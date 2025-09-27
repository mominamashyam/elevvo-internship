
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.title("📈 Sales Forecasting (SARIMAX quick-start)")
st.write("Upload a CSV with **date** and **value** columns. We'll fit a small SARIMAX and forecast.")

f = st.file_uploader("Upload CSV", type=["csv"])
horizon = st.slider("Forecast horizon (periods)", 7, 365, 30, step=1)
date_col = st.text_input("Date column name", value="date")
value_col = st.text_input("Value column name", value="sales")

if f is not None:
    df = pd.read_csv(f)
    if date_col not in df.columns or value_col not in df.columns:
        st.error("Columns not found. Please adjust the names above.")
    else:
        ts = df[[date_col, value_col]].dropna().copy()
        ts[date_col] = pd.to_datetime(ts[date_col])
        ts = ts.set_index(date_col).asfreq(pd.infer_freq(ts.index) or "D")
        ts[value_col] = ts[value_col].interpolate()

        st.subheader("Preview")
        st.dataframe(ts.head(20))

        order = (1,1,1)
        seasonal_order = (1,1,1,7)
        try:
            model = SARIMAX(ts[value_col], order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
            res = model.fit(disp=False)
            fc = res.get_forecast(steps=horizon)
            pred = fc.predicted_mean
            ci = fc.conf_int()

            fig = go.Figure()
            fig.add_scatter(x=ts.index, y=ts[value_col], mode="lines", name="History")
            fig.add_scatter(x=pred.index, y=pred, mode="lines", name="Forecast")
            fig.add_scatter(x=ci.index, y=ci.iloc[:,0], mode="lines", name="Lower CI", line=dict(dash="dash"))
            fig.add_scatter(x=ci.index, y=ci.iloc[:,1], mode="lines", name="Upper CI", line=dict(dash="dash"))
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Forecast table")
            st.dataframe(pd.DataFrame({"forecast": pred}).reset_index().rename(columns={"index":"date"}), use_container_width=True)
        except Exception as e:
            st.exception(e)
else:
    st.info("Upload a time series to begin.")
