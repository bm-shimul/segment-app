import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

LOG_COLS = ["BALANCE", "PURCHASES", "ONEOFF_PURCHASES",
            "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
            "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS"]


@st.cache_resource
def build_model():
    df = pd.read_csv("Credit_Card_Analysis.csv").drop(columns=["CUST_ID"])
    medians = df.median()
    df = df.fillna(medians)
    raw = df.copy()
    df[LOG_COLS] = np.log1p(df[LOG_COLS])
    scaler = StandardScaler().fit(df)
    Z = scaler.transform(df)
    labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(Z)
    centers = np.array([Z[labels == k].mean(axis=0) for k in range(4)])
    raw["c"] = labels
    profile = raw.groupby("c").mean()
    return df.columns.tolist(), medians, scaler, centers, profile


def persona_map(profile):
    # name clusters by behavior, not by id
    cash = profile["CASH_ADVANCE"].idxmax()
    vip = profile["PURCHASES"].idxmax()
    rest = [k for k in profile.index if k not in (cash, vip)]
    disciplined = profile.loc[rest, "BALANCE"].idxmin()
    everyday = [k for k in rest if k != disciplined][0]
    return {
        cash: ("Cash revolver", "Monitor risk, offer debt consolidation."),
        vip: ("VIP spender", "Premium loyalty and travel perks."),
        disciplined: ("Disciplined", "Zero-interest installments and cashback."),
        everyday: ("Everyday user", "Seasonal promotions and repayment incentives."),
    }


cols, medians, scaler, centers, profile = build_model()
personas = persona_map(profile)

st.title("Credit Card Customer Segment Predictor")
st.caption("Ward hierarchical clustering, K = 4")

c1, c2 = st.columns(2)
with c1:
    balance = st.number_input("Balance", 0.0, 20000.0, 1000.0)
    purchases = st.number_input("Purchases", 0.0, 50000.0, 500.0)
    oneoff = st.number_input("One-off purchases", 0.0, 50000.0, 200.0)
    install = st.number_input("Installment purchases", 0.0, 50000.0, 300.0)
    cash = st.number_input("Cash advance", 0.0, 50000.0, 0.0)
    limit = st.number_input("Credit limit", 0.0, 50000.0, 4000.0)
    payments = st.number_input("Payments", 0.0, 50000.0, 800.0)
    minpay = st.number_input("Minimum payments", 0.0, 50000.0, 300.0)
with c2:
    bal_freq = st.slider("Balance frequency", 0.0, 1.0, 0.9)
    pur_freq = st.slider("Purchases frequency", 0.0, 1.0, 0.5)
    one_freq = st.slider("One-off purchases frequency", 0.0, 1.0, 0.2)
    ins_freq = st.slider("Installments frequency", 0.0, 1.0, 0.3)
    cash_freq = st.slider("Cash advance frequency", 0.0, 1.0, 0.0)
    full_pay = st.slider("Full payment ratio", 0.0, 1.0, 0.1)
    cash_trx = st.number_input("Cash advance transactions", 0, 100, 0)
    pur_trx = st.number_input("Purchase transactions", 0, 500, 10)
    tenure = st.number_input("Tenure (months)", 6, 12, 12)

if st.button("Find segment"):
    row = {
        "BALANCE": balance, "BALANCE_FREQUENCY": bal_freq,
        "PURCHASES": purchases, "ONEOFF_PURCHASES": oneoff,
        "INSTALLMENTS_PURCHASES": install, "CASH_ADVANCE": cash,
        "PURCHASES_FREQUENCY": pur_freq,
        "ONEOFF_PURCHASES_FREQUENCY": one_freq,
        "PURCHASES_INSTALLMENTS_FREQUENCY": ins_freq,
        "CASH_ADVANCE_FREQUENCY": cash_freq,
        "CASH_ADVANCE_TRX": cash_trx, "PURCHASES_TRX": pur_trx,
        "CREDIT_LIMIT": limit, "PAYMENTS": payments,
        "MINIMUM_PAYMENTS": minpay, "PRC_FULL_PAYMENT": full_pay,
        "TENURE": tenure,
    }
    x = pd.DataFrame([row])[cols]
    x[LOG_COLS] = np.log1p(x[LOG_COLS])
    z = scaler.transform(x)
    k = int(np.argmin(((centers - z) ** 2).sum(axis=1)))
    name, advice = personas[k]
    st.success(f"Segment: {name}")
    st.write(f"Suggested strategy: {advice}")