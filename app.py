"""SentinelGuard (basic): score a transaction for fraud risk.

Run:  streamlit run app.py   (after python train.py)
"""
import joblib
import pandas as pd
import streamlit as st

st.title("SentinelGuard: Fraud Risk Scoring")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


try:
    bundle = load()
except FileNotFoundError:
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()

model, feats, threshold = bundle["model"], bundle["features"], bundle["threshold"]

if bundle["source"] == "kaggle":
    st.info("This model was trained on the Kaggle credit card dataset. "
            "Its inputs are anonymised features, so use the CSV upload below.")
    file = st.file_uploader("Upload a CSV of transactions", type="csv")
    if file:
        data = pd.read_csv(file)
        missing = [c for c in feats if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing[:5]}")
            st.stop()
        data["fraud_score"] = model.predict_proba(data[feats])[:, 1]
        data["flagged"] = data["fraud_score"] >= threshold
        st.write(f"{int(data['flagged'].sum())} of {len(data)} transactions flagged")
        st.dataframe(data.sort_values("fraud_score", ascending=False).head(50))
else:
    st.write("Enter a transaction and the model will score its fraud risk.")
    amount = st.number_input("Amount", min_value=0.0, value=50.0)
    hour = st.slider("Hour of day", 0, 23, 14)
    foreign = st.checkbox("Foreign transaction")
    merchant = st.slider("Merchant risk score", 0.0, 1.0, 0.2)
    device = st.slider("Device risk score", 0.0, 1.0, 0.2)
    count = st.number_input("Transactions in the last hour", min_value=0, value=1)

    row = pd.DataFrame([[amount, hour, int(foreign), merchant, device, count]], columns=feats)
    score = float(model.predict_proba(row)[0, 1])

    st.metric("Fraud score", f"{score:.1%}")
    if score >= threshold:
        st.error("FLAGGED: send for manual review")
    else:
        st.success("Looks normal")

with st.expander("What drives the model"):
    st.bar_chart(bundle["importance"])
st.caption(f"Alert threshold: {threshold:.3f} (chosen to catch at least 80% of fraud)")
