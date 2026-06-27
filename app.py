import streamlit as st
import joblib
import pandas as pd
import os
from datetime import datetime

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Streamlit page configuration
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered"
)

st.title("📧 AI Spam Email Classifier")

st.markdown("""
This application uses **Machine Learning (Naive Bayes)** to classify emails or SMS messages as **Spam** or **Not Spam**.
""")

st.divider()

# User input
message = st.text_area(
    "✉️ Enter Email or SMS",
    placeholder="Type or paste your email/message here...",
    height=200
)

# Predict button
if st.button("🔍 Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:

        with st.spinner("Analyzing message..."):

            vector = vectorizer.transform([message])

            prediction = model.predict(vector)[0]
            probability = model.predict_proba(vector)

            spam_probability = probability[0][1] * 100
            ham_probability = probability[0][0] * 100

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:
            result = "Spam"
            st.error("🚨 This message is SPAM")
        else:
            result = "Not Spam"
            st.success("✅ This message is NOT SPAM")

        st.write(f"**Spam Confidence:** {spam_probability:.2f}%")
        st.progress(min(int(spam_probability), 100))

        st.write(f"**Not Spam Confidence:** {ham_probability:.2f}%")
        st.progress(min(int(ham_probability), 100))

        st.divider()

        st.subheader("Original Message")
        st.write(message)

        # Save prediction history
        history = pd.DataFrame({
            "Date & Time": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            "Message": [message],
            "Prediction": [result],
            "Spam Confidence (%)": [round(spam_probability, 2)],
            "Not Spam Confidence (%)": [round(ham_probability, 2)]
        })

        if os.path.exists("history.csv"):
            history.to_csv("history.csv", mode="a", header=False, index=False)
        else:
            history.to_csv("history.csv", index=False)

st.divider()

# Display prediction history
if os.path.exists("history.csv"):

    st.subheader("📜 Prediction History")

    history_df = pd.read_csv("history.csv")

    st.dataframe(history_df, use_container_width=True)

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )