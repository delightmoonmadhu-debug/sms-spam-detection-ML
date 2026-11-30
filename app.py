import streamlit as st
import joblib
import re

# Load the trained model
model = joblib.load('sms_spam_model.pkl')

# The same clean_text function from Colab
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Website layout
st.set_page_config(page_title="SMS Spam Detector", page_icon="📱")
st.title("📱 SMS Spam Detector")
st.write("Enter a message below to check if it's spam or ham.")

# Text input box
user_input = st.text_area("Enter your SMS message here:", height=150)

# The button
if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        cleaned = clean_text(user_input)
        prob_spam = model.predict_proba([cleaned])[0][1]

        # Our tuned threshold = 0.7
        if prob_spam >= 0.7:
            st.error(f"🚨 SPAM (Confidence: {prob_spam*100:.1f}%)")
        else:
            st.success(f"✅ HAM (Confidence: {(1-prob_spam)*100:.1f}%)")