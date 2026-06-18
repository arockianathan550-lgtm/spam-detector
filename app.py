import streamlit as st
import joblib
import re
import string

# Load model and vectorizer
model = joblib.load('spam_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')

# Clean text function
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    return text

# Page config
st.set_page_config(page_title="Spam Detector", page_icon="🚨")

# Title
st.title("🚨 Spam Message Detector")
st.markdown("Type any message below to check if it's **Spam** or **Ham (Normal)**")

# Input
user_input = st.text_area("✉️ Enter your message here:", height=150)

# Predict button
if st.button("🔍 Check Message"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message!")
    else:
        cleaned = clean_text(user_input)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]
        spam_prob = probability[1] * 100

        if prediction == 1:
            st.error(f"🚨 SPAM! Spam Probability: {spam_prob:.2f}%")
        else:
            st.success(f"✅ HAM (Normal)! Spam Probability: {spam_prob:.2f}%")

        # Progress bar
        st.markdown("**Spam Probability Meter:**")
        st.progress(int(spam_prob))