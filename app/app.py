import streamlit as Path
import streamlit as st
import joblib
from pathlib import Path

# Page Config
st.set_page_config(
    page_title="Phishing & Scam Detection System",
    page_icon="🛡️",
    layout="centered"
)

# Load Model and Vectorizer
MODEL_PATH = Path("models/best_model.pkl")
VECTORIZER_PATH = Path("models/tfidf_vectorizer.pkl")

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

try:
    model, vectorizer = load_assets()
except Exception as e:
    st.error(f"Error loading model assets. Make sure you have run the training script first! Details: {e}")
    st.stop()

# UI Layout
st.title("🛡️ Phishing & Scam Detection System")
st.markdown("Enter any English or Roman Urdu message below to check if it is **Legitimate** or **Suspicious/Scam**.")

user_input = st.text_area("Message Input:", placeholder="e.g., Mubarak ho! Aapka 50,000 ka inam nikla hai...")

if st.button("Analyze Message", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a valid message first.")
    else:
        # Transform input using the saved TF-IDF vectorizer
        input_vectorized = vectorizer.transform([user_input])
        
        # Predict
        prediction = model.predict(input_vectorized)[0]
        
        # Get probability if available
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_vectorized)[0]
            confidence = max(probabilities) * 100
        else:
            confidence = 100.0

        # Display Results
        st.markdown("---")
        st.subheader("Analysis Result:")
        
        if prediction == "suspicious":
            st.error(f"⚠️ **Suspicious / Scam Detected!** (Confidence: {confidence:.2f}%)")
            st.markdown("This message exhibits patterns commonly found in phishing or lottery scams. **Do not click any links or share personal details.**")
        else:
            st.success(f"✅ **Legitimate Message** (Confidence: {confidence:.2f}%)")
            st.markdown("This message appears safe.")

# Sidebar info
st.sidebar.markdown("### About")
st.sidebar.info("This system detects phishing and scam messages across English and Roman Urdu contexts using Machine Learning and NLP.")
