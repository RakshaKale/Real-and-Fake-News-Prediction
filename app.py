import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("best_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Custom CSS for styling
st.markdown("""
    <style>
    /* Page background */
    .stApp {
        background-color: #1f1f2e;
        color: #f5f5f5;
        font-family: 'Arial', sans-serif;
    }
    /* Title style */
    .title {
        color: #ff6f61;
        font-size: 48px;
        font-weight: bold;
        text-align: center;
    }
    /* Subtitle style */
    .subtitle {
        color: #a0a0a0;
        font-size: 18px;
        text-align: center;
        margin-bottom: 30px;
    }
    /* Text area style */
    textarea {
        background-color: #2e2e3e;
        color: #ffffff;
        font-size: 16px;
        border: 2px solid #ff6f61;
        border-radius: 10px;
        padding: 10px;
    }
    /* Button style */
    div.stButton > button {
        background-color: #ff6f61;
        color: white;
        font-size: 18px;
        padding: 10px 24px;
        border-radius: 12px;
        border: none;
        font-weight: bold;
        transition: background 0.3s ease;
    }
    div.stButton > button:hover {
        background-color: #ff4b3a;
    }
    </style>
""", unsafe_allow_html=True)

# Streamlit UI
st.markdown('<h1 class="title">Fake News Detection App</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Enter a news headline or article text, and the model will predict if it\'s Fake or True.</p>', unsafe_allow_html=True)

# Input text box
user_input = st.text_area("Paste News Text Here")

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text before predicting.")
    else:
        # Transform input
        input_vectorized = vectorizer.transform([user_input])
        prediction = model.predict(input_vectorized)[0]

        # Display result with custom colors
        if prediction == 0:
            st.markdown('<p style="color:#ff4b3a; font-size:24px; font-weight:bold;">This looks like Fake News</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#4caf50; font-size:24px; font-weight:bold;">This looks like True News</p>', unsafe_allow_html=True)
