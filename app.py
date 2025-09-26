import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("best_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Streamlit UI
st.title("Fake News Detection App")
st.write("Enter a news headline or article text, and the model will predict if it's **Fake** or **True**.")

# Input text box
user_input = st.text_area("Paste News Text Here")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text before predicting.")
    else:
        # Transform input
        input_vectorized = vectorizer.transform([user_input])
        prediction = model.predict(input_vectorized)[0]

        # Display result
        if prediction == 0:
            st.error("This looks like **Fake News**")
        else:
            st.success("This looks like **True News**")
