import streamlit as st
import pickle

# ---------------- PAGE CONFIG (MUST BE FIRST) ----------------
st.set_page_config(
    page_title="Email Spam Detection",
    layout="centered"
)

# ---------------- BACKGROUND STYLE (NO IMAGE) ----------------
st.markdown(
    """
    <style>
    html, body {
        height: 100%;
        margin: 0;
    }

    .stApp {
        background: linear-gradient(135deg, #000000, #8B0000);
        background-attachment: fixed;
    }

    /* Center content container */
    .block-container {
        background-color: rgba(0, 0, 0, 0.65);
        padding: 2rem;
        border-radius: 14px;
        max-width: 750px;
        margin-top: 60px;
    }

    /* Text color */
    h1, h2, h3, p, label {
        color: white !important;
    }

    /* Text area styling */
    textarea {
        background-color: white !important;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- UI ----------------
st.title("📧 Email Spam Detection System")
st.write("Enter an email message to check whether it is **Spam** or **Not Spam**.")

email_text = st.text_area("Email Message", height=150)

if st.button("Predict"):
    if email_text.strip() == "":
        st.warning("Please enter an email message.")
    else:
        email_vector = vectorizer.transform([email_text])
        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            st.error("🚨 This Email is SPAM")
        else:
            st.success("✅ This Email is NOT SPAM")
