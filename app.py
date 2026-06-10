import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Load trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page configuration
st.set_page_config(
    page_title="Advanced Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# -------------------- CUSTOM CSS --------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(to right, #141E30, #243B55);
    color: white;
}

/* Main Title */
.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #00BFFF;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #D3D3D3;
    font-size: 20px;
    margin-bottom: 20px;
}

/* Input Box */
textarea {
    background-color: #F5F5F5 !important;
    color: black !important;
    border-radius: 10px !important;
}

/* Buttons */
div.stButton > button {
    background-color: #00BFFF;
    color: black;
    font-size: 20px;
    font-weight: bold;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    border: none;
}

/* Hover Effect */
div.stButton > button:hover {
    background-color: #1E90FF;
    color: white;
}

/* Result Box */
.result-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
}

/* Footer */
.footer {
    text-align: center;
    color: lightgray;
    margin-top: 50px;
    font-size: 15px;
}

</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------

st.sidebar.title("📌 About Project")

st.sidebar.info("""
### 📰 Fake News Detector

This project uses:

✅ Machine Learning  
✅ NLP  
✅ Streamlit  
✅ Python  
✅ Data Visualization  
""")

st.sidebar.success("👩‍💻 Developed by Nandini")

st.sidebar.write("### 📊 Features")
st.sidebar.write("""
- Fake/Real Prediction
- Confidence Score
- Pie Chart Visualization
- News History
- Word Count
- Download Report
""")

# -------------------- TITLE --------------------

st.markdown(
    "<div class='title'>📰 Fake News Detector</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>AI Powered News Verification System</div>",
    unsafe_allow_html=True
)

st.write("")

# -------------------- HISTORY --------------------

if "history" not in st.session_state:
    st.session_state.history = []

# -------------------- INPUT --------------------

news = st.text_area(
    "✍ Enter News Headline or Full Article",
    height=220,
    placeholder="Example: India launched a new education policy..."
)

# -------------------- ANALYZE BUTTON --------------------

if st.button("🔍 Analyze News"):

    if news.strip() == "":
        st.warning("⚠ Please enter some news content.")

    else:

        # Transform text
        transformed_news = vectorizer.transform([news])

        # Prediction
        prediction = model.predict(transformed_news)

        # Confidence score
        confidence = model.decision_function(transformed_news)

        score = abs(confidence[0]) * 10

        if score > 100:
            score = 99.9

        # Word count
        word_count = len(news.split())

        # Character count
        char_count = len(news)

        # Time
        current_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

        # Save history
        st.session_state.history.append({
            "News": news[:50],
            "Prediction": prediction[0],
            "Confidence": round(score, 2)
        })

        # -------------------- REPORT --------------------

        st.write("## 📊 Analysis Report")

        col1, col2 = st.columns(2)

        with col1:
            st.info(f"📝 Word Count: {word_count}")

        with col2:
            st.info(f"🔤 Character Count: {char_count}")

        st.info(f"⏰ Time: {current_time}")

        # Progress bar
        st.write("### 📈 Prediction Confidence")
        st.progress(min(int(score), 100))

        st.write(f"🔥 Confidence Score: {score:.2f}%")

        # Article Type
        if word_count < 20:
            st.success("📌 Short Headline Detected")

        elif word_count < 80:
            st.success("📰 Medium News Article")

        else:
            st.success("📚 Detailed News Article")

        # -------------------- RESULT --------------------

        if prediction[0] == "FAKE":

            st.markdown("""
            <div class='result-box'
            style='background-color:#8B0000;color:white;'>
            ❌ FAKE NEWS DETECTED
            </div>
            """, unsafe_allow_html=True)

            fake = score
            real = 100 - score

        else:

            st.markdown("""
            <div class='result-box'
            style='background-color:#006400;color:white;'>
            ✅ REAL NEWS DETECTED
            </div>
            """, unsafe_allow_html=True)

            real = score
            fake = 100 - score

        # -------------------- PIE CHART --------------------

        st.write("## 📈 Prediction Visualization")

        labels = ["Real", "Fake"]
        sizes = [real, fake]

        fig, ax = plt.subplots()

        ax.pie(
            sizes,
            labels=labels,
            autopct='%1.1f%%'
        )

        st.pyplot(fig)

        # -------------------- DOWNLOAD REPORT --------------------

        report = f"""
FAKE NEWS DETECTOR REPORT
-----------------------------

Prediction : {prediction[0]}
Confidence Score : {score:.2f}%
Word Count : {word_count}
Character Count : {char_count}
Time : {current_time}

News:
{news}
"""

        st.download_button(
            label="📥 Download Report",
            data=report,
            file_name="news_report.txt",
            mime="text/plain"
        )

# -------------------- HISTORY TABLE --------------------

if len(st.session_state.history) > 0:

    st.write("## 🗂 Previous Analysis History")

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(history_df)

# -------------------- FOOTER --------------------

st.markdown(
    "<div class='footer'>🚀 Developed using Python, NLP & Machine Learning</div>",
    unsafe_allow_html=True
)