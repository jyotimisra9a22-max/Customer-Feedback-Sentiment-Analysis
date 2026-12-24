
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import re
import nltk

from pathlib import Path
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# =========================================
# 1. PAGE SETTINGS
# =========================================

st.set_page_config(
    page_title="Customer Feedback Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================
# 2. BACKGROUND AND DESIGN
# =========================================

st.markdown("""
<style>

.stApp {
    background-color: #061329;
    color: white;
}

[data-testid="stAppViewContainer"] {
    background-color: #061329;
}

[data-testid="stHeader"] {
    background-color: #061329;
}

h1, h2, h3, h4, p, label {
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: #142B4D;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #29466B;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

[data-testid="stMetricLabel"] {
    color: #C8D8F5 !important;
}

div.stButton > button {
    background-color: #6546D7;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #8065F0;
    color: white;
}

textarea {
    background-color: white !important;
    color: #111111 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# 3. LOAD MODEL AND VECTORIZER
# =========================================

try:
    model = joblib.load(BASE_DIR / "sentiment_model.pkl")
    tfidf = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")

except Exception as e:
    st.error("Model files not found. Please check your .pkl files.")
    st.code(str(e))
    st.stop()


# =========================================
# 4. TEXT PREPROCESSING
# =========================================

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = set()
except Exception:
    STOP_WORDS = set()


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()

    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    return ' '.join(words)


# =========================================
# 5. INITIALIZE SESSION COUNTERS
# =========================================

initial_values = {
    "positive_count": 10,
    "negative_count": 10,
    "neutral_count": 10,
    "correct_count": 0,
    "wrong_count": 0
}

for key, value in initial_values.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================
# 6. MAIN HEADING
# =========================================

st.markdown(
    "<h1 style='text-align:center;'>"
    "😊 Customer Feedback Sentiment Analysis"
    "</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>"
    "Analyze customer feedback using Natural Language Processing (NLP)"
    "</p>",
    unsafe_allow_html=True
)

st.divider()


# =========================================
# 7. CUSTOMER FEEDBACK INPUT
# =========================================

st.header("📝 Enter Your Customer Feedback")

feedback = st.text_area(
    "Enter your feedback here",
    placeholder="Example: The product is very good and delivery was fast.",
    height=120
)

actual_sentiment = st.selectbox(
    "Select Actual Sentiment (Ground Truth)",
    ["positive", "negative", "neutral"]
)

if st.button("🔍 Check Sentiment"):

    if feedback.strip():

        cleaned_feedback = clean_text(feedback)

        if not cleaned_feedback:
            st.warning("Please enter meaningful feedback.")

        else:

            vector = tfidf.transform([cleaned_feedback])

            prediction = str(
                model.predict(vector)[0]
            ).strip().lower()

            probabilities = model.predict_proba(vector)[0]

            confidence = max(probabilities) * 100

            # Update sentiment counters

            if prediction == "positive":
                st.session_state.positive_count += 1

            elif prediction == "negative":
                st.session_state.negative_count += 1

            elif prediction == "neutral":
                st.session_state.neutral_count += 1

            # Compare prediction with actual sentiment

            if prediction == actual_sentiment:
                st.session_state.correct_count += 1
                result = "correct"
            else:
                st.session_state.wrong_count += 1
                result = "wrong"

            # Save latest result

            st.session_state.last_prediction = prediction
            st.session_state.last_actual = actual_sentiment
            st.session_state.last_confidence = confidence
            st.session_state.last_result = result

    else:
        st.warning("Please enter customer feedback.")


# =========================================
# 8. SHOW PREDICTION RESULT
# =========================================

if "last_prediction" in st.session_state:

    st.divider()
    st.header("🎯 Sentiment Result")

    prediction = st.session_state.last_prediction
    actual = st.session_state.last_actual
    confidence = st.session_state.last_confidence

    if prediction == "positive":
        st.success("😊 Model Prediction: Positive")

    elif prediction == "negative":
        st.error("😞 Model Prediction: Negative")

    else:
        st.info("😐 Model Prediction: Neutral")

    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

    st.write("Actual Sentiment:", actual.capitalize())

    if st.session_state.last_result == "correct":
        st.success("✅ Correct Prediction!")

    else:
        st.error("❌ Wrong Prediction!")


# =========================================
# 9. LIVE SENTIMENT DASHBOARD
# =========================================

st.divider()
st.header("📊 Live Sentiment Dashboard")

positive = st.session_state.positive_count
negative = st.session_state.negative_count
neutral = st.session_state.neutral_count

total = positive + negative + neutral

col1, col2, col3, col4 = st.columns(4)

col1.metric("😊 Positive", positive)
col2.metric("😞 Negative", negative)
col3.metric("😐 Neutral", neutral)
col4.metric("📌 Total Feedback", total)


# =========================================
# 10. LIVE PIE AND BAR CHARTS
# =========================================

chart_data = pd.DataFrame({
    "Sentiment": ["Positive", "Negative", "Neutral"],
    "Count": [positive, negative, neutral]
})

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.subheader("🥧 Sentiment Distribution")

    fig1, ax1 = plt.subplots(figsize=(5, 4))

    ax1.pie(
        chart_data["Count"],
        labels=chart_data["Sentiment"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax1.axis("equal")
    fig1.patch.set_facecolor("#061329")
    ax1.set_facecolor("#061329")

    ax1.tick_params(colors="white")

    st.pyplot(fig1)
    plt.close(fig1)


with chart_col2:

    st.subheader("📊 Sentiment Count")

    fig2, ax2 = plt.subplots(figsize=(5, 4))

    ax2.bar(
        chart_data["Sentiment"],
        chart_data["Count"]
    )

    ax2.set_xlabel("Sentiment", color="white")
    ax2.set_ylabel("Total Feedback", color="white")
    ax2.set_title("Feedback by Sentiment", color="white")

    ax2.tick_params(colors="white")

    fig2.patch.set_facecolor("#061329")
    ax2.set_facecolor("#061329")

    st.pyplot(fig2)
    plt.close(fig2)


# =========================================
# 11. LIVE CORRECT AND WRONG COUNTERS
# =========================================

st.divider()
st.header("✅ Correct vs Wrong Predictions")

correct = st.session_state.correct_count
wrong = st.session_state.wrong_count

checked_total = correct + wrong

col1, col2, col3 = st.columns(3)

col1.metric("✅ Correct Predictions", correct)
col2.metric("❌ Wrong Predictions", wrong)
col3.metric("📝 Checked Feedback", checked_total)

if checked_total > 0:

    live_accuracy = (correct / checked_total) * 100

    st.metric(
        "Live Validation Accuracy",
        f"{live_accuracy:.2f}%"
    )

    result_data = pd.DataFrame({
        "Result": ["Correct", "Wrong"],
        "Count": [correct, wrong]
    })

    st.bar_chart(
        result_data.set_index("Result")
    )

else:

    st.info("Submit feedback to start checking predictions.")


# =========================================
# 12. RESET DASHBOARD
# =========================================

if st.button("🔄 Reset All Live Counters"):

    for key, value in initial_values.items():
        st.session_state[key] = value

    for key in [
        "last_prediction",
        "last_actual",
        "last_confidence",
        "last_result"
    ]:
        if key in st.session_state:
            del st.session_state[key]

    st.rerun()


# =========================================
# 13. MODEL PERFORMANCE
# =========================================

st.divider()
st.header("📈 Model Performance")

csv_path = BASE_DIR / "customer_feedback.csv"

if csv_path.exists():

    try:

        df = pd.read_csv(csv_path)

        if "feedback" in df.columns and "sentiment" in df.columns:

            cleaned_data = df["feedback"].astype(str).apply(clean_text)

            X = tfidf.transform(cleaned_data)

            y = df["sentiment"].astype(str).str.strip().str.lower()

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

            predictions = model.predict(X_test)

            predictions = [
                str(value).strip().lower()
                for value in predictions
            ]

            accuracy = accuracy_score(
                y_test,
                predictions
            ) * 100

            test_correct = int(
                (predictions == y_test).sum()
            )

            test_wrong = int(
                (predictions != y_test).sum()
            )

            m1, m2, m3 = st.columns(3)

            m1.metric("Test Accuracy", f"{accuracy:.2f}%")
            m2.metric("Test Correct", test_correct)
            m3.metric("Test Wrong", test_wrong)

            st.subheader("Classification Report")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df,
                use_container_width=True
            )

        else:

            st.warning(
                "CSV must contain feedback and sentiment columns."
            )

    except Exception as e:

        st.warning("Could not calculate model performance.")
        st.code(str(e))

else:

    st.warning(
        "customer_feedback.csv not found. "
        "Keep it beside app.py."
    )


# =========================================
# 14. FOOTER
# =========================================

st.divider()

st.markdown(
    """
    <p style="text-align:center; color:#C8D8F5;">
    Customer Feedback Sentiment Analysis
    <br>
    Python | Streamlit | NLP | TF-IDF | Logistic Regression
    <br>
    Project Created by Jyoti
    </p>
    """,
    unsafe_allow_html=True
)

