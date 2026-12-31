
import streamlit as st
import pandas as pd
import zipfile
from io import BytesIO
from urllib.request import urlopen

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)

# App title
st.title("📩 SMS Spam Detection")
st.write("Enter an SMS message to check whether it is Spam or Ham.")

# Load dataset and train model
@st.cache_resource
def train_model():

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    data = urlopen(url).read()

    with zipfile.ZipFile(BytesIO(data)) as z:
        filename = next(
            name for name in z.namelist()
            if name.endswith("SMSSpamCollection")
        )

        df = pd.read_csv(
            z.open(filename),
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="latin-1"
        )

    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, pos_label="spam")

    return model, accuracy, f1


# Train model
with st.spinner("Training model... Please wait."):
    model, accuracy, f1 = train_model()

st.success("Model is ready!")

# User input
st.subheader("Enter Your SMS Message")

message = st.text_area(
    "Type or paste your message here:",
    placeholder="Example: Congratulations! You have won a free prize."
)

# Prediction button
if st.button("Check Message"):

    if message.strip():

        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]
        spam_index = list(model.classes_).index("spam")
        spam_probability = probabilities[spam_index] * 100

        if prediction == "spam":
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is HAM (Not Spam).")

        st.write(f"**Spam Probability:** {spam_probability:.2f}%")

    else:
        st.warning("Please enter an SMS message.")

# Model performance
st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("F1 Score", f"{f1:.4f}")

st.caption("Dataset: UCI SMS Spam Collection")
