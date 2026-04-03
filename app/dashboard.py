import streamlit as st
import pandas as pd
import pickle
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# ── load the saved model and vectorizer we built in Phase 2 ──────────────────
# we use pickle to reload them from disk — no retraining needed
with open('data/sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('data/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)


# ── helper functions ──────────────────────────────────────────────────────────

def clean_text(text):
    # exact same cleaning we applied during training
    # must be identical — otherwise the model sees different input than it learned on
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = text.strip()
    return text

def predict_sentiment(text):
    # cleans → vectorizes → predicts → returns label + confidence
    cleaned = clean_text(text)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = max(model.predict_proba(vectorized)[0]) * 100
    return prediction, confidence

def predict_bulk(df, text_column):
    # runs predict_sentiment on every row of a dataframe
    # .apply() calls the function once per row automatically
    results = df[text_column].apply(
        lambda x: pd.Series(predict_sentiment(x),
        index=['sentiment', 'confidence'])
    )
    return pd.concat([df, results], axis=1)


# ── dashboard layout ──────────────────────────────────────────────────────────

# sets the browser tab title and page layout
st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon="💬",
    layout="wide"
)

# main title at the top of the app
st.title("💬 Amazon Review Sentiment Analyser")
st.markdown("*Built with Python · Logistic Regression · TF-IDF · 90.19% accuracy*")
st.markdown("---")

# sidebar navigation — lets users switch between the three pages
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🔍 Single Review", "📂 Bulk Analysis", "📊 Model Insights"]
)


# ── PAGE 1 — single review predictor ─────────────────────────────────────────

if page == "🔍 Single Review":
    st.header("🔍 Predict Sentiment of a Single Review")
    st.write("Type or paste any product review below and the model will predict its sentiment instantly.")

    # text_area creates a large input box for the user to type into
    user_input = st.text_area(
        "Enter your review here:",
        placeholder="e.g. This product is absolutely amazing, best purchase I have ever made!",
        height=150
    )

    # button — when clicked, runs the prediction
    if st.button("Analyse Sentiment", type="primary"):
        if user_input.strip() == "":
            # warns the user if they clicked without typing anything
            st.warning("Please enter a review first.")
        else:
            sentiment, confidence = predict_sentiment(user_input)

            st.markdown("---")

            # show result in two columns side by side
            col1, col2 = st.columns(2)

            with col1:
                if sentiment == 'positive':
                    # st.success shows a green box
                    st.success(f"✅ Sentiment: **POSITIVE**")
                else:
                    # st.error shows a red box
                    st.error(f"❌ Sentiment: **NEGATIVE**")

            with col2:
                # progress bar visually shows the confidence level
                st.metric(label="Model Confidence", value=f"{confidence:.1f}%")
                st.progress(confidence / 100)

            st.markdown("---")
            st.caption("💡 This prediction was made using a Logistic Regression model trained on 164,000 Amazon food reviews.")


# ── PAGE 2 — bulk analysis ────────────────────────────────────────────────────

elif page == "📂 Bulk Analysis":
    st.header("📂 Bulk Review Analysis")
    st.write("Upload a CSV file containing reviews and the model will analyse all of them at once.")

    # shows the user what format their CSV should be in
    st.info("📋 Your CSV must have a column containing the review text. Any column name is fine — you'll select it below.")

    # file uploader widget — accepts CSV files only
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        # read the uploaded file into a dataframe
        df_upload = pd.read_csv(uploaded_file)

        st.success(f"File uploaded successfully! {len(df_upload)} rows found.")
        st.dataframe(df_upload.head())

        # let the user pick which column contains the review text
        # this makes the app flexible — works with any CSV structure
        text_col = st.selectbox(
            "Select the column containing review text:",
            options=df_upload.columns.tolist()
        )

        if st.button("Run Bulk Analysis", type="primary"):
            # shows a spinner while processing — good UX for large files
            with st.spinner("Analysing reviews... this may take a moment for large files."):
                df_results = predict_bulk(df_upload, text_col)

            st.success("Analysis complete!")

            # show sentiment counts
            col1, col2, col3 = st.columns(3)
            total = len(df_results)
            pos = (df_results['sentiment'] == 'positive').sum()
            neg = (df_results['sentiment'] == 'negative').sum()

            # st.metric shows a big number with a label — great for dashboards
            with col1:
                st.metric("Total Reviews", total)
            with col2:
                st.metric("Positive", f"{pos} ({pos/total*100:.1f}%)")
            with col3:
                st.metric("Negative", f"{neg} ({neg/total*100:.1f}%)")

            # pie chart showing sentiment split
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie(
                [pos, neg],
                labels=['Positive', 'Negative'],
                colors=['#2ecc71', '#e74c3c'],
                autopct='%1.1f%%',  # shows percentage on each slice
                startangle=90
            )
            ax.set_title("Sentiment Distribution")
            st.pyplot(fig)

            # show the full results table
            st.subheader("Full Results")
            st.dataframe(df_results)

            # download button — lets user save results as CSV
            # .to_csv(index=False) converts dataframe back to CSV text
            csv_output = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Results as CSV",
                data=csv_output,
                file_name="sentiment_results.csv",
                mime="text/csv"
            )


# ── PAGE 3 — model insights ───────────────────────────────────────────────────

elif page == "📊 Model Insights":
    st.header("📊 Model Insights")
    st.write("Understanding what drives positive and negative sentiment in Amazon food reviews.")

    # ── metric cards ──
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model", "Logistic Regression")
    with col2:
        st.metric("Accuracy", "90.19%")
    with col3:
        st.metric("Training Reviews", "131,260")

    st.markdown("---")

    # ── word clouds ──
    st.subheader("☁️ Word Clouds by Sentiment")
    st.write("The bigger the word, the more frequently it appeared in that sentiment category.")

    # load the cleaned dataset to generate word clouds from real data
    df_viz = pd.read_csv('data/reviews_cleaned.csv')

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Positive Reviews**")
        # join all positive review text into one giant string
        positive_text = ' '.join(
            df_viz[df_viz['sentiment'] == 'positive']['clean_text'].dropna().sample(5000, random_state=42)
        )
        # WordCloud generates the image from word frequencies
        wc_pos = WordCloud(
            width=600, height=300,
            background_color='white',
            colormap='Greens',       # green colour scheme for positive
            max_words=100
        ).generate(positive_text)

        fig1, ax1 = plt.subplots(figsize=(8, 4))
        ax1.imshow(wc_pos, interpolation='bilinear')
        ax1.axis('off')  # hides the x and y axis lines
        st.pyplot(fig1)

    with col2:
        st.write("**Negative Reviews**")
        negative_text = ' '.join(
            df_viz[df_viz['sentiment'] == 'negative']['clean_text'].dropna().sample(5000, random_state=42)
        )
        wc_neg = WordCloud(
            width=600, height=300,
            background_color='white',
            colormap='Reds',         # red colour scheme for negative
            max_words=100
        ).generate(negative_text)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.imshow(wc_neg, interpolation='bilinear')
        ax2.axis('off')
        st.pyplot(fig2)

    st.markdown("---")

    # ── top words chart ──
    st.subheader("📈 Most Influential Words")

    # reload the saved charts we generated in Phase 2
    from PIL import Image
    img = Image.open('data/top_words.png')
    # st.image displays an image inside the app
    st.image(img, use_column_width=True)

    st.markdown("---")

    # ── about section ──
    st.subheader("🎓 About This Project")
    st.markdown("""
    This project was built as part of an MSc in Applied AI & Business Analytics at UEA Norwich.

    **Business Problem:** Businesses receive thousands of customer reviews but lack the bandwidth
    to read them manually. This tool automates sentiment classification and surfaces actionable insights.

    **Tech Stack:**
    - Python, pandas, scikit-learn
    - TF-IDF vectorization
    - Logistic Regression classifier
    - Streamlit dashboard

    **Dataset:** Amazon Fine Food Reviews — 568,000 reviews from Kaggle
    """)