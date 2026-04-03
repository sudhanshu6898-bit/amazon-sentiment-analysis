# 💬 Amazon Review Sentiment Analyser

> NLP project analysing 568,000 Amazon food reviews to classify sentiment and surface actionable business insights — built as part of MSc Applied AI & Business Analytics at UEA Norwich.

---

## 🎯 Business Problem

Businesses receive thousands of customer reviews daily but lack the bandwidth to read them manually. This project automates sentiment classification and surfaces the key words driving positive and negative customer experience — helping product and CX teams make faster, evidence-based decisions.

---

## 📊 Results

| Model | Accuracy |
|---|---|
| Logistic Regression | **90.19%** ✅ |
| Random Forest | 90.02% |
| Naive Bayes | 88.01% |

- Trained on **164,000 balanced reviews**
- Balanced F1 score across both classes — no bias towards majority class
- Key negative drivers identified: *stale, threw, return, disappointed, horrible*
- Key positive drivers identified: *great, best, delicious, perfect, excellent*

---

## 🚀 Live Dashboard Features

- **Single Review Predictor** — type any review and get instant sentiment + confidence score
- **Bulk Analysis** — upload a CSV of reviews and analyse them all at once, download results
- **Model Insights** — word clouds, top influential words, model performance metrics

---

## 🛠️ Tech Stack

- **Python** — pandas, numpy, scikit-learn, matplotlib, seaborn
- **NLP** — TF-IDF vectorization, text cleaning, regex
- **ML** — Logistic Regression, Naive Bayes, Random Forest
- **Dashboard** — Streamlit
- **Dataset** — Amazon Fine Food Reviews (Kaggle, 568k reviews)

---

## 📁 Project Structure
```
amazon-sentiment-analysis/
├── data/                          # saved models, vectorizer, charts
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb  # data loading, cleaning, EDA
│   └── 02_sentiment_model.ipynb   # model training and evaluation
├── app/
│   └── dashboard.py               # Streamlit dashboard
└── README.md
```

---

## ⚙️ How to Run
```bash
# install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn streamlit wordcloud

# run the dashboard
streamlit run app/dashboard.py
```

---

## 👨‍🎓 About

Built by **Sudhanshu Sahu**
MSc Applied AI & Business Analytics — University of East Anglia, Norwich
Expected graduation: January 2027

