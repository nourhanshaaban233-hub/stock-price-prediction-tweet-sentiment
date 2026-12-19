# 📈 Stock Price Prediction from Tweet Sentiment

Can what people tweet about a company help predict its share price? This project builds a full NLP pipeline over stock tweets, scores their sentiment, and feeds it, together with technical indicators, into regression and **GAN** models that forecast prices for Tesla and Amazon.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK%20%7C%20spaCy-NLP-154F5B)
![VADER](https://img.shields.io/badge/VADER%20%7C%20TextBlob-Sentiment-0A7D70)
![TensorFlow](https://img.shields.io/badge/TensorFlow-GAN-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression%20%7C%20Clustering-F7931E?logo=scikitlearn&logoColor=white)

<p align="center">
  <img src="assets/01_tweet_nlp_and_gan_price_prediction_c168.png" width="80%" alt="TSLA closing price over time">
</p>

---

## Pipeline

```mermaid
flowchart LR
    subgraph NLP["🗣️ Tweet processing"]
        A[Stock tweets] --> B[Clean: mentions, hashtags,<br/>URLs, emojis, contractions]
        B --> C[Tokenise · stop words ·<br/>lemmatise · POS · NER]
        C --> D[N-grams · TF-IDF ·<br/>co-occurrence]
    end

    subgraph Sent["💬 Sentiment"]
        D --> E[VADER compound score<br/>+ TextBlob polarity]
        E --> F[Daily sentiment<br/>per ticker]
        D --> G[Clustering: K-Means, PCA,<br/>Fuzzy C-Means, hierarchical]
        E --> H[Sentiment classifier<br/>saved with joblib]
    end

    subgraph Price["💹 Price models"]
        I[Daily prices<br/>Yahoo Finance] --> J[Technical indicators<br/>MA7, MA20, MACD, Bollinger]
        F --> K[Join on date]
        J --> K
        K --> L[Regression model<br/>next-day close]
        K --> M[GAN: generator +<br/>discriminator]
    end

    L --> N[Dashboard charts]
    M --> N
```

## Notebooks

| Notebook | What it covers |
|---|---|
| `01_tweet_nlp_and_gan_price_prediction` | Full text pipeline, word clouds, four clustering methods, technical indicators and a GAN price forecaster for TSLA |
| `02_sentiment_classifier_and_price_regression` | VADER + TextBlob labelling, a trained sentiment classifier ready for an API, and a regression model for Amazon prices |
| `03_dashboard_charts` | Price vs sentiment visuals for a dashboard |
| `04_regression_model_evaluation` | Reloads the saved model and evaluates it |
| `api/sentiment_api.py` | Inference helper: cleans a new tweet with the same steps, then scores it with VADER and the saved classifier (`sentiment_classfication_model.joblib`) |

## Results

| Model | Metric | Result |
|---|---|---|
| Sentiment classifier (best of several) | Accuracy on 16,159 test tweets | **0.82** |
| Price regression with sentiment + indicators (Amazon) | RMSE / MAE (USD) | **4.80 / 3.35** |
| GAN price forecaster (Tesla) | RMSE (USD) | 13.50 |

<p align="center">
  <img src="assets/01_tweet_nlp_and_gan_price_prediction_c174.png" width="85%" alt="Technical indicators: moving averages, MACD and Bollinger bands">
</p>
<p align="center"><sub>Technical indicators used as model features</sub></p>

<p align="center">
  <img src="assets/01_tweet_nlp_and_gan_price_prediction_c107.png" width="48%" alt="Bigram word cloud of stock tweets">
  <img src="assets/01_tweet_nlp_and_gan_price_prediction_c127.png" width="40%" alt="PCA and K-Means clusters of tweets">
</p>
<p align="center"><sub>Most frequent bigrams · tweet clusters after PCA + K-Means</sub></p>

<p align="center">
  <img src="assets/02_sentiment_classifier_and_price_regression_c068.png" width="70%" alt="Actual vs predicted price">
</p>
<p align="center"><sub>Actual vs predicted closing price from the regression model</sub></p>

## Key findings

- Raw price history alone gives weak forecasts. **Adding technical indicators and tweet sentiment makes the price signal much easier to learn.**
- The approach suits heavily discussed tickers such as Tesla. For less popular stocks, the tweet volume is too low for sentiment to add much.

## How to run

```bash
git clone https://github.com/nourhanshaaban233-hub/stock-price-prediction-tweet-sentiment.git
cd stock-price-prediction-tweet-sentiment
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords wordnet vader_lexicon averaged_perceptron_tagger
jupyter lab notebooks/
```

Data: [Stock Tweets for Sentiment Analysis and Prediction](https://www.kaggle.com/datasets/equinxx/stock-tweets-for-sentiment-analysis-and-prediction) on Kaggle (`stock_tweets.csv`, `stock_yfinance_data.csv`). Put both files in the `data/` folder.

---

**Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221)
