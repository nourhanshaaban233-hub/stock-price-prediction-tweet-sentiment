# 📈 Stock Price Prediction from Tweet Sentiment

Can what people tweet about a company help predict its share price? This project builds a full NLP pipeline over stock tweets, scores their sentiment, and feeds it, together with technical indicators, into regression and **GAN** models that forecast prices for Tesla and Amazon.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK%20%7C%20spaCy-NLP-154F5B)
![VADER](https://img.shields.io/badge/VADER%20%7C%20TextBlob-Sentiment-0A7D70)
![TensorFlow](https://img.shields.io/badge/TensorFlow-GAN-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression%20%7C%20Clustering-F7931E?logo=scikitlearn&logoColor=white)

<p align="center">
  <img src="assets/tsla-closing-price.png" width="80%" alt="TSLA closing price over time">
</p>

---

## Pipeline

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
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
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class A,B,C,D c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class E,F,G,H c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class I,J,K,L,M c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class N c3
    style NLP fill:#F4F7FB,stroke:#B8C4D6,stroke-width:1px,color:#33415C
    style Sent fill:#F4F7FB,stroke:#B8C4D6,stroke-width:1px,color:#33415C
    style Price fill:#F4F7FB,stroke:#B8C4D6,stroke-width:1px,color:#33415C
```

## Notebooks

| Notebook | What it covers |
|---|---|
| `01_tweet_nlp_and_gan_price_prediction` | Full text pipeline, word clouds, four clustering methods, technical indicators and a GAN price forecaster for TSLA |
| `02_sentiment_classifier_and_price_regression` | VADER + TextBlob labelling, a trained sentiment classifier ready for an API, and a regression model for Amazon prices |
| `03_dashboard_charts` | Price vs sentiment visuals for a dashboard |
| `04_regression_model_evaluation` | Reloads the saved model and evaluates it |
| `api/sentiment_api.py` | Inference helper: cleans a new tweet with the same steps, then scores it with VADER and the saved classifier (`sentiment_classfication_model.joblib`) |

📖 **Dedicated READMEs:** [Notebook guide](notebooks/README.md) · [Sentiment API](api/README.md)

## Results

| Model | Metric | Result |
|---|---|---|
| Sentiment classifier (best of several) | Accuracy on 16,159 test tweets | **0.82** |
| Price regression with sentiment + indicators (Amazon) | RMSE / MAE (USD) | **4.80 / 3.35** |
| GAN price forecaster (Tesla) | RMSE (USD) | 13.50 |

<p align="center">
  <img src="assets/technical-indicators.png" width="85%" alt="Technical indicators: moving averages, MACD and Bollinger bands">
</p>
<p align="center"><sub>Technical indicators used as model features</sub></p>

<p align="center">
  <img src="assets/tweet-word-cloud.png" width="48%" alt="Most frequent words in stock tweets">
  <img src="assets/tweet-clusters-pca-kmeans.png" width="40%" alt="PCA and K-Means clusters of tweets">
</p>
<p align="center"><sub>Most frequent words · tweet clusters after PCA + K-Means</sub></p>

<p align="center">
  <img src="assets/actual-vs-predicted-close.png" width="70%" alt="Actual vs predicted price">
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
