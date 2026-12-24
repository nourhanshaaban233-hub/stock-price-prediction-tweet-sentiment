# 📈 Can Tweets Predict a Share Price?

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
  <img src="assets/overview-light.svg" width="480" alt="Tested on 80,793 tweets and one year of Amazon prices. Average miss for Amazon's next-day price: 3.35 dollars for the model with tweets, 3.18 dollars for simply guessing the same price as today. 82% of tweet moods matched. No gain over a simple price guess.">
</picture>
</p>

People tweet about companies all day. This project reads those tweets, scores their mood, and tests whether that helps predict the next day's share price.

- **Problem:** Tweets are messy text, and it is easy to believe they predict prices without testing it.
- **Approach:** Cleaned 80,793 tweets, scored their mood, trained a model to recognise it, then added the daily mood to a price model for Amazon.
- **Result:** The mood model gives the same label as VADER, a well-known mood scoring tool, for 82% of 16,159 test tweets. The price model misses by $3.35 on average. Guessing "same price as today" misses by $3.18, so **the tweets did not improve the forecast**.

**[Open the main notebook](notebooks/02_sentiment_classifier_and_price_regression.ipynb)** · **[See the price test](compare_with_simple_guess.py)** · [Run it yourself](#how-to-run)

*Python, NLTK, spaCy, scikit-learn, TensorFlow · Tweets and prices from September 2021 to September 2022*

---

## Results in detail

**Recognising the mood of a tweet** (16,159 test tweets, labels made by VADER)

| Model | Accuracy |
|---|---|
| **SVM** | **0.82** |
| Random Forest | 0.82 |
| Logistic Regression | 0.76 |
| Gradient Boosting | 0.67 |

The labels come from a tool, not from people. So 82% means "agrees with VADER", not "agrees with a human reader".

**Predicting Amazon's next closing price** (average miss, in dollars)

| Method | Random test days<br>(as in the notebook) | Last 47 days only<br>(closer to real use) |
|---|---|---|
| Price model with tweets | 3.35 | 2.84 |
| Same model without tweets | 3.39 | 2.83 |
| **Simple guess: same price as today** | **3.18** | **2.77** |

The simple guess wins in both tests. Run `compare_with_simple_guess.py` to get these numbers again. The notebooks also try a GAN on Tesla prices (RMSE 13.50 USD). It was not compared with a simple guess, so that number says little by itself.

## How it works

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

## A look at the data

<p align="center">
  <img src="assets/technical-indicators.png" width="85%" alt="Amazon closing price with its 7-day and 20-day moving averages">
</p>
<p align="center"><sub>Closing price and moving averages, used as inputs for the price model</sub></p>

<p align="center">
  <img src="assets/tweet-word-cloud.png" width="48%" alt="Most frequent words in stock tweets">
  <img src="assets/tweet-clusters-pca-kmeans.png" width="40%" alt="Tweets grouped by similar wording">
</p>
<p align="center"><sub>Most frequent words · tweets grouped by similar wording</sub></p>

## What I learned

- A chart where the predicted line follows the real line can still hide a useless model. A share price barely moves in one day, so "same as today" is already very close.
- Always compare a forecast with the simplest possible guess before trusting it.
- Next step: predict the *change* in price, and test only on days after the training period.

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

**Nourhan Aly El-Deweek** · [LinkedIn](https://www.linkedin.com/in/nourhan-aly-el-deweek-09853a221) · [More projects](https://github.com/nourhanshaaban233-hub)
