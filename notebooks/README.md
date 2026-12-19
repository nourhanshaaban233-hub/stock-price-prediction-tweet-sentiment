# 📒 Stock Prediction · Notebook Guide

How the four notebooks fit together, from raw tweets to a price forecast and a dashboard.

![NLP](https://img.shields.io/badge/NLP-NLTK%20%7C%20spaCy-154F5B)
![Sentiment](https://img.shields.io/badge/Sentiment-VADER%20%7C%20TextBlob-0A7D70)
![Models](https://img.shields.io/badge/Models-Regression%20%7C%20GAN-FF6F00)

---

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    TW[(stock_tweets.csv)] --> N1
    PR[(stock_yfinance_data.csv)] --> N1
    N1[01 · NLP + clustering +<br/>GAN for TSLA] --> N2[02 · Sentiment classifier +<br/>AMZN regression]
    N2 -->|train_procssed.csv ·<br/>model.joblib| API[api/ sentiment API]
    N2 -->|predictData.csv| N4[04 · Reload & evaluate<br/>the saved model]
    N2 --> N3[03 · Dashboard charts]
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class TW c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class N1 c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class PR c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class N2 c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class API c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class N4 c5
    classDef c6 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class N3 c6
```

## 01 · Tweet NLP & GAN price prediction (TSLA)

The largest notebook (200 cells), in four parts:

| Part | Steps |
|---|---|
| **Text cleaning** | Mentions and hashtags, contractions, lower case, punctuation, special characters, URLs, words with digits, gibberish words |
| **Language features** | Tokenisation, stop words, lemmatisation, POS tags, named entities (spaCy), n-grams, TF-IDF, co-occurrence, word clouds |
| **Clustering** | K-Means, PCA, Fuzzy C-Means (`skfuzzy`) and hierarchical clustering of tweets |
| **Price model** | Daily sentiment joined with MA7, MA20, MACD and Bollinger bands, then a **GAN** (generator + discriminator) forecasting TSLA's close. **RMSE 13.50 USD** |

<p align="center">
  <img src="../assets/tweet-clusters-pca-kmeans.png" width="45%" alt="Tweet clusters">
  <img src="../assets/technical-indicators.png" width="50%" alt="Technical indicators">
</p>

## 02 · Sentiment classifier & price regression (AMZN)

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    T[Tweets] --> C[Emojis → text · strip non-text ·<br/>normalise · tokens · stop words · lemmas]
    C --> L[Label with VADER<br/>+ TextBlob]
    L --> V[TF-IDF 1,000 features]
    V --> M[Compare classifiers<br/>best → saved with joblib]
    M --> ACC[Accuracy 0.82<br/>on 16,159 test tweets]
    L --> J[Daily sentiment +<br/>Amazon prices]
    J --> R[Regression<br/>RMSE 4.80 · MAE 3.35 USD]
    classDef c0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class T,R c0
    classDef c1 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class C c1
    classDef c2 fill:#FCE3DA,stroke:#E07A5F,stroke-width:1.5px,color:#6B2A17
    class L c2
    classDef c3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class V c3
    classDef c4 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class M c4
    classDef c5 fill:#FBE0EC,stroke:#C2477D,stroke-width:1.5px,color:#5E1638
    class ACC c5
    classDef c6 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class J c6
```

## 03 · Dashboard charts

Bar, card, line and scatter visuals of price against sentiment, ready to rebuild in Power BI or a web dashboard.

## 04 · Regression model evaluation

Reloads the saved regression model and scores it on `predictData.csv`, confirming the same **RMSE 4.80 / MAE 3.35**, so the saved model can be trusted.

---

[← Back to the project](../README.md) · [Sentiment API →](../api/README.md) · **Nourhan Aly El-Deweek**
