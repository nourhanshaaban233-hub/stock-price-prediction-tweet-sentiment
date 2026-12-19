# 💬 Tweet Sentiment API

**Type any tweet and get its sentiment from two models side by side:** the VADER lexicon and the trained classifier from notebook 02. The tweet is cleaned exactly as the training data was, so the model sees what it learned from.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-VADER-154F5B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-joblib%20model-F7931E?logo=scikitlearn&logoColor=white)

---

## Request flow

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontFamily':'Segoe UI, Inter, Helvetica, Arial, sans-serif','fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
sequenceDiagram
    actor U as User
    participant P as preprocess_user_input
    participant V as VADER
    participant T as TF-IDF vectoriser
    participant M as Saved classifier
    U->>P: "TSLA to the moon 🚀 https://..."
    P->>P: lower case · strip URLs, @, # ·<br/>remove symbols · tokens · stop words · lemmas
    P->>V: cleaned text
    V-->>U: Positive / Neutral / Negative<br/>(compound ≥ 0.05 / between / ≤ −0.05)
    P->>T: cleaned text
    T->>M: 1,000-feature vector
    M-->>U: Predicted label
```

## Files it needs

| File | Comes from |
|---|---|
| `train_procssed.csv` | Notebook 02: cleaned training tweets, used to fit the same TF-IDF vocabulary |
| `sentiment_classfication_model.joblib` | Notebook 02: the saved classifier |

## Run

```bash
pip install nltk scikit-learn pandas joblib
python -m nltk.downloader punkt stopwords wordnet vader_lexicon
python sentiment_api.py
```

## Next step

Wrap `preprocess_user_input` and both predictors in a **FastAPI** endpoint (`POST /sentiment`) and save the fitted vectoriser with the model, so it doesn't need the training CSV at start-up.

---

[← Back to the project](../README.md) · **Nourhan Aly El-Deweek**
