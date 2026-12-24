# How tweets and prices were tested

This guide shows how messy tweets become a mood score, and how we tested if the mood helps to predict a price. There is no code here, only diagrams and tables.

[Back to the project](README.md)

---

## 1. Architecture

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    A["<b>Tweets</b><br/>80,793"]
    B["<b>Clean</b><br/>Text only"]
    C["<b>Mood score</b><br/>−1 to 1"]
    D["<b>Daily prices</b><br/>Yahoo Finance"]
    E["<b>Join by day</b><br/>Prices, averages<br/>and mood"]
    F["<b>Models</b><br/>Next closing price"]
    O["<b>Compare</b><br/>with a simple guess"]
    A --> B --> C --> E
    D --> E
    E --> F --> O
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class A,D k0
    classDef k1 fill:#FDF1D2,stroke:#C98A0B,stroke-width:1.5px,color:#5C3E00
    class B k1
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class C,E k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class F k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class O k4
```

## 2. Tweets: input to mood

| Step | Input | What happens | Rule | Output |
|---|---|---|---|---|
| **1. Clean** | Tweet | Names, links, signs and numbers go out. Short forms are written in full. Emojis become words. Spelling is corrected | Same steps for every tweet | Clean text |
| **2. Words** | Clean text | Split into words, remove small words, use the basic form | *bought* becomes *buy* | List of words |
| **3. Look deeper** | List of words | Word types, names, common pairs, important words | - | Charts and tables |
| **4. Mood** | Tweet text | VADER gives a score from −1 to 1 | Above 0.05 positive, below −0.05 negative, between them neutral | Label |
| **5. Learn the mood** | Text and label | Four models learn from the 1,000 most useful words | 80% to learn, 20% to test | SVM: 82% same as VADER |

## 3. Groups of similar tweets

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Words</b><br/>TF-IDF: rare words<br/>weigh more"]
    S1["<b>Make smaller</b><br/>PCA keeps 95%<br/>of the information"]
    S2["<b>Group</b><br/>K-Means, fuzzy C-means<br/>hierarchical"]
    S3["<b>Output</b><br/>Groups and charts"]
    S0 --> S1 --> S2 --> S3
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S2 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S3 k4
```

## 4. Prices: input to forecast

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Day</b><br/>Open, high, low<br/>volume"]
    S1["<b>Add signals</b><br/>Averages of 7 and 20<br/>days, trend signals"]
    S2["<b>Add mood</b><br/>Average of the day"]
    S3["<b>Linear regression</b><br/>9 inputs"]
    S4["<b>Output</b><br/>Closing price of<br/>the next day"]
    S0 --> S1 --> S2 --> S3 --> S4
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1,S2 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S3 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S4 k4
```

| Signal | Calculation | Meaning |
|---|---|---|
| MA7, MA20 | Average closing price of the last 7 or 20 days | Short and longer trend |
| MACD | Difference of two moving averages | Is the trend getting stronger? |
| Bands | 20-day average ± 2 × the spread | Is the price unusually high or low? |
| EMA | Average where new days weigh more | Fast trend |

## 5. The second experiment: two networks

On Tesla prices, two networks work against each other (a GAN):

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>5 days</b><br/>Prices, signals, mood"]
    S1["<b>Generator</b><br/>5 LSTM layers<br/>invent the next price"]
    S2["<b>Discriminator</b><br/>Is this price real<br/>or invented?"]
    S3["<b>Both learn</b><br/>from the answer"]
    S4["<b>Next price</b><br/>"]
    S0 --> S1 --> S2 --> S3 --> S4
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S1,S3 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S2 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S4 k4
```

## 6. The honest test

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'basis','htmlLabels':true},'themeVariables':{'fontSize':'14px','primaryColor':'#D7F2EE','primaryBorderColor':'#0A7D70','primaryTextColor':'#053B35','secondaryColor':'#E4E1FA','secondaryBorderColor':'#5A48C2','secondaryTextColor':'#2A1F72','tertiaryColor':'#FDF1D2','tertiaryBorderColor':'#C98A0B','tertiaryTextColor':'#5C3E00','lineColor':'#7A8BA0','clusterBkg':'#F4F7FB','clusterBorder':'#B8C4D6','edgeLabelBackground':'#FFFFFF','actorBkg':'#D7F2EE','actorBorder':'#0A7D70','actorTextColor':'#053B35','signalColor':'#5A6B80','noteBkgColor':'#FDF1D2','noteBorderColor':'#C98A0B','labelBoxBkgColor':'#E4E1FA','cScale0':'#0A7D70','cScale1':'#5A48C2','cScale2':'#E07A5F','cScale3':'#2C62A0','cScale4':'#C98A0B','cScale5':'#C2477D','cScale6':'#4C8A2B','cScale7':'#0E9AA7','cScaleLabel0':'#ffffff','cScaleLabel1':'#ffffff','cScaleLabel2':'#ffffff','cScaleLabel3':'#ffffff','cScaleLabel4':'#ffffff','cScaleLabel5':'#ffffff','cScaleLabel6':'#ffffff','cScaleLabel7':'#ffffff'}}}%%
flowchart LR
    S0["<b>Same test days</b><br/>"]
    S1["<b>Three guesses</b><br/>Model with mood<br/>Model without mood<br/>Same price as today"]
    S2["<b>Average miss</b><br/>in dollars"]
    S3["<b>Result</b><br/>3.35 · 3.39 · 3.18<br/>The simple guess wins"]
    S0 --> S1 --> S2 --> S3
    classDef k0 fill:#D7F2EE,stroke:#0A7D70,stroke-width:1.5px,color:#053B35
    class S0 k0
    classDef k2 fill:#E4E1FA,stroke:#5A48C2,stroke-width:1.5px,color:#2A1F72
    class S2 k2
    classDef k3 fill:#DCEBFB,stroke:#2C62A0,stroke-width:1.5px,color:#12345C
    class S1 k3
    classDef k4 fill:#E2F4D8,stroke:#4C8A2B,stroke-width:1.5px,color:#24451A
    class S3 k4
```

A model is useful only if it is better than the simplest guess. This one is not, and the project says so.

## 7. Libraries and functions

| Library | Functions | Used here for |
|---|---|---|
| NLTK | `word_tokenize` `stopwords` `pos_tag` `SentimentIntensityAnalyzer` | Words, word types and the VADER mood |
| spaCy, TextBlob | `load` `correct` `sentiment` | Basic forms, spelling, second mood score |
| emoji, contractions | `demojize` `fix` | Emojis and short forms to words |
| scikit-learn | `TfidfVectorizer` `PCA` `KMeans` | Weights, smaller data, groups |
| scikit-learn | `LogisticRegression` `SVC` `GradientBoostingClassifier` `RandomForestClassifier` | Mood models |
| pandas | `groupby` `join` `rolling` `ewm` `shift` | Daily mood, join by day, signals, next day |
| scikit-learn | `LinearRegression` `mean_absolute_error` | Price model and its miss |
| TensorFlow | `LSTM` `Conv1D` `GradientTape` | The two networks |
| joblib | `dump` `load` | Save and open the models |

## 8. Limits

- The labels come from a tool, not from people.
- In the first notebook, signs are removed before names and links. Those two steps then find less than they should. The order should change.
- The notebook splits the days at random. The extra test on the last 47 days is closer to real use.
- This is a study project, not investment advice.

---

[Back to the project](README.md)
