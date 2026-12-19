import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk import download
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump, load
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
download('vader_lexicon') 


    
train = pd.read_csv("train_procssed.csv")
train['processed_text'] = train['processed_text'].fillna('')

vectorizer = TfidfVectorizer(max_features=1000) 
X = vectorizer.fit_transform(train['processed_text'])

model_path = 'sentiment_classfication_model.joblib'
model_loaded = load(model_path)


def preprocess_user_input (tweet):
    # Lowercase
    tweet = tweet.lower()

    # Remove URLs, mentions, and hashtags
    tweet = re.sub(r"http\S+|www\S+|https?://\S+|#\S+|@\S+", '', tweet)

    # Remove special characters and numbers
    tweet = re.sub(r'\W', ' ', tweet)

    # Tokenization
    tokens = word_tokenize(tweet)

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]

    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    
    text = ' '.join(lemmatized_tokens)

    print("the preprocessed text : ")
    print(text)
    return text






sia = SentimentIntensityAnalyzer()
# Function to calculate sentiment scores and return label 
def predict_sentiment_vader(text):
    # Obtain polarity scores using VADER
    sentiment_scores = sia.polarity_scores(text)
    if sentiment_scores['compound'] >= 0.05:
        return 'Positive'
    elif sentiment_scores['compound'] <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'
    


# take input 
text = input("Please enter your text to know the overall sentiment : ")

# preprocess input 
processed_text=preprocess_user_input (text)

# predict with vader the processed 
print("sentiment classfication by Vader is ",predict_sentiment_vader(processed_text))

# Quantify processed input text 
# Create the TfidfVectorizer and transform the data
X = vectorizer.transform([processed_text])

# predict with pretrained model (RandomForest)
print("sentiment classfication by trained RandomForest is ",model_loaded.predict (X))

