import re
import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import classification_report

"""
Auhtor: Evan Quinn
317 NLP Sentiment Analysis Project (Only Airline Tweet Analysis)
"""

"""
Clean tweet text by removing links, @s, hashtags,
special characters, and converting text to lowercase.
"""
def clean_tweet(tweet: str) -> str:
    tweet = re.sub(r"http\S+|@\S+|#\S+", "", str(tweet))
    tweet = re.sub(r"[^a-zA-Z\s]", "", tweet)
    return tweet.lower().strip()

"""
Classify text sentiment as positive, negative, or neutral using VADER.
"""
def get_sentiment(text: str, analyzer: SentimentIntensityAnalyzer) -> str:
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"

"""
Plot distribution of sentiment labels.
"""
def plot_sentiment_distribution(series: pd.Series) -> None:

    series.value_counts().plot(
        kind="bar",
        title="Sentiment Analysis of Airline Tweets"
    )
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Tweets")
    plt.tight_layout()
    plt.show()

"""
Load airline tweets, preprocess text, classify sentiment using VADER,
and evaluate predictions against prelabeled data.
"""
def analyze_airline_tweets(file_path: str) -> None:
    df = pd.read_csv(file_path)
    analyzer = SentimentIntensityAnalyzer()

    df["clean_text"] = df["text"].apply(clean_tweet)
    df["predicted_sentiment"] = df["clean_text"].apply(
        lambda text: get_sentiment(text, analyzer)
    )
    df["true_sentiment"] = df["airline_sentiment"].str.lower()

    print("Sentiment Distribution:")
    print(df["predicted_sentiment"].value_counts())

    print("\nClassification Report:")
    print(classification_report(df["true_sentiment"], df["predicted_sentiment"]))

    plot_sentiment_distribution(df["predicted_sentiment"])

def main() -> None:
    analyze_airline_tweets("Tweets.csv")


if __name__ == "__main__":
    main()
