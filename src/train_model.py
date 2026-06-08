import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load data
fake_news = pd.read_csv("data/Fake.csv")
true_news = pd.read_csv("data/True.csv")

# Add labels
fake_news["label"] = 0
true_news["label"] = 1

# Combine datasets
news = pd.concat([fake_news, true_news])

# Features and labels
X = news["text"]
y = news["label"]

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
with open("models/fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save vectorizer
with open("models/vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("Model and vectorizer saved successfully!")