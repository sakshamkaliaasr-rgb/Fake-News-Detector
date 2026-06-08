import pickle

# Load saved model
with open("models/fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load saved vectorizer
with open("models/vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# User input
news = input("Enter a news article: ")

# Convert text
news_vector = vectorizer.transform([news])

# Predict
prediction = model.predict(news_vector)

if prediction[0] == 0:
    print("Prediction: FAKE NEWS")
else:
    print("Prediction: REAL NEWS")