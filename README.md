# Deep-learning-college_project
#Spam mail classsifier


# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Step 2: Create Dataset
data = {
    'text': [
        "Win money now",
        "Hello friend",
        "Free offer available",
        "How are you doing",
        "Claim your prize now",
        "Let's meet tomorrow",
        "Congratulations you won",
        "Call me later"
    ],
    'label': [1, 0, 1, 0, 1, 0, 1, 0]   # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# Step 3: Convert Text to Numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Step 4: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 5: Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 6: Check Accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Step 7: Test with New Messages
test_messages = [
    "Free money offer just for you",
    "Hey, are you coming to class?",
    "Congratulations! You won a prize",
    "Let's study together"
]

test_data = vectorizer.transform(test_messages)
predictions = model.predict(test_data)

# Step 8: Display Results
for msg, pred in zip(test_messages, predictions):
    if pred == 1:
        print(f"'{msg}' → Spam ❌")
    else:
        print(f"'{msg}' → Not Spam ✅")
