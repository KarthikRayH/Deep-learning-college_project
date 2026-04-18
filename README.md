# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Step 2: Create Better Dataset (Balanced)
data = {
    'text': [
        "Win money now",
        "Free prize available",
        "Claim your reward",
        "Congratulations you won",
        "Limited time offer",
        "Get cash now",

        "Hello friend",
        "How are you",
        "Let's meet tomorrow",
        "Call me later",
        "Are you coming to class",
        "See you soon"
    ],
    'label': [1,1,1,1,1,1, 0,0,0,0,0,0]   # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# Step 3: Convert Text to Numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Step 4: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 5: Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 6: Predict
y_pred = model.predict(X_test)

# Step 7: Evaluate Model
print("----- MODEL PERFORMANCE -----")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 8: Test with New Messages
print("\n----- TESTING NEW MESSAGES -----")

test_messages = [
    "Free money offer just for you",
    "Hey, are you coming to class?",
    "Congratulations! You won a prize",
    "Let's study together"
]

test_data = vectorizer.transform(test_messages)
predictions = model.predict(test_data)

for msg, pred in zip(test_messages, predictions):
    if pred == 1:
        print(f"{msg} → Spam ❌")
    else:
        print(f"{msg} → Not Spam ✅")
