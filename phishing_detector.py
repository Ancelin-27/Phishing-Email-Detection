import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("emails.csv")

# Remove completely empty rows
data = data.dropna(how="all")

# If first row contains headers inside the data, remove it
if str(data.iloc[0, 0]).upper() == "S.NO":
    data = data.iloc[1:]

# Select TEXT and LABEL columns
data = data.iloc[:, [1, 2]]

# Rename columns
data.columns = ["text", "label"]

# Convert label column to integer
data["label"] = pd.to_numeric(data["label"])

# Features and labels
X = data["text"]
y = data["label"]

# Convert text to numerical features
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Test new emails
while True:
    email = input("\nEnter Email Text (type 'exit' to quit): ")

    if email.lower() == "exit":
        break

    email_vector = vectorizer.transform([email])

    prediction = model.predict(email_vector)

    if prediction[0] == 1:
        print("Result: PHISHING EMAIL")
    else:
        print("Result: SAFE EMAIL")