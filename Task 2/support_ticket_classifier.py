# ============================================
# ADVANCED Support Ticket Classification System
# With Model Comparison & Confusion Matrix
# ============================================

import pandas as pd
import numpy as np
import re
import string
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ------------------------------
# 1. Load Dataset
# ------------------------------
df = pd.read_csv("tickets.csv")

print("\nDataset Loaded Successfully!")
print(df.head())

# ------------------------------
# 2. Combine Text Columns
# ------------------------------
df['text'] = df['Ticket Subject'].astype(str) + " " + df['Ticket Description'].astype(str)

df = df.dropna(subset=['text', 'Ticket Type', 'Ticket Priority'])
df = df.reset_index(drop=True)

print("\nAfter cleaning missing values:")
print("Total Rows:", len(df))

# ------------------------------
# 3. Text Cleaning
# ------------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

df['clean_text'] = df['text'].apply(clean_text)

print("\nText Cleaning Completed!")

# ------------------------------
# 4. TF-IDF with Bigrams
# ------------------------------
vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1,2))
X = vectorizer.fit_transform(df['clean_text'])

# ------------------------------
# 5. Train-Test Split
# ------------------------------
X_train, X_test, y_train_type, y_test_type = train_test_split(
    X, df['Ticket Type'], test_size=0.2, random_state=42
)

# ------------------------------
# 6. Model 1: Logistic Regression
# ------------------------------
lr_model = LogisticRegression(max_iter=2000)
lr_model.fit(X_train, y_train_type)

lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test_type, lr_pred)

print("\n===== LOGISTIC REGRESSION RESULTS =====")
print("Accuracy:", lr_accuracy)
print(classification_report(y_test_type, lr_pred))

# ------------------------------
# 7. Model 2: Naive Bayes
# ------------------------------
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train_type)

nb_pred = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test_type, nb_pred)

print("\n===== NAIVE BAYES RESULTS =====")
print("Accuracy:", nb_accuracy)
print(classification_report(y_test_type, nb_pred))

# ------------------------------
# 8. Confusion Matrix (Best Model)
# ------------------------------
best_model = nb_model if nb_accuracy > lr_accuracy else lr_model
best_pred = nb_pred if nb_accuracy > lr_accuracy else lr_pred

cm = confusion_matrix(y_test_type, best_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=best_model.classes_,
            yticklabels=best_model.classes_)
plt.title("Confusion Matrix - Ticket Type")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ------------------------------
# 9. PRIORITY CLASSIFICATION (Naive Bayes)
# ------------------------------
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X, df['Ticket Priority'], test_size=0.2, random_state=42
)

priority_model = MultinomialNB()
priority_model.fit(X_train_p, y_train_p)

priority_pred = priority_model.predict(X_test_p)

print("\n===== PRIORITY CLASSIFICATION RESULTS =====")
print("Accuracy:", accuracy_score(y_test_p, priority_pred))
print(classification_report(y_test_p, priority_pred))

# ------------------------------
# 10. Test New Ticket
# ------------------------------
print("\n===== TEST WITH NEW TICKET =====")
new_ticket = input("Enter a support ticket description: ")

cleaned = clean_text(new_ticket)
vectorized = vectorizer.transform([cleaned])

predicted_type = best_model.predict(vectorized)[0]
predicted_priority = priority_model.predict(vectorized)[0]

print("\nPredicted Ticket Type:", predicted_type)
print("Predicted Priority:", predicted_priority)

print("\nAdvanced System Ready!")