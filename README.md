Support Ticket Classification & Prioritization System

Machine Learning Task 2 – Future Interns (2026)

---

## 📌 Project Overview

This project builds an end-to-end Machine Learning system that automatically:

- Classifies customer support tickets into categories
- Predicts ticket priority levels
- Helps businesses improve response time and operational efficiency

Instead of manually sorting tickets, this system uses Natural Language Processing (NLP) and Machine Learning to automate the process.

---

## 🎯 Objective

To design a decision-support system that:

- Reads customer ticket text
- Identifies ticket type (e.g., Billing, Technical Issue, Refund, etc.)
- Predicts urgency level (Critical, High, Medium, Low)
- Improves ticket routing and SLA management

---

## 🛠 Technologies Used

- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Multinomial Naive Bayes
- Matplotlib & Seaborn (for visualization)

---

## 🧠 Machine Learning Pipeline

1. Data Loading
2. Text Preprocessing
   - Lowercasing
   - Stopword removal
   - Punctuation cleaning
3. Feature Extraction using TF-IDF (Unigrams + Bigrams)
4. Model Training
   - Logistic Regression
   - Naive Bayes
5. Model Evaluation
   - Accuracy
   - Precision
   - Recall
   - F1-Score
6. Confusion Matrix Visualization
7. Real-time Ticket Prediction

---

## 📊 Model Performance

### Ticket Type Classification
- Accuracy: ~19–30% (depending on model)

### Priority Classification
- Accuracy: ~27–35%

Performance varies due to balanced multi-class dataset and overlapping vocabulary.

---

## 🏢 Business Impact

This system helps organizations:

- Automatically route tickets to correct departments
- Prioritize urgent issues
- Reduce manual sorting effort
- Improve response time
- Enhance customer satisfaction
- Scale support operations efficiently

---

## 🧪 Example Prediction

Input:
```
The app crashes whenever I try to upload a file.
```

Output:
```
Predicted Ticket Type: Technical issue
Predicted Priority: High
```

---

## 📂 Project Structure

```
Task 2/
│
├── support_ticket_classifier.py
├── tickets.csv
├── result.png
├── output.png
└── README.md
```

---

## 🔮 Future Improvements

- Hyperparameter tuning (GridSearchCV)
- Deep Learning models (LSTM / Transformers)
- Deployment using Streamlit
- API integration for real-time ticket processing
- Class imbalance handling

---

## 👨‍💻 Author

Alen Saijo  
Machine Learning Internship – 2026  

---

## ⭐ Why This Project Matters

This project demonstrates:

- Real-world NLP application
- Operational machine learning
- Multi-class classification
- Model evaluation & comparison
- Business problem-solving approach

It moves beyond academic datasets and focuses on practical automation used in SaaS and IT support environments.
