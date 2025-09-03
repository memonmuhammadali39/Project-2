# Spam Email / SMS Classifier
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load dataset
df = pd.read_csv("spam.csv", encoding='utf-8')

# Keep only necessary columns
df = df[['Label','Message']].copy()

# Fill missing values
df['Message'] = df['Message'].fillna('')

# Clean text function
def clean_text(text):
    text = str(text).lower()  # lowercase
    text = ''.join([c for c in text if c not in string.punctuation])  # remove punctuation
    text = ' '.join([word for word in text.split() if word not in stop_words])  # remove stopwords
    return text

df['Cleaned_Message'] = df['Message'].apply(clean_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(df['Cleaned_Message'], df['Label'], test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
y_pred_nb = nb_model.predict(X_test_vec)

# Train Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)
y_pred_lr = lr_model.predict(X_test_vec)

# Evaluation function
def evaluate(y_true, y_pred, model_name):
    print(f"--- {model_name} ---")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, pos_label='spam'))
    print("Recall:", recall_score(y_true, y_pred, pos_label='spam'))
    print("F1 Score:", f1_score(y_true, y_pred, pos_label='spam'))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\n")

evaluate(y_test, y_pred_nb, "Naive Bayes")
evaluate(y_test, y_pred_lr, "Logistic Regression")

# Save best model and vectorizer
pickle.dump(lr_model, open("spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("spam_vectorizer.pkl", "wb"))

print("✅ Model training complete! Files saved: spam_model.pkl, spam_vectorizer.pkl")
