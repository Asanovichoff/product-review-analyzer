# Train and Save Model for Product Review Analyzer

import numpy as np
import pandas as pd
import re
import nltk
import ssl
import pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# SSL fix for NLTK downloads
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('stopwords', quiet=True)

def preprocess_text(text, ps, stopwords_set):
    """
    Clean and preprocess a single review text
    """
    # Remove non-alphabetic characters
    review = re.sub('[^a-zA-Z]', ' ', text)
    # Convert to lowercase
    review = review.lower()
    # Split into words
    review = review.split()
    # Stem and remove stopwords
    review = [ps.stem(word) for word in review if word not in stopwords_set]
    # Join back to string
    return ' '.join(review)

def train_and_save_model(data_path='review.tsv'):
    """
    Train the sentiment analysis model and save it
    """
    print("Loading dataset...")
    dataset = pd.read_csv(data_path, delimiter='\t', quoting=3)
    print(f"Loaded {len(dataset)} reviews")
    
    # Initialize preprocessing tools
    ps = PorterStemmer()
    all_stopwords = set(stopwords.words('english'))
    all_stopwords.discard('not')  # Keep 'not' as it's important for sentiment
    
    print("Preprocessing reviews...")
    corpus = []
    for i in range(len(dataset)):
        cleaned_review = preprocess_text(dataset['Review'][i], ps, all_stopwords)
        corpus.append(cleaned_review)
    
    print("Creating Bag of Words model...")
    cv = CountVectorizer(max_features=1500)
    X = cv.fit_transform(corpus).toarray()
    y = dataset.iloc[:, -1].values
    
    print("Splitting dataset into train/test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)
    
    print("Training Naive Bayes classifier...")
    classifier = MultinomialNB()
    classifier.fit(X_train, y_train)
    
    # Evaluate model
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    y_pred = classifier.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.2%}")
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    # Save the model and vectorizer
    print("\nSaving model and vectorizer...")
    with open('sentiment_model.pkl', 'wb') as f:
        pickle.dump(classifier, f)
    
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(cv, f)
    
    with open('preprocessing_tools.pkl', 'wb') as f:
        pickle.dump({'stemmer': ps, 'stopwords': all_stopwords}, f)
    
    print("\n✓ Model saved successfully!")
    print("  - sentiment_model.pkl")
    print("  - vectorizer.pkl")
    print("  - preprocessing_tools.pkl")
    
    return classifier, cv, accuracy

if __name__ == "__main__":
    train_and_save_model()

