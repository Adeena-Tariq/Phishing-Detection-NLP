from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

PROCESSED = Path("data/processed")
MODELS = Path("models")
MODELS.mkdir(parents=True, exist_ok=True)

def extract_features():
    # Let's use Dataset A processed for our initial model pipeline
    file_path = PROCESSED / "dataset_a_processed.csv"
    print(f"Loading data from {file_path.name}...")
    
    df = pd.read_csv(file_path)
    
    # Fill any empty messages just in case
    df["cleaned_message"] = df["cleaned_message"].fillna("")
    
    # Initialize TF-IDF Vectorizer
    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    
    # Fit and transform the text messages
    X = vectorizer.fit_transform(df["cleaned_message"])
    y = df["label"]
    
    print(f"Feature matrix shape: {X.shape}")
    
    # Save the vectorizer for later use in our app
    vectorizer_path = MODELS / "tfidf_vectorizer.pkl"
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Saved TF-IDF vectorizer to {vectorizer_path}")

if __name__ == "__main__":
    extract_features()
