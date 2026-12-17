from pathlib import Path
import pandas as pd
import re

PROCESSED = Path("data/processed")

# Custom list of important words/negations to keep (especially for Roman Urdu & English)
PRESERVE_WORDS = {"not", "no", "nahi", "na", "mat", "neither", "nor"}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # 1. Convert to lowercase
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    
    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    
    # 4. Normalize punctuation & numbers (optional: keep basic structure or clean symbols)
    # Keeping digits or replacing them can be useful, let's keep words and basic characters
    text = re.sub(r"[^\w\s]", " ", text)
    
    # 5. Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def process_all_files():
    files = list(PROCESSED.glob("*_processed.csv")) + list(PROCESSED.glob("*_binary.csv"))
    # Remove duplicates if glob overlaps
    files = list(set(files))

    for file_path in files:
        print(f"\nProcessing text for: {file_path.name}")
        df = pd.read_csv(file_path)
        
        # Apply cleaning to the 'message' column
        df["cleaned_message"] = df["message"].apply(clean_text)
        
        # Save back to processed folder
        output_path = PROCESSED / file_path.name
        df.to_csv(output_path, index=False)
        print(f"Saved cleaned text to {output_path.name} | Total rows: {len(df)}")

if __name__ == "__main__":
    process_all_files()
