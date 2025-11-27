import pandas as pd
import numpy as np
import hashlib
import nltk
import shap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# --- CONFIGURATION ---
USER_ID = "STU053" 
DATASET_FILE = "reviews.csv" 

# Ensure NLTK tokenizer is present
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

def compute_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()

def solve_challenge():
    print(f"--- Starting CTF for {USER_ID} ---")
    
    # [cite_start]1. Compute ID Hash [cite: 9-10]
    full_hash = compute_hash(USER_ID)
    user_hash_fragment = full_hash[:8]
    print(f"Target Hash Fragment: {user_hash_fragment}")

    # 2. Load Data
    try:
        print(f"Loading {DATASET_FILE}...")
        df = pd.read_csv(DATASET_FILE)
        # Clean column names
        df.columns = [c.strip().lower() for c in df.columns]
    except FileNotFoundError:
        print(f"Error: {DATASET_FILE} not found.")
        return

    # ==========================================
    # STEP 1: DIRECT SEARCH (FLAG1)
    # ==========================================
    print("\n--- Step 1: Scanning 'text' column for hash ---")
    
    target_book_row = None
    
    # Search strictly in the 'text' column for your hash
    for index, row in df.iterrows():
        review_text = str(row.get('text', '')).lower()
        
        # Check for hash (case-insensitive)
        if user_hash_fragment.lower() in review_text:
            target_book_row = row
            print(f"✅ MATCH FOUND at row {index}!")
            print(f"📖 Book Title: {row['title']}")
            break
            
    if target_book_row is None:
        print("❌ CRITICAL FAIL: Hash not found in 'text' column.")
        return

    # [cite_start]Generate FLAG1 [cite: 16-18]
    # First 8 non-space chars of title, hashed
    title_str = str(target_book_row['title'])
    title_clean = title_str.replace(" ", "")[:8]
    flag1 = compute_hash(title_clean)
    print(f"🚩 FLAG1: {flag1}")

    # ==========================================
    # STEP 2: FAKE REVIEW (FLAG2)
    # ==========================================
    print("\n--- Step 2: Fake Review ---")
    # FLAG2 is simply the hash itself
    print(f"🚩 FLAG2: FLAG2{{{user_hash_fragment.upper()}}}")

    # ==========================================
    # STEP 3: SHAP ANALYSIS (FLAG3)
    # ==========================================
    print("\n--- Step 3: SHAP Analysis ---")
    
    # Filter for reviews of THIS book only
    book_reviews = df[df['title'] == title_str].copy()
    print(f"Analyzing {len(book_reviews)} reviews for this book...")

    # [cite_start]Define Logic [cite: 26-27]
    superlatives = ['best', 'amazing', 'perfect', 'awesome', 'greatest', 'excellent', 'love']
    
    def tag_review(row):
        txt = str(row['text']).lower()
        # Use 'rating' column (your file has 'rating', not 'average_rating')
        try:
            rating = float(row['rating'])
        except:
            rating = 0
        
        if rating == 5.0:
            is_short = len(txt) < 100 
            has_superlative = any(s in txt for s in superlatives)
            if is_short and has_superlative:
                return 1 # Suspicious
        return 0 # Genuine

    book_reviews['label'] = book_reviews.apply(tag_review, axis=1)
    
    # Train Model
    print("Training Model...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X = vectorizer.fit_transform(book_reviews['text'].astype(str))
    y = book_reviews['label']
    
    # Handling edge case: if only 1 class exists (e.g., all Genuine), we can't train a binary classifier
    if len(y.unique()) < 2:
        print("Note: Not enough variety in this book's reviews.")
        print("Training on larger sample from full dataset...")
        sample_df = df.head(2000).copy()
        sample_df['label'] = sample_df.apply(tag_review, axis=1)
        X = vectorizer.fit_transform(sample_df['text'].astype(str))
        y = sample_df['label']

    model = LogisticRegression()
    model.fit(X, y)
    
    # SHAP
    print("Running SHAP (approx 10s)...")
    explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X)
    
    # Get top genuine words (Negative SHAP values)
    feature_names = np.array(vectorizer.get_feature_names_out())
    mean_shap_values = np.mean(shap_values, axis=0)
    
    shap_df = pd.DataFrame({
        'word': feature_names,
        'shap_value': mean_shap_values
    })
    
    top_genuine_words = shap_df.sort_values(by='shap_value', ascending=True).head(10)
    
    print("\n--- 🚩 RESULTS FOR FLAG 3 ---")
    print("Top words pushing towards GENUINE (Select top 3):")
    print(top_genuine_words[['word', 'shap_value']])
    
    print("\n---------------------------------------------------")
    print("👉 ACTION: Pick top 3 words -> word1word2word3" + USER_ID)
    print("Then run: python -c \"import hashlib; print('FLAG3: FLAG3{' + hashlib.sha256(b'YOUR_STRING').hexdigest()[:10] + '}')\"")

if __name__ == "__main__":
    solve_challenge()