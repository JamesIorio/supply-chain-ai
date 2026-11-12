from pathlib import Path
import pandas as pd
import spacy
import re

"""
Python file for pre-processing GMRID_v3-train.csv.
GMRID_v3-train.csv already contains a pre-processed column (Details_cleaned), but we'll be pre-processing in this file:
1. Headline
2. Details
3. Headline_Details
Details_cleaned, from my inspection, seems to only clean Headline_Details.
I could not find any information on how Headline_Details was pre-processed to create Headline_Details, hence why this is necessary.
Furtheromre, it might be a good idea to process Headline and Details separately as opposed to together, hence why we're processing all three columns instead of solely Headline_Details.
Side note, I'm going back to camel case because I like it. I'll keep the underscores for the CSV though.
"""

# File locations, directories, input file (GMRID_v3-train.csv), and output file name + location
REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = REPO_ROOT / "data" / "raw" / "GMRID"
OUTPUT_DIR = REPO_ROOT / "data" / "processed"
INPUT_FILE = INPUT_DIR / "GMRID_v3-train.csv"
OUTPUT_FILE = OUTPUT_DIR / "GMRID_v3-train_pre-processed.csv"

# Exclusions when removing stop words b/c it might be nice to have them & Columns to pre-process!
exclusions = {"no", "not", "nor", "never", "none", "nothing", "nowhere", "neither", "nobody", "non", "n't", "without"}
columns = ["Headline", "Details", "Headline_Details"]


# Pre-processing function
def preprocess(doc):
    """
    Need to remove stop words, punctuation, and lemmatize everything.
    doc is a spaCy Doc object. Uhhh yeah, it's just here to speed up processing and whatnot.
    """
    words = [] # starting empty, gonna add words as we need and as modified
    for token in doc: # tokens are words, punctuation, whitespace, and other stuff in the doc.
        # normalized form of word (e.g. "n't" -> "not")
        norm = token.norm_.lower()
        
        # exclude if it's puncutation or a space
        if token.is_punct or token.is_space: 
            continue

        # if it's a stop word AND not in our exclusions, then exclude
        if token.is_stop and norm not in exclusions:
            continue

        # lowercase, then lemmatize, then... probably get rid of punctuation just in case token contains punctuation
        word = norm if norm in exclusions else token.lemma_.lower()
        word = ''.join(char for char in word if char.isalnum()) # side note, we're preserving numbers.

        # appending!
        if word: words.append(word)

    return ' '.join(words) # string of words separated by commas.

# Dataset time + spacy  
df = pd.read_csv(INPUT_FILE, 
                 dtype=str, 
                 keep_default_na=False
                )
nlp = spacy.load("en_core_web_sm",
                 disable=["parser", "ner"]
                )

# Pre-processing time
for column in columns:
    print(f"Handling pre-processing for {column}.")
    preprocessed = [preprocess(doc) for doc in nlp.pipe(df[column], batch_size=256)] # 1000 is default
    pos = df.columns.get_loc(column)+1
    df.insert(pos, f"PP_{column}", preprocessed)

# Saving pre-processed dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)
print(f"Pre-processing complete, dataset saved to {OUTPUT_FILE}!")
