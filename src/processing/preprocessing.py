import json
import os
import random
import re
from collections import Counter
import urllib.request
import nltk
from nltk.corpus import stopwords as nltk_stopwords


INPUT = "data/raw/books.jsonl"
OUTPUT = "data/processed/processed.jsonl"

REMOVE_STOPWORDS = True
MIN_LENGTH_TOKEN = 2       
MIN_TOKENS = 100           
TEST_SIZE = 1/3            # 1/3 for testing, 2/3 for training
SEED = 42


BASE_STOPWORDS = """
من في على الى إلى عن مع هذا هذه هذان هاتان ذلك تلك هؤلاء أولئك اولئك هنا هناك هنالك
الذي التي الذين اللذان اللتان اللاتي اللائي ما ماذا متى أين اين كيف لماذا هل
أن ان إن أنّ إنّ إنه إنها أنه أنها أنهم إنهم كان كانت كانوا كنت كنا يكون تكون يكن تكن
لم لن لا ليس ليست ليسوا قد لقد ثم أو او أم بل لكن لكنّ لكنه لكنها ولكن ولو وما ومن وهو وهي
إذا اذا إذ اذ حتى بعد قبل بين عند عندما حيث كل بعض أي اي غير سوى دون خلال منذ مثل نحو
فوق تحت أمام وراء حول عليه عليها عليهم عليهما إليه إليها إليهم منه منها منهم فيه فيها فيهم
به بها بهم له لها لهم لهما هو هي هم هن هما أنت انا أنا نحن أنتم أنتن
كما كذلك لذلك هكذا الآن الان اليوم أيضا ايضا فقط جدا كثير كثيرا قليل
ربما لعل ليت كلا كلتا أحد احد إحدى احدى نفس ذات ذو ذوو عدة
يا أيها أيتها إلا الا إنما انما أما اما لو لولا سوف كي لكي
قال قالت يقول وقد وهو وهي وكان وفي ومن وعلى والى وإلى وأن وان وما ولا ولم ولن وقال
فقد فهو فهي فكان فإن فان فما فلا فلم
عن عنه عنها عنهم منذ لدى لدي لديه لديها ضد عبر بدون
""".split()


DIACRITICS_PATTERN = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
ARABIC_TOKENIZER = re.compile(r"[\u0621-\u064A]+")

def clean_text(text):
    # Remove diacritics and Tatweel
    text = DIACRITICS_PATTERN.sub('', text)
    text = text.replace('ـ', '')
    
    # Remove everything except Arabic letters and spaces
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
    
    # Normalize letters
    text = re.sub(r'[أإآٱ]', 'ا', text)
    text = text.replace('ئ', 'ي').replace('ى', 'ي').replace('ی', 'ي').replace('ے', 'ي')
    text = text.replace('ؤ', 'و')
    text = text.replace('ة', 'ه')
    text = text.replace('ک', 'ك').replace('ہ', 'ه').replace('ھ', 'ه')
    
    return re.sub(r'\s+', ' ', text).strip()


def build_stopwords():
    # Verify if NLTK data is available
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        
    nltk_arabic = set(nltk_stopwords.words('arabic'))
    
    # Fetch the comprehensive list from GitHub
    github_url = "https://raw.githubusercontent.com/mohataher/arabic-stop-words/master/list.txt"
    try:
        print("Fetching comprehensive stopword list from GitHub...")
        with urllib.request.urlopen(github_url) as response:
            github_stopwords_text = response.read().decode('utf-8')
            # The file contains words separated by spaces and newlines
            github_stopwords = set(github_stopwords_text.split())
            print(f"Successfully loaded {len(github_stopwords)} words from GitHub.")
    except Exception as e:
        print(f"Warning: Could not download GitHub stopwords ({e}). Continuing with NLTK and Custom only.")
        github_stopwords = set()
    
    # Combine all sources
    combined_words = set(BASE_STOPWORDS) | nltk_arabic | github_stopwords
    
    # Clean the stopwords so they match the cleaned tokens
    cleaned_stopwords = set()
    for word in combined_words:
        c_word = clean_text(word)
        if c_word:
            cleaned_stopwords.add(c_word)
            
    print(f"Total unique cleaned stopwords: {len(cleaned_stopwords)}")
    return cleaned_stopwords

STOPWORDS = build_stopwords() if REMOVE_STOPWORDS else set()


def preprocess(doc):
    doc = clean_text(doc)
    tokens = ARABIC_TOKENIZER.findall(doc)
    tokens = [t for t in tokens if len(t) >= MIN_LENGTH_TOKEN]
    
    if REMOVE_STOPWORDS:
        tokens = [t for t in tokens if t not in STOPWORDS]
        
    return tokens


def split_train_test(books):
    per_theme = {}
    for book in books: 
        per_theme.setdefault(book["theme"], []).append(book["id"])
        
    rng = random.Random(SEED)
    split = {}
    
    for theme, ids in per_theme.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * TEST_SIZE)) 
        
        for book_id in ids[:n_test]:
            split[book_id] = "test"
        for book_id in ids[n_test:]:
            split[book_id] = "train"
            
    return split


def main():
    books = []
    with open(INPUT, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                books.append(json.loads(line))
                
    print(f"Processing {len(books)} books...")
    split = split_train_test(books)
    results = []
    
    for book in books:
        tokens = preprocess(book.get("text", ""))
        
        if len(tokens) == 0:
            status = "empty"
        elif len(tokens) < MIN_TOKENS:
            status = "too_short"
        else: 
            status = "ok"
        
        line = {k: v for k, v in book.items() if k != "text"}
        line.update({
            "split": split[book["id"]], 
            "text_clean": " ".join(tokens), 
            "tokens": tokens,
            "n_tokens": len(tokens), 
            "status": status
        })
        results.append(line)
        
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as file:
        for line in results:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
                
    print(f"\n{len(results)} Books written to {OUTPUT}")
    print("Statuses:", dict(Counter(r["status"] for r in results)))
    
    frequents = Counter(t for r in results if r["split"] == "train" for t in r["tokens"]).most_common(10)
    print("Top 10 most frequent tokens (Train only): ", [mot for mot, _ in frequents])
    
if __name__ == "__main__":
    main()