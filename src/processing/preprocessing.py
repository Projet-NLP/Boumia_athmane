import json
import os 
import random
import re
import unicodedata
from collections import Counter

import nltk

INPUT = "data/raw/books.jsonl"
OUTPUT = "data/processed/processed.jsonl"


NORMALIZE_TA_MARBUTA = False   # ة -> ه
NORMALIZE_HAMZA = False        # ؤ -> و, ئ -> ي
REMOVE_STOPWORDS = True
USE_STEMMING = True        # ISRIStemmer of NLTK
MIN_LENGTH_TOKEN = 2          # remove separated letter
MIN_TOKENS = 100                # if less than 100 tokens, mark pdf as too short
TEST_SIZE = 0.2
SEED = 42


# Our stopwords (adding nltk's stop after)
BASE_STOPWORDS = """
من في على الى إلى عن مع هذا هذه هذان هاتان ذلك تلك هؤلاء أولئك اولئك هنا هناك هنالك
الذي التي الذين اللذان اللتان اللاتي اللائي ما ماذا متى أين اين كيف لماذا هل
أن ان إن أنّ إنّ إنه إنها أنه أنها أنهم إنهم كان كانت كانوا كنت كنا يكون تكون يكن تكن
لم لن لا ليس ليست ليسوا قد لقد ثم أو او أم بل لكن لكنّ لكنه لكنها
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

# Text Cleaning 
def clean_text(text): 
    text = unicodedata.normalize("NFKC", text)                                    # presentation forms -> standard
    text = re.sub(r"[ؐ-ًؚ-ٰٟۖ-ۭ]", "", text)                                      
    text = text.replace("ـ", "")                                                  # tatweel
    text = re.sub(r"[أإآٱ]", "ا", text)                                           # alef
    text = text.replace("ى", "ي")                                                 # alef maqsura
    text = text.replace("ک", "ك").replace("ی", "ي").replace("ے", "ي")            
    text = text.replace("ہ", "ه").replace("ھ", "ه")
    
    if NORMALIZE_TA_MARBUTA:
        text = text.replace("ة", "ه")
    if NORMALIZE_HAMZA:
        text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


tokenizer = nltk.RegexpTokenizer(r"[ء-ي]+")


# adding ntlk stopwords to the base stopwords
def build_stopwords():
    nltk.download("stopwords", quiet=True)
    words = set(BASE_STOPWORDS) | set(nltk.corpus.stopwords.words("arabic"))
    stopwords = set()
    for word in words:
        stopwords.update(tokenizer.tokenize(clean_text(word)))
        
    return stopwords



stopwords = build_stopwords() if REMOVE_STOPWORDS else set()
isri = nltk.stem.ISRIStemmer()


def preprocess(doc):
    doc = clean_text(doc)
    tokens = tokenizer.tokenize(doc)
    tokens = [t for t in tokens if len(t) >= MIN_LENGTH_TOKEN]
    tokens = [t for t in tokens if t not in stopwords]
    
    if USE_STEMMING:
        tokens = [isri.stem(t) for t in tokens]
    return tokens



# Split train and asplit in the json file, so the import is easy when building the model
def split_train_test(books):
    # 20% of books of each theme goes for test
    per_theme = {}
    for book in books: 
        per_theme.setdefault(book["theme"], []).append(book["id"])
    hasard = random.Random(SEED)
    split = {}
    for theme, ids in per_theme.items():
        ids  = sorted(ids)
        hasard.shuffle(ids)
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
            status =  "too_short"
        else: 
            status = "ok"
        
        line = {k: v for k, v in book.items() if k != "text"}
        line.update({"split": split[book["id"]], "text_clean": " ".join(tokens), "tokens": tokens,
                     "n_tokens": len(tokens), "status": status})
        
        results.append(line)
        
        
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as file:
        for line in results:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
                
    print(f"\n{len(results)} Books written in {OUTPUT}")
    print("Statuts :", dict(Counter(r["status"] for r in results)))
    print("Thème / split :", dict(Counter((r["theme"], r["split"]) for r in results)))
    frequents = Counter(t for r in results if r["split"] == "train" for t in r["tokens"]).most_common(10)
    print("Top 10 most frequent tokens: ", [mot for mot, _ in frequents])
    
    
if __name__ == "__main__":
    main()