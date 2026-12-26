"""Compare three TF-IDF weighting variants on text paragraphs."""

import math
import os
import re
import string
import urllib.request
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

STOP = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def simple_tokenize(text):
    text = text.lower()
    text = re.sub(r"[\r\n\-]", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = [t for t in text.split() if t and not t.isdigit() and t not in STOP]
    return [LEMMATIZER.lemmatize(t) for t in tokens]


def tfidf_variants(target_para, all_paragraphs):
    tokenized = [simple_tokenize(p) for p in all_paragraphs]
    vocab = sorted({w for toks in tokenized for w in toks})
    n_docs = len(tokenized)

    df = Counter()
    for toks in tokenized:
        for w in set(toks):
            df[w] += 1

    idf = {w: math.log((1 + n_docs) / (1 + df[w])) + 1.0 for w in vocab}

    targ_toks = simple_tokenize(target_para)
    cnt = Counter(targ_toks)
    total = sum(cnt.values()) or 1
    maxc = max(cnt.values()) if cnt else 1

    # Variant 1: Length-normalized TF
    tf1 = {w: cnt.get(w, 0) / total for w in vocab}
    # Variant 2: Log-scaled TF
    tf2 = {w: math.log(1 + cnt.get(w, 0)) for w in vocab}
    # Variant 3: Max-normalized TF
    tf3 = {w: cnt.get(w, 0) / maxc for w in vocab}

    tfidf1 = {w: tf1[w] * idf[w] for w in vocab}
    tfidf2 = {w: tf2[w] * idf[w] for w in vocab}
    tfidf3 = {w: tf3[w] * idf[w] for w in vocab}

    top1 = sorted(tfidf1.items(), key=lambda x: x[1], reverse=True)[:20]
    top2 = sorted(tfidf2.items(), key=lambda x: x[1], reverse=True)[:20]
    top3 = sorted(tfidf3.items(), key=lambda x: x[1], reverse=True)[:20]
    return top1, top2, top3


def load_paragraphs():
    url = "https://www.gutenberg.org/files/55/55-0.txt"
    path = "oz.txt"
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    paras = [p.strip() for p in re.split(r"\n[ \n]*\n", raw) if p.strip()]
    return paras


if __name__ == "__main__":
    paragraphs = load_paragraphs()
    target = paragraphs[min(20, len(paragraphs) - 1)]
    top1, top2, top3 = tfidf_variants(target, paragraphs[:100])

    print("Target paragraph:", target[:200], "\n")
    print("Top-20 — Variant 1 (length-normalized TF):")
    for w, v in top1:
        print(f"  {w:20s} {v:.4f}")
    print("\nTop-20 — Variant 2 (log TF):")
    for w, v in top2:
        print(f"  {w:20s} {v:.4f}")
    print("\nTop-20 — Variant 3 (max-normalized TF):")
    for w, v in top3:
        print(f"  {w:20s} {v:.4f}")