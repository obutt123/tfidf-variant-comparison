# TF-IDF Variant Comparison

Compares three common term-frequency weighting schemes combined with smoothed IDF on text paragraphs.

## Variants

1. **Length-normalized TF**: \(tf(w,d) = \frac{\text{count}(w,d)}{\sum_{w'} \text{count}(w',d)}\)
2. **Log TF**: \(tf(w,d) = \log(1 + \text{count}(w,d))\)
3. **Max-normalized TF**: \(tf(w,d) = \frac{\text{count}(w,d)}{\max_{w'} \text{count}(w',d)}\)

Common smoothed IDF:

\[
idf(w) = \log\left(\frac{1 + N}{1 + df(w)}\right) + 1
\]

## Run

```bash
pip install -r requirements.txt
python tfidf_variants.py

Dataset Note
Downloads The Wonderful Wizard of Oz from Project Gutenberg at runtime (not stored in repo).
