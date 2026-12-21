"""Build data.json: TF-IDF + NMF topics, similarity, classifier vectors.

Corpus = original 5 Nigerian cultures (Paul Akinpelu deposited dataset,
DOI 10.5281/zenodo.24664669, in data/) + pan-African cultures sourced
from English Wikipedia (CC BY-SA 4.0, see sources.json / fetch_sources.py).
No coherence/accuracy metrics are claimed.
"""
import os, re, json, math
from collections import Counter
import numpy as np

STOP = set("""the and of to in a is are was were for with as by on an be this that from or it its at their they who which also has have had not but
people peoples group groups ethnic language languages spoken speak speakers region regions area areas country countries part parts
known called name names term terms one two first second many much more most other others some such than then there these those
during between within among along across around early later modern present century centuries year years time times history historical
including include includes included mainly primarily largely generally traditionally traditional culture cultural""".split())

docs = []
# Original Nigerian corpus (deposited dataset)
for f in sorted(os.listdir('data')):
    if f.endswith('.txt'):
        text = open(f'data/{f}', encoding='utf-8', errors='ignore').read().strip()
        docs.append({
            "name": f.replace(' culture.txt', ''), "region": "West Africa",
            "homeland": "Nigeria", "text": text,
            "source_title": "Nigeria Cultural Heritage Datasets",
            "source_url": "https://doi.org/10.5281/zenodo.24664669",
            "source": "Paul Akinpelu deposited dataset (Zenodo)",
            "licence": "CC BY 4.0",
        })
# Pan-African sourced corpus
docs += json.load(open('sources.json'))

# Sourced heritage enrichment (tribe, dialect, folklore, festivals,
# clothing, food, music/dance, religion, art/sculpture, notable sites)
# from Wikipedia (CC BY-SA 4.0) + Wikidata (CC0); see fetch_enrichment.py.
# Display/search/filter data only — the ML corpus text above is unchanged.
enrichment = (json.load(open('enrichment.json'))
              if os.path.exists('enrichment.json') else {})
for d in docs:
    d['enrichment'] = enrichment.get(d['name'])
FIELD_KEYS = ["tribe_ethnic_group", "language_dialects", "folk_traditions",
              "festivals", "clothing", "food", "music_dance",
              "religion_beliefs", "art_sculpture", "notable_sites"]
coverage = {f: sum(1 for d in docs if d['enrichment']
                   and d['enrichment']['fields'].get(f))
            for f in FIELD_KEYS}

def tokens(text):
    return [t for t in re.findall(r"[a-z][a-z\-']+", text.lower())
            if t not in STOP and len(t) > 2]

for d in docs:
    d['tokens'] = tokens(d['text'])
    d['words'] = len(d['text'].split())

N = len(docs)
df = Counter(t for d in docs for t in set(d['tokens']))
vocab = [t for t, c in df.items() if c <= N * 0.6]
# prune to strongest 2500 terms by total frequency (keeps distinctive
# single-document terms so keywords/classifier stay culture-specific)
tf_total = Counter(t for d in docs for t in d['tokens'])
vocab = sorted(vocab, key=lambda t: -tf_total[t])[:2500]
vocab.sort()
idx = {t: i for i, t in enumerate(vocab)}
idf = np.array([math.log((N + 1) / (df[t] + 1)) + 1 for t in vocab])

X = np.zeros((N, len(vocab)))
for i, d in enumerate(docs):
    for t, c in Counter(d['tokens']).items():
        if t in idx:
            X[i, idx[t]] = (1 + math.log(c)) * idf[idx[t]]
X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

# NMF (multiplicative updates), k=8
rng = np.random.default_rng(42)
k = 8
W = rng.random((N, k)) + 0.1
H = rng.random((k, len(vocab))) + 0.1
for _ in range(400):
    H *= (W.T @ X) / (W.T @ W @ H + 1e-9)
    W *= (X @ H.T) / (W @ H @ H.T + 1e-9)

topics = []
for a in range(k):
    top = np.argsort(-H[a])[:10]
    topics.append({"id": a + 1, "terms": [
        {"term": vocab[j], "weight": round(float(H[a, j]), 4)} for j in top]})

for i, d in enumerate(docs):
    s = W[i].sum() or 1
    d['topics'] = [round(float(x / s), 4) for x in W[i]]
    top = np.argsort(-X[i])[:12]
    d['keywords'] = [{"term": vocab[j], "weight": round(float(X[i, j]), 4)}
                     for j in top if X[i, j] > 0]
    d.pop('tokens')

sim = X @ X.T
regions = {}
for d in docs:
    regions[d['region']] = regions.get(d['region'], 0) + 1

out = {
    "corpus": {
        "documents": N, "vocabulary": len(vocab),
        "enrichment_coverage": coverage,
        "total_words": sum(d['words'] for d in docs), "regions": regions,
        "note": (f"TF-IDF + NMF (k={k}) computed at build time from {N} culture "
                 "documents: 5 Nigerian cultures from the deposited dataset "
                 "(DOI 10.5281/zenodo.24664669) plus pan-African cultures "
                 "sourced from English Wikipedia (CC BY-SA 4.0, attributed per "
                 "entry). LDA/BERTopic are methods named in the original study/"
                 "repository. No coherence or accuracy metrics are claimed."),
    },
    "docs": docs, "topics": topics,
    "similarity": [[round(float(v), 4) for v in row] for row in sim],
    "vocab": vocab, "idf": [round(float(x), 4) for x in idf],
    "doc_vectors": [[round(float(x), 5) for x in row] for row in X],
}
json.dump(out, open('data.json', 'w'), indent=1, ensure_ascii=False)
print(N, "docs", regions, "vocab", len(vocab), "words", out['corpus']['total_words'])
for t in topics:
    print("Topic", t['id'], [x['term'] for x in t['terms'][:6]])
