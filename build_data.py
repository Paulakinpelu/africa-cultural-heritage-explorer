import os, re, json, math, random
from collections import Counter
random.seed(42)
STOP=set("the and of to in a is are was were for with as by on an be this that from or it its at their they who which also has have had not but".split())
docs=[]
for f in sorted(os.listdir('data')):
    if f.endswith('.txt'):
        text=open(f'data/{f}',encoding='utf-8',errors='ignore').read().strip()
        name=f.replace(' culture.txt','')
        toks=[t for t in re.findall(r"[a-z][a-z\-']+",text.lower()) if t not in STOP and len(t)>2]
        docs.append({"name":name,"text":text,"tokens":toks,"words":len(text.split())})
vocab=sorted({t for d in docs for t in d['tokens'] if sum(t in d2['tokens'] for d2 in docs)>=1})
# keep terms appearing >=2 or top
df=Counter(t for d in docs for t in set(d['tokens']))
vocab=[t for t in vocab if df[t]>=1]
N=len(docs); idf={t:math.log((N+1)/(df[t]+1))+1 for t in vocab}
def vec(tokens):
    c=Counter(tokens); v=[c.get(t,0)*idf[t] for t in vocab]
    n=math.sqrt(sum(x*x for x in v)) or 1; return [x/n for x in v]
X=[vec(d['tokens']) for d in docs]  # docs x vocab
# NMF: X ~ W H, k=3
k=3; V=len(vocab)
W=[[random.random()+.1 for _ in range(k)] for _ in range(N)]
H=[[random.random()+.1 for _ in range(V)] for _ in range(k)]
for it in range(300):
    # H *= W^T X / W^T W H
    for a in range(k):
        for j in range(V):
            num=sum(W[i][a]*X[i][j] for i in range(N))
            den=sum(W[i][a]*sum(W[i][b]*H[b][j] for b in range(k)) for i in range(N))+1e-9
            H[a][j]*=num/den
    for i in range(N):
        for a in range(k):
            num=sum(X[i][j]*H[a][j] for j in range(V))
            den=sum(sum(W[i][b]*H[b][j] for b in range(k))*H[a][j] for j in range(V))+1e-9
            W[i][a]*=num/den
topics=[]
for a in range(k):
    top=sorted(zip(vocab,H[a]),key=lambda x:-x[1])[:10]
    topics.append({"id":a+1,"terms":[{"term":t,"weight":round(w,4)} for t,w in top]})
for i,d in enumerate(docs):
    s=sum(W[i]) or 1; d['topics']=[round(x/s,4) for x in W[i]]
    top=sorted(zip(vocab,X[i]),key=lambda x:-x[1])[:12]
    d['keywords']=[{"term":t,"weight":round(w,4)} for t,w in top]
    d.pop('tokens')
sim=[[round(sum(X[i][j]*X[m][j] for j in range(V)),4) for m in range(N)] for i in range(N)]
out={"corpus":{"documents":N,"vocabulary":V,"total_words":sum(d['words'] for d in docs),
 "note":"App computes TF-IDF + NMF (k=3) from the 5-document deposited corpus at build time. LDA/BERTopic are methods named in the original study/repository; no coherence or accuracy metrics are claimed for this small corpus."},
 "docs":docs,"topics":topics,"similarity":sim,"vocab":vocab,"idf":[round(idf[t],4) for t in vocab],
 "doc_vectors":[[round(x,5) for x in row] for row in X],
 "topic_word":[[round(x,5) for x in row] for row in H]}
json.dump(out,open('data.json','w'),indent=1)
print(N,V,out['corpus']['total_words'],[t['terms'][:5] for t in topics])
