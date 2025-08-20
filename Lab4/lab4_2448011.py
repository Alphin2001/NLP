import streamlit as st
import re
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.wsd import lesk

# --- 0. Ensure WordNet & Stopwords ---
for pkg in ['wordnet', 'omw-1.4', 'stopwords']:
    try:
        nltk.data.find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

# --- Utility tokenizer (no punkt) ---
def simple_tokenize(text):
    return re.findall(r'\w+', text.lower())

lemmatizer  = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

# --- Q1: Positional Index ---
def build_positional_index(docs):
    idx = defaultdict(lambda: defaultdict(list))
    for doc_id, text in enumerate(docs, start=1):
        for pos, w in enumerate(simple_tokenize(text)):
            idx[w][f'Doc{doc_id}'].append(pos)
    return idx

# --- Q2: Word‑Document Matrix ---
def build_word_matrix(docs):
    vocab, doc_sets = set(), []
    for text in docs:
        toks = set(simple_tokenize(text))
        doc_sets.append(toks)
        vocab |= toks
    vocab = sorted(vocab)
    df = pd.DataFrame(0, index=vocab, columns=[f'Doc{i}' for i in range(1,len(docs)+1)])
    for i, toks in enumerate(doc_sets, start=1):
        df.loc[list(toks), f'Doc{i}'] = 1
    return df

# --- Q3: Preprocess + Frequency + Edit Distance ---
def preprocess(text):
    return [
        lemmatizer.lemmatize(w)
        for w in simple_tokenize(text)
        if w.isalpha() and w not in stop_words
    ]

def build_frequency_index(docs):
    return {f'Doc{i+1}': Counter(preprocess(text)) 
            for i, text in enumerate(docs)}

def edit_distance_matrix(a, b):
    m, n = len(a), len(b)
    dp = np.zeros((m+1,n+1), int)
    for i in range(m+1): dp[i][0]=i
    for j in range(n+1): dp[0][j]=j
    for i in range(1,m+1):
        for j in range(1,n+1):
            cost = 0 if a[i-1]==b[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp

# --- Q4: Alignment Trace ---
def trace_alignment(dp, w1, w2):
    i, j = len(w1), len(w2)
    a1, a2, ops = [], [], []
    ins = dels = subs = match = 0
    while i>0 or j>0:
        if i>0 and j>0 and dp[i][j]==dp[i-1][j-1]+(w1[i-1]!=w2[j-1]):
            a1.append(w1[i-1]); a2.append(w2[j-1])
            if w1[i-1]==w2[j-1]:
                ops.append('*'); match+=1
            else:
                ops.append('s'); subs+=1
            i-=1; j-=1
        elif i>0 and dp[i][j]==dp[i-1][j]+1:
            a1.append(w1[i-1]); a2.append('-'); ops.append('d'); dels+=1; i-=1
        else:
            a1.append('-'); a2.append(w2[j-1]); ops.append('i'); ins+=1; j-=1
    return (
        ''.join(reversed(a1)),
        ''.join(reversed(a2)),
        ''.join(reversed(ops)),
        ins, dels, subs, match
    )

# --- Q5: HMM POS Tagging ---
def train_hmm(corpus):
    trans = defaultdict(lambda: defaultdict(int))
    emis  = defaultdict(lambda: defaultdict(int))
    tag_counts = Counter()
    vocab, tags = set(), set()
    for sent in corpus:
        prev = 'START'
        for w,t in sent:
            trans[prev][t]+=1; emis[t][w]+=1; tag_counts[t]+=1
            vocab.add(w); tags.add(t); prev=t
    trans_prob = {p:{t:c/sum(ns.values()) for t,c in ns.items()} 
                  for p,ns in trans.items()}
    emis_prob   = {t:{w:(c+1)/(tag_counts[t]+len(vocab)) for w,c in ws.items()} 
                  for t,ws in emis.items()}
    return trans_prob, emis_prob, tags, tag_counts, vocab

def viterbi(tokens, trans, emis, tags, tag_counts, vocab):
    N = len(tokens)
    dp = [defaultdict(float) for _ in range(N)]
    back = [dict() for _ in range(N)]
    # init
    for t in tags:
        dp[0][t] = trans['START'].get(t,1e-6)*emis[t].get(tokens[0],1/(tag_counts[t]+len(vocab)))
        back[0][t] = 'START'
    # recur
    for i in range(1,N):
        for cur in tags:
            prev, prob = max(
                ((pt, dp[i-1][pt]*trans[pt].get(cur,1e-6)) for pt in tags),
                key=lambda x: x[1]
            )
            dp[i][cur] = prob * emis[cur].get(tokens[i],1/(tag_counts[cur]+len(vocab)))
            back[i][cur] = prev
    # backtrace
    last = max(tags, key=lambda t: dp[-1][t])
    seq = [last]
    for i in range(N-1,0,-1):
        seq.append(back[i][seq[-1]])
    return list(zip(tokens, reversed(seq)))

# --- Q6: Word Senses & Lesk ---
def q6_analysis(sentences):
    rows = []
    for sent in sentences:
        toks = simple_tokenize(sent)
        for w in toks:
            if w.isalpha() and w not in stop_words:
                senses = wordnet.synsets(w)
                syn = lesk(toks, w)
                rows.append({
                    "Sentence": sent,
                    "Word": w,
                    "Sense Count": len(senses),
                    "Lesk Def": syn.definition() if syn else "None"
                })
    return pd.DataFrame(rows)

# ==== Streamlit UI ====
st.set_page_config(layout="wide")
st.title("Lab 4: Revision & Word Sense Disambiguation")

default_docs = [
    "I am a student, and I currently take MDS472C. I was a student in MDS331 last trimester.",
    "I was a student. I have taken MDS472C."
]

tabs = st.tabs([
    "Q1 Positional Index",
    "Q2 Word Matrix",
    "Q3 Frequency & Edit Dist",
    "Q4 Alignment Trace",
    "Q5 HMM POS Tagger",
    "Q6 Word Senses & Lesk"
])

# Q1
with tabs[0]:
    st.header("Q1: Positional Index")
    docs = st.text_area("Enter two docs (one per line)", "\n".join(default_docs), key="q1_docs").split("\n")
    pos_idx = build_positional_index(docs)
    st.json(pos_idx)
    lookup = st.text_input("Lookup word", "student", key="q1_lookup")
    st.write("Positions:", pos_idx.get(lookup.lower(), {}))

# Q2
with tabs[1]:
    st.header("Q2: Word‑Document Matrix")
    docs2 = st.text_area("Enter two docs (one per line)", "\n".join(default_docs), key="q2_docs").split("\n")
    st.dataframe(build_word_matrix(docs2))

# Q3
with tabs[2]:
    st.header("Q3: Frequency & Edit Distance")
    docs3 = st.text_area("Enter ≥2 docs (one per line)", "\n".join(default_docs), key="q3_docs").split("\n")
    freqs = build_frequency_index(docs3)
    st.json(freqs)
    all_terms = Counter()
    for cnt in freqs.values(): all_terms.update(cnt)
    st.dataframe(pd.DataFrame(all_terms.most_common(), columns=["Term","Freq"]))
    if len(docs3)>=2:
        t1, t2 = preprocess(docs3[0]), preprocess(docs3[1])
        if t1 and t2:
            w1 = st.selectbox("Word from Doc1", t1, key="q3_w1")
            w2 = st.selectbox("Word from Doc2", t2, key="q3_w2")
            dp = edit_distance_matrix(w1, w2)
            st.write("Distance:", dp[-1,-1])
            st.dataframe(pd.DataFrame(dp))
        else:
            st.warning("Need tokens in each doc.")

# Q4
with tabs[3]:
    st.header("Q4: Alignment Trace")
    a = st.text_input("Word A", "characterization", key="q4_a")
    b = st.text_input("Word B", "categorization", key="q4_b")
    dp = edit_distance_matrix(a, b)
    a1,a2,ops,ins,dels,subs,match = trace_alignment(dp, a, b)
    st.write("Aligned A:", a1); st.write("Aligned B:", a2)
    st.write("Ops:", ops)
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Ins", ins); c2.metric("Del", dels)
    c3.metric("Sub", subs); c4.metric("Match", match)
    c5.metric("EditDist", dp[-1,-1])

# Q5
with tabs[4]:
    st.header("Q5: HMM POS Tagger")
    test_sent = st.text_input("Test sentence", "The rat can chase the cat", key="q5_test")
    tokens = simple_tokenize(test_sent)
    corpus = [
        [('The','DET'),('cat','NOUN'),('chased','VERB'),('the','DET'),('rat','NOUN')],
        [('A','DET'),('rat','NOUN'),('can','VERB'),('run','VERB')],
        [('The','DET'),('dog','NOUN'),('can','VERB'),('chase','VERB'),('the','DET'),('cat','NOUN')]
    ]
    trans, emis, tags, tc, vocab = train_hmm(corpus)
    st.table(viterbi(tokens, trans, emis, tags, tc, vocab))

# Q6
with tabs[5]:
    st.header("Q6: Word Senses & Lesk")
    inp = st.text_area("Enter sentences (one per line)",
                       "I went to the bank to deposit money.\nHe sat on the river bank.",
                       key="q6_inp")
    sents = [s for s in inp.split("\n") if s.strip()]
    if sents:
        st.dataframe(q6_analysis(sents))
    else:
        st.warning("Please enter at least one sentence.")