# lab5_streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import math
import io
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

st.set_page_config(page_title="Lab5: Sparse Vector (tf-idf) & PMI", layout="wide")
st.title("Lab5 — Sparse Vectors (tf-idf), Cosine Similarity & PMI")
st.markdown("Upload a term × document frequency table **or** use the sample table from the lab image. Then compute tf-idf, Euclidean-normalize, search with a query, compute nearest neighbours for words, and compute PMI.")

# -------------------------
# Helper functions
# -------------------------
def make_sample_df():
    # Term-frequency table from the lab image (interpreted)
    # Rows = terms, Cols = Doc1, Doc2, Doc3
    data = {
        "Doc1": {"car":27, "auto":3, "insurance":0, "best":14},
        "Doc2": {"car":4,  "auto":33, "insurance":33, "best":0},
        "Doc3": {"car":24, "auto":0, "insurance":29, "best":17}
    }
    df = pd.DataFrame(data).fillna(0).astype(int)
    return df

def load_csv_to_df(file_bytes):
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), index_col=0)
        return df
    except Exception as e:
        st.error(f"Couldn't read CSV: {e}")
        return None

def compute_df_counts(tf_df):
    # df = number of documents where term frequency > 0
    df_counts = (tf_df > 0).sum(axis=1)
    return df_counts

def compute_idf(df_counts, N, smooth=True):
    # idf: use log(N / df). Add smoothing to avoid div by zero if needed.
    idf = {}
    for term, dfc in df_counts.items():
        if dfc == 0:
            # term not present anywhere -> idf zero
            idf[term] = 0.0
        else:
            if smooth:
                # common smoothing: 1 + log(N / (1 + df))
                idf_val = math.log((N) / float(1+dfc))
            else:
                idf_val = math.log((N) / float(dfc))
            idf[term] = float(idf_val)
    return pd.Series(idf)

def compute_tfidf(tf_df, idf_series):
    # tf-idf = tf * idf(term)
    tfidf = tf_df.mul(idf_series, axis=0)
    return tfidf

def euclidean_normalize(matrix_df):
    arr = matrix_df.values.astype(float)
    norms = np.linalg.norm(arr, axis=0)
    # Avoid division by 0
    norms[norms==0] = 1.0
    normed = arr / norms
    return pd.DataFrame(normed, index=matrix_df.index, columns=matrix_df.columns)

def score_query(tfidf_df, query_terms):
    # Score(query, doc) = sum_{t in query} tfidf(t,doc)
    query_terms = [t.strip() for t in query_terms if t.strip()!='']
    if not query_terms:
        return pd.Series(0.0, index=tfidf_df.columns)
    scores = tfidf_df.loc[tfidf_df.index.intersection(query_terms)].sum(axis=0)
    # if some terms not in vocab, they'll be excluded; warn about them outside
    return scores

def build_word_vectors_from_matrix(matrix_df, by='rows'):
    # We want word vectors (one vector per term). For a term-document matrix with rows=terms, cols=docs,
    # the natural word vector is the row. We'll return df where index=term, cols=docs
    if by == 'rows':
        return matrix_df.copy()
    else:
        # if user passes something else, transpose
        return matrix_df.T.copy()

def get_nearest_words(word_vec_df, word, topk=5):
    if word not in word_vec_df.index:
        return None
    vectors = word_vec_df.values
    terms = list(word_vec_df.index)
    # cosine similarity on rows
    sim = cosine_similarity(vectors, vectors)
    idx = terms.index(word)
    scores = sim[idx]
    pairs = [(terms[i], float(scores[i])) for i in range(len(terms)) if terms[i] != word]
    pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)[:topk]
    return pairs_sorted

def compute_pmi_doclevel(tf_df, eps=1e-9):
    # compute PMI using document-level co-occurrence:
    # P(w) = (#docs containing w) / N
    # P(wi,wj) = (#docs containing both wi and wj) / N
    N = tf_df.shape[1]
    presence = (tf_df > 0).astype(int)
    df_counts = presence.sum(axis=1)  # docs containing each term
    terms = list(tf_df.index)
    # initialize PMI matrix
    pmi = pd.DataFrame(0.0, index=terms, columns=terms)
    for i,wi in enumerate(terms):
        for j,wj in enumerate(terms):
            both = int(((presence.loc[wi] + presence.loc[wj]) == 2).sum())
            if both == 0:
                pmi.loc[wi,wj] = 0.0
            else:
                p_wi = df_counts[wi] / N
                p_wj = df_counts[wj] / N
                p_wiwj = both / N
                val = math.log((p_wiwj + eps) / (p_wi * p_wj + eps))
                pmi.loc[wi,wj] = val
    return pmi

# -------------------------
# UI: Load or choose dataset
# -------------------------
st.sidebar.header("Data")
data_choice = st.sidebar.radio("Choose dataset source", ["Sample (from lab image)", "Upload CSV (term × doc)"])
if data_choice == "Sample (from lab image)":
    tf_df = make_sample_df()
    st.sidebar.success("Loaded sample table.")
else:
    uploaded = st.sidebar.file_uploader("Upload CSV (first column = term names, columns = doc names)", type=['csv'])
    if uploaded is not None:
        tf_df = load_csv_to_df(uploaded.read())
        if tf_df is None:
            st.stop()
    else:
        st.sidebar.info("No file uploaded — using sample table.")
        tf_df = make_sample_df()

# ensure index are strings
tf_df.index = tf_df.index.astype(str)
st.subheader("Term × Document Frequency Table")
st.write("Rows = terms, Columns = documents (term frequency counts).")
st.dataframe(tf_df.style.format("{:.0f}"))

# -------------------------
# TF-IDF calculation
# -------------------------
st.header("1) TF-IDF calculation")

N_docs = tf_df.shape[1]
df_counts = compute_df_counts(tf_df)
idf_series = compute_idf(df_counts, N_docs, smooth=True)

st.markdown(f"**Number of documents (N):** {N_docs}")
col1, col2 = st.columns([1,2])
with col1:
    st.markdown("**Document Frequency (df)**")
    st.table(df_counts.to_frame("df"))
with col2:
    st.markdown("**IDF (log(N / df))**")
    idf_disp = idf_series.to_frame("idf")
    st.table(idf_disp)

tfidf_df = compute_tfidf(tf_df, idf_series)
st.markdown("**tf-idf (raw)**")
st.dataframe(tfidf_df.round(4))

# Euclidean normalization option
normalize = st.checkbox("Apply Euclidean normalization to tf-idf vectors (per-document)", value=False)
if normalize:
    tfidf_norm = euclidean_normalize(tfidf_df)
    tfidf_norm = pd.DataFrame(tfidf_norm, index=tfidf_df.index, columns=tfidf_df.columns)
    st.markdown("**tf-idf (Euclidean-normalized, per document)**")
    st.dataframe(tfidf_norm.round(4))
else:
    tfidf_norm = tfidf_df.copy()

# Query scoring
st.subheader("Query scoring (example query: 'car insurance' or 'best car')")
query_input = st.text_input("Enter query terms (space-separated)", value="car insurance")
query_terms = [t.strip() for t in query_input.strip().split() if t.strip()!='']
scores = score_query(tfidf_norm, query_terms)
st.markdown("**Query scores for each document (sum of tf-idf of query terms)**")
st.table(scores.sort_values(ascending=False).to_frame("score"))

# Show which query terms were not found
missing = [t for t in query_terms if t not in tfidf_norm.index]
if missing:
    st.warning(f"Query terms not in vocabulary and ignored: {missing}")

# -------------------------
# 2) Cosine similarity - nearest neighbours of words
# -------------------------
st.header("2) Cosine Similarity — Nearest words (word embeddings from term-document matrix)")

emb_choice = st.radio("Build word embeddings from:", ["Term counts (rows)", "tf-idf (raw)", "tf-idf (Euclidean-normalized)"])
if emb_choice == "Term counts (rows)":
    word_vecs = build_word_vectors_from_matrix(tf_df, by='rows')
elif emb_choice == "tf-idf (raw)":
    word_vecs = build_word_vectors_from_matrix(tfidf_df, by='rows')
else:
    word_vecs = build_word_vectors_from_matrix(tfidf_norm, by='rows')

st.markdown(f"Vocabulary size: **{word_vecs.shape[0]}** terms; vector-dim = number of docs (**{word_vecs.shape[1]}**)")

selected_word = st.selectbox("Pick a word to find nearest neighbours", options=list(word_vecs.index))
topk = st.number_input("Top-K neighbors", min_value=1, max_value=20, value=5, step=1)

if st.button("Find nearest words (cosine)"):
    neigh = get_nearest_words(word_vecs, selected_word, topk=topk)
    if neigh is None:
        st.error("Selected word not in vocabulary.")
    else:
        neigh_df = pd.DataFrame(neigh, columns=["term", "cosine_similarity"])
        st.table(neigh_df)

        # Display similarity heatmap for small vocab
        if word_vecs.shape[0] <= 40:
            simmat = pd.DataFrame(cosine_similarity(word_vecs.values), index=word_vecs.index, columns=word_vecs.index)
            fig, ax = plt.subplots(figsize=(6,5))
            im = ax.imshow(simmat, aspect='auto')
            ax.set_xticks(range(len(simmat.index))); ax.set_xticklabels(simmat.columns, rotation=90)
            ax.set_yticks(range(len(simmat.index))); ax.set_yticklabels(simmat.index)
            ax.set_title("Cosine similarity between words")
            fig.colorbar(im, ax=ax)
            st.pyplot(fig)

# -------------------------
# 3) PMI
# -------------------------
st.header("3) PMI (Pointwise Mutual Information) — document-level co-occurrence")

st.write("PMI here is computed at **document level**: a term is 'present' in a doc if its term-frequency > 0. "
         "P(w) = #docs containing w / N. P(w1,w2) = #docs containing both / N. PMI = log( P(w1,w2) / (P(w1)P(w2)) ).")

if st.button("Compute PMI matrix"):
    pmi_mat = compute_pmi_doclevel(tf_df)
    st.markdown("**PMI matrix (document-level)**")
    st.dataframe(pmi_mat.round(4))

    # Allow nearest words using PMI-vectors
    st.subheader("Nearest words using PMI vectors")
    pmi_word = st.selectbox("Pick a word for PMI-neighbors", options=list(pmi_mat.index), key="pmi_word_select")
    pmi_topk = st.number_input("Top-K (PMI)", min_value=1, max_value=20, value=5, step=1, key="pmi_topk")
    if st.button("Find PMI-nearest words"):
        pmi_vecs = pmi_mat.copy()
        pmi_neigh = get_nearest_words(pmi_vecs, pmi_word, topk=pmi_topk)
        if pmi_neigh is None:
            st.error("Word not in PMI vocab.")
        else:
            st.table(pd.DataFrame(pmi_neigh, columns=["term","cosine_similarity"]))

# -------------------------
# Export / Download results
# -------------------------
st.header("Export / download")
col_a, col_b = st.columns(2)
with col_a:
    if st.button("Download tf-idf (CSV)"):
        csv = tfidf_df.to_csv().encode('utf-8')
        st.download_button("Click to download tf-idf.csv", data=csv, file_name="tfidf.csv", mime="text/csv")
with col_b:
    if st.button("Download PMI (CSV)"):
        try:
            pmi_mat
            csv2 = pmi_mat.to_csv().encode('utf-8')
            st.download_button("Click to download pmi.csv", data=csv2, file_name="pmi.csv", mime="text/csv")
        except NameError:
            st.warning("Compute PMI first with the 'Compute PMI matrix' button.")

st.markdown("---")
st.markdown("**Notes**: \n- IDF calculation here is `log(N / df)` (no added +1 in denominator). Terms with df=0 are given idf=0.\n- PMI computed here is document-level (co-occurrence = presence in same document). For sliding-window PMI use raw tokenized text and windows across tokens.")
