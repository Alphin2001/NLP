import streamlit as st
from collections import defaultdict, Counter
import math
import nltk
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
nltk.download('punkt')

st.title("N-gram Language Model App")

# --------------------------
# Helper Functions
# --------------------------

def preprocess(text):
    tokens = ['<s>'] + word_tokenize(text.lower()) + ['</s>']
    return tokens

def build_unigram_model(tokens):
    unigram_counts = Counter(tokens)
    total_tokens = sum(unigram_counts.values())
    unigram_probs = {word: count / total_tokens for word, count in unigram_counts.items()}
    return unigram_counts, unigram_probs

def build_bigram_model(tokens):
    bigrams = list(ngrams(tokens, 2))
    bigram_counts = Counter(bigrams)
    unigram_counts = Counter(tokens)
    bigram_probs = {
        (w1, w2): count / unigram_counts[w1]
        for (w1, w2), count in bigram_counts.items()
    }
    return bigram_counts, bigram_probs

def compute_bigram_probability(sentence, bigram_probs):
    tokens = preprocess(sentence)
    bigram_sequence = list(ngrams(tokens, 2))
    prob = 1.0
    for bg in bigram_sequence:
        prob *= bigram_probs.get(bg, 1e-6)  # Smoothing for unseen bigrams
    return prob

def compute_perplexity(test_text, bigram_probs):
    tokens = preprocess(test_text)
    bigrams = list(ngrams(tokens, 2))
    log_prob = 0.0
    N = len(bigrams)
    for bg in bigrams:
        prob = bigram_probs.get(bg, 1e-6)  # small smoothing value
        log_prob += math.log(prob)
    perplexity = math.exp(-log_prob / N)
    return perplexity

# --------------------------
# Streamlit Interface
# --------------------------

corpus_input = st.text_area("Enter Training Corpus Text", "I like green apples. Sam likes red apples.")

if corpus_input:
    tokens = preprocess(corpus_input)
    
    uni_counts, uni_probs = build_unigram_model(tokens)
    bi_counts, bi_probs = build_bigram_model(tokens)

    st.subheader("Unigram Probability Table")
    st.write(uni_probs)

    st.subheader("Bigram Probability Examples")
    word1 = st.text_input("Enter first word (e.g., Sam):", "Sam")
    word2 = st.text_input("Enter second word (e.g., am):", "am")
    bigram = (word2.lower(), word1.lower())  # P(Sam|am) means (am, Sam)
    st.write(f"P({word1} | {word2}) = {bi_probs.get(bigram, 0.0):.6f}")

    word1b = st.text_input("Enter first word (e.g., green):", "green")
    word2b = st.text_input("Enter second word (e.g., like):", "like")
    bigram2 = (word2b.lower(), word1b.lower())  # P(green|like) = (like, green)
    st.write(f"P({word1b} | {word2b}) = {bi_probs.get(bigram2, 0.0):.6f}")

    st.subheader("Perplexity Evaluation")
    test_sentence = st.text_input("Enter test sentence:", "I like green apples")
    perplexity = compute_perplexity(test_sentence, bi_probs)
    st.write(f"Perplexity of test sentence: {perplexity:.4f}")
