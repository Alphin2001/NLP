import streamlit as st
import nltk
import spacy
from nltk.tag.hmm import HiddenMarkovModelTrainer
from nltk.corpus import treebank

# Download required resources
nltk.download('punkt')
nltk.download('treebank')

# Load spaCy NER model
nlp = spacy.load("en_core_web_sm")

# Train HMM POS Tagger
@st.cache_resource
def train_hmm():
    train_data = treebank.tagged_sents()[:3000]  # use subset for speed
    trainer = HiddenMarkovModelTrainer()
    hmm_tagger = trainer.train_supervised(train_data)
    return hmm_tagger

hmm_tagger = train_hmm()

# POS Tagging Function
def tag_pos(text):
    tokens = nltk.word_tokenize(text)
    tagged = hmm_tagger.tag(tokens)
    return tagged

# NER with IOB format
def ner_spacy(text):
    doc = nlp(text)
    return [(token.text, f"{token.ent_iob_}-{token.ent_type_}" if token.ent_type_ else "O") for token in doc]

# Streamlit UI
st.title("POS Tagging & Named Entity Recognition")
st.write("🔹 This app performs POS Tagging using HMM and NER using spaCy with IOB format.")

user_input = st.text_input("Enter a sentence:", "John lives in New York")

if user_input:
    st.subheader("🔸 POS Tagging (HMM)")
    pos_tags = tag_pos(user_input)
    st.table(pos_tags)

    st.subheader("🔸 Named Entity Recognition (spaCy - IOB format)")
    ner_tags = ner_spacy(user_input)
    st.table(ner_tags)
