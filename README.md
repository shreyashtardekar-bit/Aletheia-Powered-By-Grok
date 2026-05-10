---
title: Aletheia Grok Pipeline
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.34.0
app_file: app.py
pinned: false
---

# Aletheia-Grok – A Hybrid AI System

**For Real-Time Fact-Checking and Text Analysis**

## 1. Abstract / Problem Statement
In the modern information landscape, the volume of unstructured text is growing exponentially, but its "veracity" (truthfulness) is declining. Purely neural LLMs (Large Language Models) are prone to hallucinations and lack "linguistic transparency." Conversely, classical NLP methods are transparent but lack deep reasoning.

**The Problem:** How can we build a system that processes massive datasets with the mathematical rigor of Morphological Analysis and N-gram Probabilities, but concludes with the sophisticated Agentic Reasoning of modern LLMs?

**The Solution:** Aletheia-Grok. A project that uses a "bottom-up" classical NLP stack to filter and structure data, before passing the "refined semantic essence" to an Agentic LLM for final factual judgment and real-time cross-referencing.

## 2. Technical Architecture: The "Bottom-Up" Pipeline

### Phase I: The Morphological & Preprocessing Layer
Before any "smart" analysis happens, the raw text must be mathematically reduced.
- **Normalization & Cleaning:** Stripping noise, handling case sensitivity, and standardizing Unicode.
- **Stopword Removal:** Using custom dictionaries to remove high-frequency but low-information tokens.
- **Morphological Parsing & Analysis:** Identifying the internal structure of words (roots, prefixes, suffixes).
- **Stemming vs. Lemmatization:** Implementing a dual-mode system where Porter Stemming is used for speed in indexing, while WordNet Lemmatization is used to preserve semantic integrity for the API input.

### Phase II: Lexical & Probabilistic Feature Engineering
Transforming text into a mathematical "Feature Space."
- **Bag of Words (BoW) & TF-IDF:** Generating sparse matrices to identify document-unique keywords.
- **The N-Gram Language Model:**
  - Unigrams, Bigrams, & Trigrams: Capturing the local context of phrases.
  - **Laplace (Add-1) Smoothing:** Handling the "sparsity problem" where specific word combinations haven't been seen in the training data, ensuring the model doesn't return a zero-probability error.

### Phase III: Semantic Vectorization
- **Word Embeddings:** Projecting the refined vocabulary into a dense vector space to find hidden relationships between terms that traditional N-grams might miss.

### Phase IV: Agentic Integration (The "Brain")
- **Contextual Injection:** The top-ranked "N-gram chains" and "TF-IDF keywords" are formatted into a structured prompt.
- **Agentic Reasoning:** The API is called to perform a "Final Synthesis." The agent is tasked with identifying **Semantic Dissonance**—finding where the classical N-gram probabilities conflict with real-world facts.

## 3. Implementation Details & Innovations

**A. The "Cascading Filter" Innovation**
Most developers send the entire raw text to an API. This is slow and expensive. This project uses TF-IDF and Morphological Parsing to prune the text by 70%, sending only the most "information-dense" segments to the API.

**B. Statistical Rigor with Laplace Smoothing**
By implementing Laplace Smoothing in the N-gram layer, the system remains robust even when encountering "Out-of-Vocabulary" (OOV) terms during the submission demo, preventing system crashes and ensuring smooth probabilistic scoring.

**C. Agentic Output**
The final output isn't just a category; it's an "Evidence Report" that shows:
1. The Classical Score (How common the phrasing is).
2. The Morphological Root (The literal meaning).
3. The Agentic Verdict (The intelligent, real-time factual analysis).

## 4. Technical Stack
- **Languages:** Python 3.11+
- **Libraries:** NLTK (Morphology), Scikit-Learn (TF-IDF/BoW), Pandas (Dataframes), Numpy, Streamlit (UI).
- **API:** Groq / xAI
- **Mathematics:** Bayesian Probability with Laplace Smoothing.

## 5. Deployment Guide

### Local Setup
1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and add your API key:
   ```
   XAI_API_KEY=gsk_your_groq_api_key
   ```
4. Run the Streamlit Dashboard:
   ```bash
   streamlit run app.py
   ```

### Cloud Deployment (Hugging Face Spaces)
This repository contains a YAML header in `README.md` and an `app.py` file, making it instantly deployable to Hugging Face Spaces as a Streamlit application. Just create a new Space, upload these files, and add your `XAI_API_KEY` as a Space Secret.
