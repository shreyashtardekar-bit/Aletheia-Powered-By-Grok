import streamlit as st
import json
import time
from preprocessing import Preprocessor
from feature_engineering import FeatureEngineer, NGramLanguageModel
from vectorization import SemanticVectorizer
from grok_api import GrokAPIIntegration

# --- Page Config ---
st.set_page_config(
    page_title="Aletheia-Grok Pipeline",
    page_icon="🧠",
    layout="wide"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .report-box {
        background-color: #1e1e2e;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #44475a;
        margin-bottom: 20px;
    }
    .verdict-true {
        color: #ff5555;
        font-weight: bold;
    }
    .verdict-false {
        color: #50fa7b;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- App Title & Abstract ---
st.title("🧠 Aletheia-Grok")
st.subheader("A Hybrid AI System for Real-Time Fact-Checking and Text Analysis")

st.markdown("""
This system processes unstructured text using a "bottom-up" classical NLP stack (Morphological Analysis, N-grams, TF-IDF) to mathematically filter and structure data. The refined semantic essence is then passed to an Agentic LLM for final factual judgment.
""")

# --- Example Corpus ---
corpus = [
    "Bats are blind.",
    "Humans only use ten percent of their brains.",
    "Goldfish have a three second memory.",
    "Lightning never strikes the same place twice.",
    "The Great Wall of China is visible from space."
]

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Pipeline Configuration")
    st.markdown("This demo uses a predefined knowledge corpus of common myths to train the N-Gram probabilities.")
    if st.checkbox("Show Training Corpus", value=False):
        st.write(corpus)

# --- Main Interface ---
st.markdown("### Enter a Claim to Verify")
target_claim = st.text_area("Input Text", "Goldfish have a three second memory. This is a common belief.", height=100)

if st.button("Run Pipeline 🚀", type="primary"):
    if not target_claim.strip():
        st.warning("Please enter a claim to verify.")
    else:
        # We use a progress bar to show the "cascading filter"
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        all_texts = corpus + [target_claim]
        
        # --- PHASE 1 ---
        status_text.text("Phase I: Morphological & Preprocessing Layer...")
        preprocessor = Preprocessor()
        processed_corpus = [preprocessor.process(doc) for doc in all_texts]
        target_processed = preprocessor.process(target_claim)
        
        time.sleep(0.5) # Fake delay for visual effect
        progress_bar.progress(25)
        
        # --- PHASE 2 ---
        status_text.text("Phase II: Lexical & Probabilistic Feature Engineering...")
        fe = FeatureEngineer()
        matrices = fe.generate_matrices(all_texts)
        
        target_tfidf = matrices['tfidf_matrix'][-1]
        top_keywords = fe.extract_top_keywords(target_tfidf, matrices['tfidf_features'], top_n=3)
        
        corpus_tokens = [p['tokens'] for p in processed_corpus]
        lm = NGramLanguageModel(n=2)
        lm.train(corpus_tokens)
        
        ngrams_probs = []
        target_tokens = target_processed['tokens']
        if len(target_tokens) > 1:
            for i in range(len(target_tokens)-1):
                bigram = (target_tokens[i], target_tokens[i+1])
                prob = lm.calculate_laplace_probability(bigram)
                ngrams_probs.append((bigram, prob))
                
        ngrams_probs.sort(key=lambda x: x[1], reverse=True)
        top_ngrams = [f"{bg[0]} {bg[1]}" for bg, p in ngrams_probs[:2]]
        
        time.sleep(0.5)
        progress_bar.progress(50)
        
        # --- PHASE 3 ---
        status_text.text("Phase III: Semantic Vectorization...")
        vectorizer = SemanticVectorizer(vector_size=10)
        vectorizer.train(corpus_tokens)
        neighbors = []
        if top_keywords:
            neighbors = vectorizer.find_similar_words(top_keywords[0], topn=2)
            
        time.sleep(0.5)
        progress_bar.progress(75)
        
        # --- PHASE 4 ---
        status_text.text("Phase IV: Agentic Integration (Final Synthesis)...")
        grok = GrokAPIIntegration()
        verdict = grok.evaluate_veracity(
            original_text=target_claim,
            top_keywords=top_keywords,
            top_ngrams=top_ngrams,
            morphological_roots=target_processed['lemmas']
        )
        
        progress_bar.progress(100)
        status_text.text("Pipeline Complete!")
        
        # --- DISPLAY RESULTS ---
        st.markdown("---")
        st.header("📊 Pipeline Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Classical Distillation")
            with st.expander("Phase 1 Result: Morphological Roots", expanded=True):
                st.caption(f"*What happened: We stripped away all punctuation and useless grammar words from your input, leaving only {len(target_processed['lemmas'])} pure dictionary roots (Lemmas).*")
                st.write(target_processed['lemmas'])
            with st.expander("Phase 2 Result: Feature Engineering", expanded=True):
                st.caption(f"*What happened: We used math to find the {len(top_keywords)} most important keywords in your text, and grouped them together into N-Grams.*")
                st.markdown("""
                **Top TF-IDF Keywords:** 
                <div style="font-size:0.85em; color:#cccccc; margin-bottom:10px;">
                <em>How the math works:</em><br>
                • <b>TF (Term Frequency):</b> Counts how often a word appears in your specific sentence.<br>
                • <b>IDF (Inverse Document Frequency):</b> Lowers the score of words that appear in <i>every</i> sentence across the library, and heavily boosts the score of rare words.<br>
                <em>Result:</em> It perfectly isolates the most unique, factual subjects of your text.
                </div>
                """, unsafe_allow_html=True)
                st.write(top_keywords)
                st.markdown("""
                **Most Probable N-Grams:** 
                <div style="font-size:0.85em; color:#cccccc; margin-bottom:10px;">
                <em>How the math works:</em> Words lose their meaning when separated ("Three" vs "Second"). An N-Gram model forces the computer to read words in overlapping pairs or triplets (like Lego blocks). This allows the math to understand the specific <i>local context</i> of a phrase without needing to read the entire paragraph.
                </div>
                """, unsafe_allow_html=True)
                st.write(top_ngrams)
            with st.expander("Phase 3 Result: Semantic Vectorization", expanded=True):
                st.caption(f"*What happened: We turned your top keyword ('{top_keywords[0] if top_keywords else 'N/A'}') into map coordinates to find other words that mean the same thing (Synonyms).*")
                st.markdown("**Semantic Neighbors:** *(Uses geometry on a multi-dimensional map to find hidden relationships between words that share no letters)*")
                st.write(f"Neighbors for '{top_keywords[0] if top_keywords else 'N/A'}': {neighbors}")
                
        with col2:
            st.subheader("Phase 4 Result: Final Evidence Report")
            st.caption("*What happened: We sent our pure keywords to the AI Expert to check if our math matches real-world facts.*")
            
            dissonance = verdict.get('semantic_dissonance_found', False)
            if dissonance:
                dissonance_class = "verdict-true"
                dissonance_text = "YES (Fact Conflicts with Math)<br><span style='font-size:0.85em; font-weight:normal; color:#cccccc;'>This means your input phrase is widely popular in language, but the AI proved it is factually false!</span>"
            else:
                dissonance_class = "verdict-false"
                dissonance_text = "NO (Fact Matches Math)<br><span style='font-size:0.85em; font-weight:normal; color:#cccccc;'>This means your input phrase is factually sound and is not a common misconception.</span>"
            
            avg_prob = sum(p for _, p in ngrams_probs) / len(ngrams_probs) if ngrams_probs else 0.0
            
            st.markdown(f"""
            <div class="report-box">
                <h4>Classical Score</h4>
                <p><strong>{avg_prob:.4f}</strong> (Probability based on Corpus)</p>
                <hr style="border-color:#44475a;">
                <h4>Agentic Verdict</h4>
                <p>{verdict.get('grok_verdict', 'N/A')}</p>
                <hr style="border-color:#44475a;">
                <h4>Is this a Popular Myth? (Semantic Dissonance)</h4>
                <p class="{dissonance_class}">{dissonance_text}</p>
                <hr style="border-color:#44475a;">
                <h4>Real-Time Benchmark</h4>
                <p>{verdict.get('real_time_benchmark', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.success("Analysis Complete. Ready for next input.")
