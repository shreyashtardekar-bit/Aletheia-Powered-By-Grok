import json
from preprocessing import Preprocessor
from feature_engineering import FeatureEngineer, NGramLanguageModel
from vectorization import SemanticVectorizer
from grok_api import GrokAPIIntegration

def main():
    print("Initializing Aletheia-Grok Pipeline...\n")
    
    # Example corpus and target claim
    corpus = [
        "Bats are blind.",
        "Humans only use ten percent of their brains.",
        "Goldfish have a three second memory.",
        "Lightning never strikes the same place twice.",
        "The Great Wall of China is visible from space."
    ]
    target_claim = "Goldfish have a three second memory. This is a common belief."
    
    # Combine for training
    all_texts = corpus + [target_claim]
    
    print("--- Phase I: Morphological & Preprocessing Layer ---")
    preprocessor = Preprocessor()
    
    processed_corpus = [preprocessor.process(doc) for doc in all_texts]
    target_processed = preprocessor.process(target_claim)
    
    print(f"Original Claim: {target_claim}")
    print(f"Normalized: {target_processed['normalized']}")
    print(f"Morphological Roots (Lemmas): {target_processed['lemmas']}\n")
    
    print("--- Phase II: Lexical & Probabilistic Feature Engineering ---")
    fe = FeatureEngineer()
    matrices = fe.generate_matrices(all_texts)
    
    # Get TF-IDF for target claim (it's the last document)
    target_tfidf = matrices['tfidf_matrix'][-1]
    top_keywords = fe.extract_top_keywords(target_tfidf, matrices['tfidf_features'], top_n=3)
    print(f"Top Information-Dense Keywords: {top_keywords}")
    
    # Train N-Gram Model
    corpus_tokens = [p['tokens'] for p in processed_corpus]
    lm = NGramLanguageModel(n=2)
    lm.train(corpus_tokens)
    
    # Calculate probability for bigrams in target claim
    ngrams_probs = []
    target_tokens = target_processed['tokens']
    if len(target_tokens) > 1:
        for i in range(len(target_tokens)-1):
            bigram = (target_tokens[i], target_tokens[i+1])
            prob = lm.calculate_laplace_probability(bigram)
            ngrams_probs.append((bigram, prob))
            
    # Sort by probability
    ngrams_probs.sort(key=lambda x: x[1], reverse=True)
    top_ngrams = [f"{bg[0]} {bg[1]}" for bg, p in ngrams_probs[:2]]
    print(f"Most Probable N-Grams (with Laplace Smoothing): {top_ngrams}\n")
    
    print("--- Phase III: Semantic Vectorization ---")
    vectorizer = SemanticVectorizer(vector_size=10)
    vectorizer.train(corpus_tokens)
    
    if top_keywords:
        print(f"Semantic neighbors for '{top_keywords[0]}':")
        neighbors = vectorizer.find_similar_words(top_keywords[0], topn=2)
        print(neighbors)
    print("\n")
    
    print("--- Phase IV: Grok API Integration (Final Synthesis) ---")
    grok = GrokAPIIntegration()
    
    print("Querying Grok API for Semantic Veracity...\n")
    verdict = grok.evaluate_veracity(
        original_text=target_claim,
        top_keywords=top_keywords,
        top_ngrams=top_ngrams,
        morphological_roots=target_processed['lemmas']
    )
    
    print("=== FINAL EVIDENCE REPORT ===")
    
    # Classical Score: Simple heuristic based on average n-gram probabilities
    avg_prob = sum(p for _, p in ngrams_probs) / len(ngrams_probs) if ngrams_probs else 0.0
    classical_score = f"{avg_prob:.4f} (Probability based on Corpus)"
    
    report = {
        "Classical Score": classical_score,
        "Morphological Roots": target_processed['lemmas'],
        "Grok Verdict": verdict
    }
    
    print(json.dumps(report, indent=4))
    print("\nPipeline Execution Complete.")

if __name__ == "__main__":
    main()
