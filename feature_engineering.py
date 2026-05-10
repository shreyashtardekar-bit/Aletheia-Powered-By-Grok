import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from collections import defaultdict, Counter
from nltk.util import ngrams

class FeatureEngineer:
    def __init__(self):
        self.bow_vectorizer = CountVectorizer()
        self.tfidf_vectorizer = TfidfVectorizer()
        
    def generate_matrices(self, documents: list[str]) -> dict:
        """
        Generates Bag of Words (BoW) and TF-IDF matrices to identify information-dense segments.
        Returns the feature names and the matrices.
        """
        if not documents:
            return {}
            
        bow_matrix = self.bow_vectorizer.fit_transform(documents)
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
        
        return {
            'bow_features': self.bow_vectorizer.get_feature_names_out(),
            'bow_matrix': bow_matrix.toarray(),
            'tfidf_features': self.tfidf_vectorizer.get_feature_names_out(),
            'tfidf_matrix': tfidf_matrix.toarray()
        }
        
    def extract_top_keywords(self, tfidf_matrix: np.ndarray, feature_names: np.ndarray, top_n: int = 5) -> list[str]:
        """
        Extract the top N keywords from the TF-IDF matrix for a single document.
        Assumes tfidf_matrix is a 1D array representing a single document.
        """
        top_indices = np.argsort(tfidf_matrix)[::-1][:top_n]
        return [feature_names[i] for i in top_indices if tfidf_matrix[i] > 0]

class NGramLanguageModel:
    def __init__(self, n: int = 2):
        self.n = n
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.vocabulary = set()
        
    def train(self, corpus_tokens: list[list[str]]):
        """
        Trains the N-Gram model and calculates frequencies.
        corpus_tokens is a list of tokenized documents.
        """
        for tokens in corpus_tokens:
            self.vocabulary.update(tokens)
            
            # Generate n-grams
            document_ngrams = list(ngrams(tokens, self.n, pad_left=True, pad_right=True, left_pad_symbol='<s>', right_pad_symbol='</s>'))
            self.ngram_counts.update(document_ngrams)
            
            # Generate context (n-1 grams)
            if self.n > 1:
                document_contexts = list(ngrams(tokens, self.n - 1, pad_left=True, pad_right=True, left_pad_symbol='<s>', right_pad_symbol='</s>'))
                # We need context for each n-gram. The context is the first n-1 tokens.
                contexts = [ng[:-1] for ng in document_ngrams]
                self.context_counts.update(contexts)
            else:
                # Unigram context is just total words
                self.context_counts['<total>'] += len(tokens)

    def calculate_laplace_probability(self, ngram: tuple) -> float:
        """
        Calculates Laplace (Add-1) smoothed probability for an n-gram.
        P(w_n | w_{n-1}) = (count(w_{n-1}, w_n) + 1) / (count(w_{n-1}) + V)
        """
        vocab_size = len(self.vocabulary)
        ngram_count = self.ngram_counts.get(ngram, 0)
        
        if self.n > 1:
            context = ngram[:-1]
            context_count = self.context_counts.get(context, 0)
        else:
            context_count = self.context_counts.get('<total>', 0)
            
        probability = (ngram_count + 1) / (context_count + vocab_size)
        return probability

if __name__ == "__main__":
    docs = ["the quick brown fox", "the lazy dog jumps", "the quick brown dog"]
    fe = FeatureEngineer()
    mats = fe.generate_matrices(docs)
    print("TF-IDF Features:", mats['tfidf_features'])
    
    lm = NGramLanguageModel(n=2)
    lm.train([d.split() for d in docs])
    prob = lm.calculate_laplace_probability(('the', 'quick'))
    print("Laplace Prob for ('the', 'quick'):", prob)
