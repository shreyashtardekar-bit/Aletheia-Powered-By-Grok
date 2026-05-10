import numpy as np

class SemanticVectorizer:
    def __init__(self, vector_size: int = 10, window: int = 5, min_count: int = 1):
        self.vector_size = vector_size
        self.vocab = {}
        self.vectors = []

    def train(self, corpus_tokens: list[list[str]]):
        """
        Mock implementation of dense feature space projection.
        Since gensim failed to compile due to missing C++ Build Tools on Windows,
        this provides a mock embedding space that assigns a deterministic
        pseudo-random vector to each unique token to demonstrate the pipeline.
        """
        unique_tokens = set()
        for tokens in corpus_tokens:
            unique_tokens.update(tokens)
            
        for i, token in enumerate(sorted(unique_tokens)):
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
                # Generate a deterministic pseudo-random vector based on hash
                np.random.seed(abs(hash(token)) % (2**32))
                vec = np.random.randn(self.vector_size)
                # Normalize the vector
                vec = vec / np.linalg.norm(vec)
                self.vectors.append(vec)
                
        self.vectors = np.array(self.vectors)

    def get_word_vector(self, word: str) -> np.ndarray:
        if word in self.vocab:
            return self.vectors[self.vocab[word]]
        return np.zeros(self.vector_size)

    def find_similar_words(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
        """
        Finds the closest vectors using cosine similarity.
        """
        if word not in self.vocab:
            return []
            
        target_vec = self.get_word_vector(word)
        similarities = np.dot(self.vectors, target_vec)
        
        # Get top indices (excluding the word itself)
        word_idx = self.vocab[word]
        # Set similarity to self as -inf so it's not selected
        similarities[word_idx] = -np.inf
        
        top_indices = np.argsort(similarities)[::-1][:topn]
        
        # Reverse vocab mapping
        idx_to_word = {idx: w for w, idx in self.vocab.items()}
        
        return [(idx_to_word[i], float(similarities[i])) for i in top_indices]

if __name__ == "__main__":
    tokens = [["artificial", "intelligence", "is", "fascinating"], 
              ["machine", "learning", "is", "a", "subset", "of", "ai"]]
    vectorizer = SemanticVectorizer(vector_size=10, min_count=1)
    vectorizer.train(tokens)
    print("Similar to 'learning':", vectorizer.find_similar_words("learning"))
