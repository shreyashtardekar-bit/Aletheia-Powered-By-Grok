import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure necessary NLTK datasets are downloaded
def download_nltk_data():
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            try:
                nltk.data.find(f'corpora/{resource}')
            except LookupError:
                nltk.download(resource, quiet=True)

class Preprocessor:
    def __init__(self):
        download_nltk_data()
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Adding custom stopwords if needed
        custom_stopwords = {'also', 'could', 'would', 'may', 'might', 'must'}
        self.stop_words.update(custom_stopwords)

    def normalize(self, text: str) -> str:
        """
        Strips noise, handles case sensitivity, and standardizes.
        """
        # Convert to lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        # Strip extra whitespace
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)
        return text

    def tokenize_and_remove_stopwords(self, text: str) -> list[str]:
        """
        Tokenizes text and removes high-frequency/low-information words.
        """
        tokens = word_tokenize(text)
        return [word for word in tokens if word not in self.stop_words]

    def process(self, text: str) -> dict:
        """
        Full morphological processing returning dual-mode outputs.
        """
        normalized_text = self.normalize(text)
        tokens = self.tokenize_and_remove_stopwords(normalized_text)
        
        # Stemming for fast indexing (Porter)
        stems = [self.stemmer.stem(word) for word in tokens]
        
        # Lemmatization for semantic integrity (WordNet)
        lemmas = [self.lemmatizer.lemmatize(word) for word in tokens]
        
        return {
            'original': text,
            'normalized': normalized_text,
            'tokens': tokens,
            'stems': stems,
            'lemmas': lemmas
        }

if __name__ == "__main__":
    processor = Preprocessor()
    sample = "The quick brown foxes are jumping over the lazy dogs. Also, they shouldn't run."
    result = processor.process(sample)
    print("Tokens:", result['tokens'])
    print("Stems:", result['stems'])
    print("Lemmas:", result['lemmas'])
