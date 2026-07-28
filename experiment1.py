import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')   # Required for newer NLTK versions
nltk.download('wordnet')
nltk.download('omw-1.4')

# Example Sentences
examples = [
    "The children are playing happily in the gardens.",
    "I loved this movie! It was amazing and inspiring.",
    "The cars were running faster than expected.",
    "She studies regularly and performs well in exams."
]

# Initialize Stemmer and Lemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Process each example
for idx, text in enumerate(examples, start=1):

    print("\n" + "=" * 70)
    print(f"EXAMPLE {idx}")
    print("=" * 70)

    print("\nOriginal Text:")
    print(text)

    # Sentence Tokenization
    sentences = sent_tokenize(text)
    print("\nSentence Tokenization:")
    print(sentences)

    # Word Tokenization
    words = word_tokenize(text)
    print("\nWord Tokenization:")
    print(words)

    # Character Tokenization
    characters = list(text)
    print("\nCharacter Tokenization:")
    print(characters)

    # Stemming
    stemmed_words = [stemmer.stem(word) for word in words]
    print("\nStemmed Words:")
    print(stemmed_words)

    # Lemmatization
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
    print("\nLemmatized Words:")
    print(lemmatized_words)

# User Input Section
print("\n" + "=" * 70)
print("USER INPUT TEST")
print("=" * 70)

user_text = input("\nEnter a sentence: ")

# Sentence Tokenization
sentences = sent_tokenize(user_text)

# Word Tokenization
words = word_tokenize(user_text)

# Character Tokenization
characters = list(user_text)

# Stemming
stemmed = [stemmer.stem(word) for word in words]

# Lemmatization
lemmatized = [lemmatizer.lemmatize(word) for word in words]

print("\nOriginal Text:")
print(user_text)

print("\nSentence Tokens:")
print(sentences)

print("\nWord Tokens:")
print(words)

print("\nCharacter Tokens:")
print(characters)

print("\nStemmed Words:")
print(stemmed)

print("\nLemmatized Words:")
print(lemmatized)

# Comparison
print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)

print("""
1. Sentence Tokenization:
   Splits text into individual sentences.

2. Word Tokenization:
   Splits sentences into individual words.

3. Character Tokenization:
   Splits text into individual characters.

4. Stemming:
   Reduces words to their root form by removing suffixes.
   Example: running → run, studies → studi

5. Lemmatization:
   Converts words to meaningful dictionary base forms.
   Example: children → child, cars → car

Conclusion:
Lemmatization generally produces meaningful dictionary words,
whereas stemming simply removes suffixes. Therefore,
lemmatization is preferred for most NLP applications.
""")