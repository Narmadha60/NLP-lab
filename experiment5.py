import nltk
from nltk import word_tokenize, pos_tag

# Download required NLTK resources (only needed the first time)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

# Input legal text
text = input("Enter legal text: ")

# Tokenize the text
tokens = word_tokenize(text)

# Perform POS tagging
tags = pos_tag(tokens)

count = 0

print("\nDetected Named Entities:")

# Detect proper nouns (NNP) as named entities
for word, tag in tags:
    if tag == "NNP":
        print(word, "-> ENTITY")
        count += 1

# Input actual number of entities
actual = int(input("\nEnter actual number of entities: "))

# Calculate accuracy
if max(count, actual) == 0:
    accuracy = 100
else:
    accuracy = (min(count, actual) / max(count, actual)) * 100

# Display results
print("\nPredicted Entities:", count)
print("NER Accuracy:", round(accuracy, 2), "%")