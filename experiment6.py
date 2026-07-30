import nltk
from nltk.tokenize import word_tokenize
from sklearn.metrics import precision_score, recall_score, f1_score

# Download tokenizer resources (only needed the first time)
nltk.download('punkt')
nltk.download('punkt_tab')

# Keywords indicating a biomedical relation
keywords = ["treats", "reduces", "controls", "helps"]

# User input
sentence = input("Enter biomedical sentence: ")
actual = int(input("Actual Relation (1/0): "))

# Convert sentence to lowercase and tokenize
tokens = word_tokenize(sentence.lower())

print("\nTokens:")
print(tokens)

# Predict relation
predicted = 0

for word in tokens:
    if word in keywords:
        predicted = 1
        break   # Stop once a keyword is found

print("\nPredicted Relation:", predicted)

# Actual and predicted labels
y_true = [actual]
y_pred = [predicted]

# Calculate evaluation metrics
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

# Display results
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)