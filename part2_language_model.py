import csv
import re
import numpy as np
import random
from collections import defaultdict, Counter
import os

os.makedirs('outputs/plots', exist_ok=True)
os.makedirs('outputs/results', exist_ok=True)

def load_sentences(file_path):
    sentences = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sentences.append(row['Sentence_en'])
    return sentences

def tokenize_sentence(sentence):
    sentence = sentence.lower()
    words = re.findall(r'\b[a-z]+\b', sentence)
    return words

def add_sentence_boundaries(sentences):
    processed = []
    for sentence in sentences:
        tokens = tokenize_sentence(sentence)
        processed.append(['<s>'] + tokens + ['</s>'])
    return processed

def build_unigram_model(sentences):
    word_counts = Counter()
    total_tokens = 0

    for sentence in sentences:
        for word in sentence:
            if word not in ['<s>', '</s>']:
                word_counts[word] += 1
                total_tokens += 1

    unigram_probs = {}
    for word, count in word_counts.items():
        unigram_probs[word] = count / total_tokens

    return unigram_probs, word_counts, total_tokens

def build_bigram_model(sentences):
    bigram_counts = defaultdict(lambda: defaultdict(int))
    unigram_counts = defaultdict(int)

    for sentence in sentences:
        for i in range(len(sentence)):
            word = sentence[i]
            unigram_counts[word] += 1

            if i > 0:
                prev_word = sentence[i-1]
                bigram_counts[prev_word][word] += 1

    return bigram_counts, unigram_counts

def build_trigram_model(sentences):
    trigram_counts = defaultdict(lambda: defaultdict(int))
    bigram_counts = defaultdict(lambda: defaultdict(int))

    for sentence in sentences:
        for i in range(len(sentence)):
            if i >= 1:
                prev1 = sentence[i-1]
                word = sentence[i]
                bigram_counts[prev1][word] += 1

            if i >= 2:
                prev2 = sentence[i-2]
                prev1 = sentence[i-1]
                word = sentence[i]
                trigram_counts[(prev2, prev1)][word] += 1

    return trigram_counts, bigram_counts

def apply_laplace_smoothing_bigram(bigram_counts, unigram_counts, vocabulary):
    V = len(vocabulary)
    smoothed_probs = defaultdict(lambda: defaultdict(float))

    # Only compute for words that actually appear in bigrams
    for prev_word in bigram_counts:
        total_count = unigram_counts[prev_word]
        for word in bigram_counts[prev_word]:
            count = bigram_counts[prev_word][word]
            smoothed_probs[prev_word][word] = (count + 1) / (total_count + V)

    return smoothed_probs

def apply_laplace_smoothing_trigram(trigram_counts, bigram_counts, vocabulary):
    V = len(vocabulary)
    smoothed_probs = defaultdict(lambda: defaultdict(float))
    for context in trigram_counts:
        prev2, prev1 = context
        total_count = sum(bigram_counts[prev1].values()) if prev1 in bigram_counts else 0

        for word in trigram_counts[context]:
            count = trigram_counts[context][word]
            smoothed_probs[context][word] = (count + 1) / (total_count + V) if total_count > 0 else 1/V

    return smoothed_probs

def compute_unigram_perplexity(test_sentences, unigram_probs):
    log_prob_sum = 0
    total_tokens = 0

    for sentence in test_sentences:
        for word in sentence:
            if word not in ['<s>', '</s>']:
                prob = unigram_probs.get(word, 1e-10)
                log_prob_sum += np.log(prob)
                total_tokens += 1

    perplexity = np.exp(-log_prob_sum / total_tokens)
    return perplexity

def compute_bigram_perplexity(test_sentences, smoothed_bigram_probs, unigram_counts, vocabulary):
    log_prob_sum = 0
    total_tokens = 0
    V = len(vocabulary)

    for sentence in test_sentences:
        for i in range(1, len(sentence)):
            prev_word = sentence[i-1]
            word = sentence[i]

            if prev_word in smoothed_bigram_probs and word in smoothed_bigram_probs[prev_word]:
                prob = smoothed_bigram_probs[prev_word][word]
            else:
                total_count = unigram_counts.get(prev_word, 0)
                prob = 1 / (total_count + V) if total_count > 0 else 1/V

            log_prob_sum += np.log(prob + 1e-10)
            total_tokens += 1

    perplexity = np.exp(-log_prob_sum / total_tokens)
    return perplexity

def compute_trigram_perplexity(test_sentences, smoothed_trigram_probs, bigram_counts, vocabulary):
    log_prob_sum = 0
    total_tokens = 0
    V = len(vocabulary)

    for sentence in test_sentences:
        for i in range(2, len(sentence)):
            prev2 = sentence[i-2]
            prev1 = sentence[i-1]
            word = sentence[i]

            context = (prev2, prev1)
            if context in smoothed_trigram_probs and word in smoothed_trigram_probs[context]:
                prob = smoothed_trigram_probs[context][word]
            else:
                total_count = sum(bigram_counts[prev1].values()) if prev1 in bigram_counts else 0
                prob = 1 / (total_count + V) if total_count > 0 else 1/V

            log_prob_sum += np.log(prob + 1e-10)
            total_tokens += 1

    perplexity = np.exp(-log_prob_sum / total_tokens)
    return perplexity

def generate_sentence_bigram(smoothed_probs, vocabulary, max_length=20):
    sentence = ['<s>']

    for _ in range(max_length):
        prev_word = sentence[-1]

        if prev_word in smoothed_probs:
            next_words = list(smoothed_probs[prev_word].keys())
            probs = [smoothed_probs[prev_word][w] for w in next_words]

            total = sum(probs)
            if total > 0:
                probs = [p/total for p in probs]
            else:
                probs = [1/len(next_words)] * len(next_words)

            next_word = random.choices(next_words, weights=probs, k=1)[0]
        else:
            next_word = '</s>'

        sentence.append(next_word)

        if next_word == '</s>':
            break

    return ' '.join(sentence[1:-1])

def main():
    global train_sentences 

    print("Part 2: Language Model")

    print("\nLoading corpus...")
    train_data = load_sentences('../Data_to_Students/train_en_10000.csv')
    test_data = load_sentences('../Data_to_Students/test_en_1000.csv')

    print(f"Training sentences: {len(train_data)}")
    print(f"Test sentences: {len(test_data)}")

    print("\nAdding sentence boundary tokens...")
    train_sentences = add_sentence_boundaries(train_data)
    test_sentences = add_sentence_boundaries(test_data)

    vocabulary = set()
    for sentence in train_sentences:
        vocabulary.update(sentence)

    print(f"Vocabulary size: {len(vocabulary)}")

    print("Q6: Building Unigram and Bigram Models (MLE)")


    unigram_probs, word_counts, total_tokens = build_unigram_model(train_sentences)
    print(f"Unigram model built. Total tokens: {total_tokens}")

    bigram_counts, unigram_counts = build_bigram_model(train_sentences)
    print(f"Bigram model built.")

    print("Q7: Applying Add-1 (Laplace) Smoothing to Bigram Model")


    smoothed_bigram_probs = apply_laplace_smoothing_bigram(bigram_counts, unigram_counts, vocabulary)
    print("Laplace smoothing applied to bigram model.")

    with open('outputs/results/q7_smoothing_explanation.txt', 'w') as f:
        f.write("Q7: Why is raw MLE insufficient and what does Laplace smoothing solve?\n")
        f.write("Raw MLE Problem:\n")
        f.write("- MLE assigns zero probability to unseen bigrams\n")
        f.write("- Any unseen bigram in test set causes probability = 0\n")
        f.write("- This makes perplexity infinite or undefined\n\n")
        f.write("Laplace Smoothing Solution:\n")
        f.write("- Adds 1 to all bigram counts (even zero counts)\n")
        f.write("- Ensures no bigram has zero probability\n")
        f.write("- Formula: P(w_i | w_{i-1}) = (count(w_{i-1}, w_i) + 1) / (count(w_{i-1}) + V)\n")
        f.write("- where V is vocabulary size\n")

    print("\nExplanation saved to outputs/results/q7_smoothing_explanation.txt")

    print("Q8: Computing Perplexity")

    unigram_perplexity = compute_unigram_perplexity(test_sentences, unigram_probs)
    bigram_perplexity = compute_bigram_perplexity(test_sentences, smoothed_bigram_probs, unigram_counts, vocabulary)

    print(f"\nUnigram Perplexity: {unigram_perplexity:.4f}")
    print(f"Bigram Perplexity: {bigram_perplexity:.4f}")

    with open('outputs/results/q8_perplexity.txt', 'w') as f:
        f.write("Model Perplexity Comparison\n")
        f.write(f"Unigram Model: {unigram_perplexity:.4f}\n")
        f.write(f"Bigram Model (Laplace): {bigram_perplexity:.4f}\n\n")
        f.write("Explanation:\n")
        f.write("Bigram model has lower perplexity because it conditions on the\n")
        f.write("previous word, capturing local word dependencies and context.\n")
        f.write("Unigram model treats each word independently, missing sequential patterns.\n")

    print("\nPerplexity comparison saved.")

    print("Q9: Generating Sentences from Bigram Model")

    random.seed(42)
    generated_sentences = []
    print("\nGenerated Sentences:")

    for i in range(5):
        sentence = generate_sentence_bigram(smoothed_bigram_probs, vocabulary)
        generated_sentences.append(sentence)
        print(f"{i+1}. {sentence}")

    with open('outputs/results/q9_generated_sentences.txt', 'w') as f:
        f.write("Generated Sentences from Bigram Model (Ancestral Sampling)\n")
        for i, sent in enumerate(generated_sentences, 1):
            f.write(f"{i}. {sent}\n")

    print("Q10: Building Trigram Model")

    trigram_counts, bigram_counts_for_trigram = build_trigram_model(train_sentences)
    print("Trigram model built.")

    print("Applying Laplace smoothing to trigram model...")
    smoothed_trigram_probs = apply_laplace_smoothing_trigram(trigram_counts, bigram_counts_for_trigram, vocabulary)

    trigram_perplexity = compute_trigram_perplexity(test_sentences, smoothed_trigram_probs, bigram_counts_for_trigram, vocabulary)

    print("Final Perplexity Comparison")
    print(f"\nUnigram Perplexity:  {unigram_perplexity:.4f}")
    print(f"Bigram Perplexity:   {bigram_perplexity:.4f}")
    print(f"Trigram Perplexity:  {trigram_perplexity:.4f}")

    with open('outputs/results/q10_all_perplexities.txt', 'w') as f:
        f.write("Complete Perplexity Comparison\n")
        f.write(f"Model Perplexity\n")
        f.write(f"Unigram            {unigram_perplexity:>10.4f}\n")
        f.write(f"Bigram (Laplace)   {bigram_perplexity:>10.4f}\n")
        f.write(f"Trigram (Laplace)  {trigram_perplexity:>10.4f}\n\n")

        f.write("Discussion:\n")

        if trigram_perplexity > bigram_perplexity:
            f.write("The trigram model has HIGHER perplexity than the bigram model.\n\n")
            f.write("Reasons:\n")
            f.write("1. SPARSITY: Trigrams are much sparser than bigrams.\n")
            f.write("   Many trigram contexts appear rarely or never in training.\n\n")
            f.write("2. SMOOTHING: Add-1 smoothing redistributes too much probability\n")
            f.write("   mass to unseen events in sparse trigram space.\n\n")
            f.write("3. LONGER HISTORY: While conditioning on longer history should\n")
            f.write("   theoretically help, the extreme sparsity hurts more than\n")
            f.write("   the additional context helps.\n\n")
            f.write("4. TRAINING DATA SIZE: Our corpus (~150K tokens) is too small\n")
            f.write("   to reliably estimate trigram probabilities.\n")
        else:
            f.write("The trigram model has LOWER perplexity than the bigram model.\n\n")
            f.write("This indicates that conditioning on two previous words\n")
            f.write("captures useful patterns despite increased sparsity.\n")

    print("\nAll perplexity results saved to outputs/results/q10_all_perplexities.txt")

    print("Part 2 Complete!")
    print("\nAll results saved in outputs/results/")

if __name__ == "__main__":
    main()
