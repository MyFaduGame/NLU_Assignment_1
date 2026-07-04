import csv
import re
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.linear_model import LinearRegression
import os

os.makedirs('outputs/plots', exist_ok=True)
os.makedirs('outputs/results', exist_ok=True)

def load_corpus(file_paths):
    ct = []
    for file_path in file_paths:
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                ct.append(row['Sentence_en'])
    return ct

def tokenize(text_list):
    tokens = []
    for text in text_list:
        text = text.lower()
        words = re.findall(r'\b[a-z]+\b', text)
        tokens.extend(words)
    return tokens

def compute_ttr(tokens, size):
    subset = tokens[:size]
    types = len(set(subset))
    return types / size if size > 0 else 0

def compute_sttr(tokens, window_size=1000):
    ttrs = []
    for i in range(0, len(tokens), window_size):
        window = tokens[i:i+window_size]
        if len(window) >= window_size:
            ttr = len(set(window)) / len(window)
            ttrs.append(ttr)
    return np.mean(ttrs) if ttrs else 0

def main():
    print("Part 1: Zipf's Law and Corpus Analysis")

    print("\nLoading corpus...")
    corpus_files = [
        '../Data_to_Students/train_en_10000.csv',
        '../Data_to_Students/dev_en_1000.csv',
        '../Data_to_Students/test_en_1000.csv'
    ]
    corpus_sentences = load_corpus(corpus_files)
    print(f"Loaded {len(corpus_sentences)} sentences")

    print("\nTokenizing corpus...")
    tokens = tokenize(corpus_sentences)
    print(f"Total tokens: {len(tokens)}")

    print("Q1: Top-10 Most Frequent Words")
    word_freq = Counter(tokens)
    sorted_words = word_freq.most_common()

    print("\nRank\tWord\t\tFrequency")
    with open('outputs/results/q1_top10_words.txt', 'w') as f:
        f.write("Rank\tWord\t\tFrequency\n")
        for i, (word, freq) in enumerate(sorted_words[:10], 1):
            line = f"{i}\t{word}\t\t{freq}"
            print(line)
            f.write(line + "\n")

    print("Q2: Zipf's Law Analysis")

    ranks = np.arange(1, len(sorted_words) + 1)
    frequencies = np.array([freq for word, freq in sorted_words])
    non_zero_mask = frequencies > 0
    ranks = ranks[non_zero_mask]
    frequencies = frequencies[non_zero_mask]
    log_ranks = np.log(ranks)
    log_freqs = np.log(frequencies)
    log_ranks_reshaped = log_ranks.reshape(-1, 1)
    model = LinearRegression()
    model.fit(log_ranks_reshaped, log_freqs)
    slope = model.coef_[0]
    intercept = model.intercept_

    print(f"\nLinear Regression Results:")
    print(f"Slope: {slope:.4f}")
    print(f"Intercept: {intercept:.4f}")
    print(f"\nZipf's Law predicts slope approximately -1.0")

    if abs(slope + 1.0) < 0.2:
        print(f"Result: Corpus CONFIRMS Zipf's Law (slope = {slope:.4f})")
    else:
        print(f"Result: Corpus DEVIATES from Zipf's Law (slope = {slope:.4f})")

    with open('outputs/results/q2_zipf_analysis.txt', 'w') as f:
        f.write(f"Zipf's Law Analysis\n")
        f.write(f"="*40 + "\n")
        f.write(f"Slope: {slope:.4f}\n")
        f.write(f"Intercept: {intercept:.4f}\n")
        f.write(f"Expected slope (Zipf's Law): -1.0\n")
        f.write(f"Deviation: {abs(slope + 1.0):.4f}\n")

    plt.figure(figsize=(10, 6))
    plt.scatter(log_ranks, log_freqs, alpha=0.5, s=10, label='Observed')
    plt.plot(log_ranks, model.predict(log_ranks_reshaped), 'r-', linewidth=2,
             label=f'Fitted line (slope={slope:.4f})')
    plt.xlabel('log(rank)', fontsize=12)
    plt.ylabel('log(frequency)', fontsize=12)
    plt.title("Zipf's Law: Log-Log Plot", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/plots/q2_zipf_law.png', dpi=300)
    print("\nPlot saved: outputs/plots/q2_zipf_law.png")

    print("Q3: Grammatical Categories Analysis")
    top_20 = sorted_words[:20]
    bottom_20 = sorted_words[-20:]

    print("\nTop-20 Most Frequent Words:")
    print("Rank\tWord\t\tFrequency")
    for i, (word, freq) in enumerate(top_20, 1):
        print(f"{i}\t{word}\t\t{freq}")

    print("\nBottom-20 Least Frequent Words:")
    print("Rank\tWord\t\tFrequency")
    for i, (word, freq) in enumerate(bottom_20, 1):
        print(f"{i}\t{word}\t\t{freq}")

    with open('outputs/results/q3_top_bottom_20.txt', 'w') as f:
        f.write("Top-20 Most Frequent Words:\n")
        for i, (word, freq) in enumerate(top_20, 1):
            f.write(f"{i}\t{word}\t\t{freq}\n")

        f.write("\n\nBottom-20 Least Frequent Words:\n")
        for i, (word, freq) in enumerate(bottom_20, 1):
            f.write(f"{i}\t{word}\t\t{freq}\n")

    print("\nObservation:")
    print("Top-20 words are dominated by CLOSED-CLASS words (function words)")
    print("such as articles, prepositions, pronouns, and auxiliary verbs.")
    print("Bottom-20 words are OPEN-CLASS words (content words) that appear rarely.")

    # Q4: Type-Token Ratio at different corpus sizes
    print("Q4: Type-Token Ratio Analysis")

    corpus_sizes = [10000, 50000, 100000]
    max_size = len(tokens)
    corpus_sizes = [size for size in corpus_sizes if size <= max_size]
    if max_size not in corpus_sizes:
        corpus_sizes.append(max_size)
    corpus_sizes.sort()

    ttrs = []
    print("\nCorpus Size\t\tTTR")
    for size in corpus_sizes:
        ttr = compute_ttr(tokens, size)
        ttrs.append(ttr)
        print(f"{size}\t\t\t{ttr:.6f}")

    with open('outputs/results/q4_ttr_analysis.txt', 'w') as f:
        f.write("Type-Token Ratio at Different Corpus Sizes\n")
        f.write("Corpus Size\t\tTTR\n")
        for size, ttr in zip(corpus_sizes, ttrs):
            f.write(f"{size}\t\t\t{ttr:.6f}\n")

    plt.figure(figsize=(10, 6))
    plt.plot(corpus_sizes, ttrs, 'o-', linewidth=2, markersize=8, color='blue')
    plt.xlabel('Corpus Size (tokens)', fontsize=12)
    plt.ylabel('Type-Token Ratio (TTR)', fontsize=12)
    plt.title('Type-Token Ratio vs Corpus Size', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/plots/q4_ttr_vs_size.png', dpi=300)
    print("\nPlot saved: outputs/plots/q4_ttr_vs_size.png")

    print("\nObservation:")
    print("TTR decreases as corpus size grows because:")
    print("- Common words get repeated more frequently")
    print("- The rate of discovering new word types slows down")
    print("- Vocabulary growth is sub-linear compared to token growth")

    print("Q5: Standardized TTR (sTTR)")

    window_size = 1000
    sttr_values = []

    print(f"\nUsing window size: {window_size} tokens")
    print("\nCorpus Size\t\tsTTR")

    for size in corpus_sizes:
        subset = tokens[:size]
        sttr = compute_sttr(subset, window_size)
        sttr_values.append(sttr)
        print(f"{size}\t\t\t{sttr:.6f}")

    with open('outputs/results/q5_sttr_analysis.txt', 'w') as f:
        f.write(f"Standardized TTR (window size = {window_size})\n")
        f.write("Corpus Size\t\tsTTR\n")
        for size, sttr in zip(corpus_sizes, sttr_values):
            f.write(f"{size}\t\t\t{sttr:.6f}\n")

    # Plot comparison
    plt.figure(figsize=(12, 6))
    plt.plot(corpus_sizes, ttrs, 'o-', linewidth=2, markersize=8,
             label='TTR', color='blue')
    plt.plot(corpus_sizes, sttr_values, 's-', linewidth=2, markersize=8,
             label=f'sTTR (window={window_size})', color='red')
    plt.xlabel('Corpus Size (tokens)', fontsize=12)
    plt.ylabel('Ratio Value', fontsize=12)
    plt.title('TTR vs Standardized TTR', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/plots/q5_ttr_vs_sttr.png', dpi=300)
    print("\nPlot saved: outputs/plots/q5_ttr_vs_sttr.png")

    print("\nObservation:")
    print("sTTR is more stable across different corpus sizes compared to TTR.")
    print("This makes sTTR more suitable for comparing lexical diversity")
    print("across texts of different lengths.")

    print("Part 1 Complete!")
    print("\nAll results saved in outputs/results/")
    print("All plots saved in outputs/plots/")

if __name__ == "__main__":
    main()
