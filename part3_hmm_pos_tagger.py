import nltk
import numpy as np
from collections import defaultdict, Counter
import os

try:
    nltk.data.find('corpora/brown')
except LookupError:
    print("Downloading Brown corpus...")
    nltk.download('brown')

try:
    nltk.data.find('taggers/universal_tagset')
except LookupError:
    print("Downloading universal tagset...")
    nltk.download('universal_tagset')

os.makedirs('outputs/plots', exist_ok=True)
os.makedirs('outputs/results', exist_ok=True)

def load_brown_corpus():
    from nltk.corpus import brown
    tagged_sents = list(brown.tagged_sents(tagset='universal'))
    return tagged_sents

def split_data(data, train_ratio=0.8):
    split_point = int(len(data) * train_ratio)
    train = data[:split_point]
    test = data[split_point:]
    return train, test

def estimate_transition_probs(train_data, smoothing=1.0):
    transition_counts = defaultdict(lambda: defaultdict(int))
    tag_counts = defaultdict(int)

    for sentence in train_data:
        prev_tag = '<START>'
        tag_counts['<START>'] += 1

        for word, tag in sentence:
            transition_counts[prev_tag][tag] += 1
            tag_counts[tag] += 1
            prev_tag = tag

    all_tags = set(tag_counts.keys())
    all_tags.discard('<START>')

    transition_probs = defaultdict(lambda: defaultdict(float))
    V = len(all_tags)

    for prev_tag in transition_counts:
        total_count = sum(transition_counts[prev_tag].values())
        for tag in all_tags:
            count = transition_counts[prev_tag][tag]
            transition_probs[prev_tag][tag] = (count + smoothing) / (total_count + smoothing * V)

    total_start = sum(transition_counts['<START>'].values())
    for tag in all_tags:
        count = transition_counts['<START>'][tag]
        transition_probs['<START>'][tag] = (count + smoothing) / (total_start + smoothing * V)

    return transition_probs, all_tags

def estimate_emission_probs(train_data, all_tags, smoothing=1.0):
    emission_counts = defaultdict(lambda: defaultdict(int))
    tag_counts = defaultdict(int)
    vocabulary = set()

    for sentence in train_data:
        for word, tag in sentence:
            emission_counts[tag][word.lower()] += 1
            tag_counts[tag] += 1
            vocabulary.add(word.lower())

    emission_probs = defaultdict(lambda: defaultdict(float))
    V = len(vocabulary)

    for tag in all_tags:
        total_count = tag_counts[tag]
        for word in vocabulary:
            count = emission_counts[tag][word]
            emission_probs[tag][word] = (count + smoothing) / (total_count + smoothing * V)

    return emission_probs, vocabulary

def viterbi(sentence, transition_probs, emission_probs, all_tags):
    n = len(sentence)
    tags_list = list(all_tags)
    num_tags = len(tags_list)

    viterbi_matrix = np.zeros((num_tags, n))
    backpointer = np.zeros((num_tags, n), dtype=int)

    tag_to_idx = {tag: i for i, tag in enumerate(tags_list)}

    word = sentence[0].lower()
    for i, tag in enumerate(tags_list):
        trans_prob = transition_probs['<START>'].get(tag, 1e-10)
        emis_prob = emission_probs[tag].get(word, 1e-10)
        viterbi_matrix[i, 0] = np.log(trans_prob) + np.log(emis_prob)

    for t in range(1, n):
        word = sentence[t].lower()
        for i, curr_tag in enumerate(tags_list):
            emis_prob = emission_probs[curr_tag].get(word, 1e-10)

            max_score = -np.inf
            max_idx = 0

            for j, prev_tag in enumerate(tags_list):
                trans_prob = transition_probs[prev_tag].get(curr_tag, 1e-10)
                score = viterbi_matrix[j, t-1] + np.log(trans_prob) + np.log(emis_prob)

                if score > max_score:
                    max_score = score
                    max_idx = j

            viterbi_matrix[i, t] = max_score
            backpointer[i, t] = max_idx

    best_path = []
    last_idx = np.argmax(viterbi_matrix[:, -1])
    best_path.append(tags_list[last_idx])

    for t in range(n-1, 0, -1):
        last_idx = backpointer[last_idx, t]
        best_path.append(tags_list[last_idx])

    best_path.reverse()
    return best_path

def evaluate_tagger(test_data, transition_probs, emission_probs, all_tags, vocabulary):
    correct_total = 0
    total_tokens = 0

    correct_seen = 0
    total_seen = 0

    correct_unseen = 0
    total_unseen = 0

    mistagged_examples = []

    for sentence in test_data:
        words = [word for word, tag in sentence]
        gold_tags = [tag for word, tag in sentence]

        pred_tags = viterbi(words, transition_probs, emission_probs, all_tags)

        for i, (word, gold_tag, pred_tag) in enumerate(zip(words, gold_tags, pred_tags)):
            total_tokens += 1
            is_seen = word.lower() in vocabulary

            if is_seen:
                total_seen += 1
                if pred_tag == gold_tag:
                    correct_seen += 1
                    correct_total += 1
                else:
                    if len(mistagged_examples) < 50:
                        mistagged_examples.append((word, gold_tag, pred_tag, "seen"))
            else:
                total_unseen += 1
                if pred_tag == gold_tag:
                    correct_unseen += 1
                    correct_total += 1
                else:
                    if len(mistagged_examples) < 50:
                        mistagged_examples.append((word, gold_tag, pred_tag, "OOV"))

    overall_accuracy = correct_total / total_tokens if total_tokens > 0 else 0
    seen_accuracy = correct_seen / total_seen if total_seen > 0 else 0
    unseen_accuracy = correct_unseen / total_unseen if total_unseen > 0 else 0

    return overall_accuracy, seen_accuracy, unseen_accuracy, mistagged_examples

def analyze_errors(mistagged_examples):
    error_categories = {
        'OOV': [],
        'NN_VB_ambiguity': [],
        'ADJ_NOUN_confusion': [],
        'sparse_transition': [],
        'other': []
    }

    for word, gold, pred, word_type in mistagged_examples[:30]:
        if word_type == "OOV":
            error_categories['OOV'].append((word, gold, pred))
        elif (gold == 'NOUN' and pred == 'VERB') or (gold == 'VERB' and pred == 'NOUN'):
            error_categories['NN_VB_ambiguity'].append((word, gold, pred))
        elif (gold == 'ADJ' and pred == 'NOUN') or (gold == 'NOUN' and pred == 'ADJ'):
            error_categories['ADJ_NOUN_confusion'].append((word, gold, pred))
        else:
            error_categories['other'].append((word, gold, pred))

    return error_categories

def main():
    print("Part 3: HMM POS Tagger with Viterbi Algorithm")

    print("\nLoading Brown corpus...")
    tagged_sentences = load_brown_corpus()
    print(f"Total sentences: {len(tagged_sentences)}")

    print("\nSplitting data (80% train, 20% test)...")
    train_data, test_data = split_data(tagged_sentences)
    print(f"Training sentences: {len(train_data)}")
    print(f"Test sentences: {len(test_data)}")

    print("Q11: Estimating Transition and Emission Probabilities (MLE + Add-1)")


    print("\nEstimating transition probabilities...")
    transition_probs, all_tags = estimate_transition_probs(train_data, smoothing=1.0)

    print("Estimating emission probabilities...")
    emission_probs, vocabulary = estimate_emission_probs(train_data, all_tags, smoothing=1.0)

    print(f"\nNumber of unique tags: {len(all_tags)}")
    print(f"Vocabulary size: {len(vocabulary)}")

    print("\n5 Most Probable Transitions from NOUN:")
    if 'NOUN' in transition_probs:
        noun_transitions = sorted(transition_probs['NOUN'].items(), key=lambda x: x[1], reverse=True)[:5]
        for tag, prob in noun_transitions:
            print(f"NOUN -> {tag:10s} : {prob:.6f}")

    print("\n5 Most Probable Emissions from VERB:")
    if 'VERB' in emission_probs:
        verb_emissions = sorted(emission_probs['VERB'].items(), key=lambda x: x[1], reverse=True)[:5]
        for word, prob in verb_emissions:
            print(f"VERB -> {word:15s} : {prob:.6f}")

    with open('outputs/results/q11_probabilities.txt', 'w') as f:
        f.write("Q11: Transition and Emission Probabilities\n")

        f.write("5 Most Probable Transitions from NOUN:\n")
        if 'NOUN' in transition_probs:
            noun_transitions = sorted(transition_probs['NOUN'].items(), key=lambda x: x[1], reverse=True)[:5]
            for tag, prob in noun_transitions:
                f.write(f"NOUN -> {tag:10s} : {prob:.6f}\n")

        f.write("\n5 Most Probable Emissions from VERB:\n")
        if 'VERB' in emission_probs:
            verb_emissions = sorted(emission_probs['VERB'].items(), key=lambda x: x[1], reverse=True)[:5]
            for word, prob in verb_emissions:
                f.write(f"VERB -> {word:15s} : {prob:.6f}\n")

    print("Q12: Viterbi Algorithm Implementation")
    print("\nViterbi algorithm implemented using dynamic programming.")
    print("- Score matrix: stores best probability up to each cell")
    print("- Backpointer matrix: stores which previous state gave best score")
    print("- Backtracking: recovers best tag sequence")

    print("Q13: Evaluation on Test Set")

    print("\nEvaluating tagger on test data...")
    overall_acc, seen_acc, unseen_acc, mistagged = evaluate_tagger(
        test_data, transition_probs, emission_probs, all_tags, vocabulary
    )

    print(f"\nOverall Token Accuracy:      {overall_acc:.4f} ({overall_acc*100:.2f}%)")
    print(f"Seen Word Accuracy:          {seen_acc:.4f} ({seen_acc*100:.2f}%)")
    print(f"Unseen (OOV) Word Accuracy:  {unseen_acc:.4f} ({unseen_acc*100:.2f}%)")

    print("\nComment:")
    print("Seen words have higher accuracy because the model has learned their")
    print("typical POS tags from training data. Unseen (OOV) words have lower")
    print("accuracy because the model must rely only on transition probabilities")
    print("and smoothing, without specific emission information for those words.")

    with open('outputs/results/q13_accuracy.txt', 'w') as f:
        f.write("Q13: Tagger Evaluation Results\n")
        f.write(f"Overall Token Accuracy:      {overall_acc:.4f} ({overall_acc*100:.2f}%)\n")
        f.write(f"Seen Word Accuracy:          {seen_acc:.4f} ({seen_acc*100:.2f}%)\n")
        f.write(f"Unseen (OOV) Word Accuracy:  {unseen_acc:.4f} ({unseen_acc*100:.2f}%)\n\n")
        f.write("Comment:\n")
        f.write("Seen words have higher accuracy because the model has learned their\n")
        f.write("typical POS tags from training data. Unseen (OOV) words have lower\n")
        f.write("accuracy because the model must rely only on transition probabilities\n")
        f.write("and smoothing, without specific emission information for those words.\n")

    print("Q14: Error Analysis")

    print("\n10 Mistagged Examples:")
    print(f"{'Token':<15} {'Gold Tag':<12} {'Predicted':<12} {'Error Type'}")

    error_categories = analyze_errors(mistagged)

    selected_errors = []
    for category in ['OOV', 'NN_VB_ambiguity', 'ADJ_NOUN_confusion', 'other']:
        for word, gold, pred in error_categories[category][:3]:
            if len(selected_errors) < 10:
                reason = {
                    'OOV': 'Out-of-vocabulary word',
                    'NN_VB_ambiguity': 'Lexical ambiguity (noun/verb)',
                    'ADJ_NOUN_confusion': 'Adjective-noun confusion',
                    'other': 'Sparse context or ambiguity'
                }.get(category, 'Unknown')
                selected_errors.append((word, gold, pred, reason))

    for word, gold, pred, reason in selected_errors[:10]:
        print(f"{word:<15} {gold:<12} {pred:<12} {reason}")

    error_counts = {cat: len(examples) for cat, examples in error_categories.items()}
    most_frequent_error = max(error_counts.items(), key=lambda x: x[1])[0]

    print("Error Type Summary:")
    print(f"Most frequent error type: {most_frequent_error}")

    if most_frequent_error == 'OOV':
        print("Reason: Unseen words cannot rely on emission probabilities,")
        print("        making the model depend solely on transition patterns.")
    elif most_frequent_error == 'NN_VB_ambiguity':
        print("Reason: Many English words can function as both nouns and verbs.")
        print("        Context is crucial but sometimes insufficient.")
    else:
        print("Reason: POS tagging faces inherent ambiguity in natural language.")

    with open('outputs/results/q14_error_analysis.txt', 'w') as f:
        f.write("Q14: Error Analysis - 10 Mistagged Examples\n")
        f.write(f"{'Token':<15} {'Gold Tag':<12} {'Predicted':<12} {'Error Type'}\n")

        for word, gold, pred, reason in selected_errors[:10]:
            f.write(f"{word:<15} {gold:<12} {pred:<12} {reason}\n")

        f.write("Summary:\n")
        f.write(f"Most frequent error type: {most_frequent_error}\n\n")

        if most_frequent_error == 'OOV':
            f.write("Reason: Unseen words cannot rely on emission probabilities.\n")
            f.write("The model must depend solely on transition patterns from context.\n")
        elif most_frequent_error == 'NN_VB_ambiguity':
            f.write("Reason: Many English words can function as both nouns and verbs.\n")
            f.write("Context helps but is sometimes insufficient for disambiguation.\n")
        else:
            f.write("Reason: POS tagging inherently faces lexical ambiguity.\n")

    print("Part 3 Complete!")
    print("\nAll results saved in outputs/results/")

if __name__ == "__main__":
    main()
