# NLU Assignment 1

This assignment contains three parts: Zipf's Law and Corpus Analysis, Language Models, and HMM POS Tagger.

## Setup

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Running the Code

Each part can be run independently with a single command:

### Part 1: Zipf's Law and Corpus Analysis
```bash
python part1_zipf_analysis.py
```

This will:
- Analyze the English corpus from Data_to_Students folder
- Generate frequency rankings and Zipf's Law plots
- Compute Type-Token Ratio (TTR) and Standardized TTR
- Save all results in `outputs/results/` and plots in `outputs/plots/`

### Part 2: Language Model
```bash
python part2_language_model.py
```

This will:
- Build unigram, bigram, and trigram language models
- Apply Laplace smoothing
- Compute perplexity on test set
- Generate random sentences using ancestral sampling
- Save all results in `outputs/results/`

### Part 3: HMM POS Tagger
```bash
python part3_hmm_pos_tagger.py
```

This will:
- Train HMM POS tagger on Brown corpus
- Implement Viterbi algorithm from scratch
- Evaluate on test set
- Analyze tagging errors
- Save all results in `outputs/results/`


## Data Used

- **Part 1 & 2**: English corpus from `Data_to_Students/` folder
  - train_en_10000.csv
  - dev_en_1000.csv
  - test_en_1000.csv

- **Part 3**: NLTK Brown corpus (automatically downloaded)

## Notes

- First run will download NLTK Brown corpus automatically
- All outputs are saved automatically
- Each script can be run independently
- Total runtime: approximately 2-5 minutes depending on system
