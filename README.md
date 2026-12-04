# Banking Customer Intent Classification

Routes customer messages to the right banking intent (lost card, exchange rate, failed transfer and 74 more) with classic NLP. The best model reaches **90.0% accuracy** on a held-out set and **90.4%** in 5-fold cross-validation, up from 85.3% for the first baseline.

![Model comparison](reports/model_comparison.png)

## The problem

A bank's support inbox receives thousands of short, informal messages a day. Sending each one to the right team or automated answer by hand is slow. This project classifies a message into one of 77 intents so it can be routed automatically.

## Data

- 9,993 labelled customer messages in `data/train.csv`, 77 intents, 35 to 187 messages per intent
- 3,076 unlabelled messages in `data/test.csv`
- Messages are short: 12 words on average
- Source: the messages and intents come from [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI (Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders"), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This copy uses a competition-style split (hashed ids, unlabelled test set), so row counts differ slightly from the original 10,003 / 3,080.

## Approach

1. Clean the text (lowercase, strip punctuation).
2. Turn it into TF-IDF features. The best model combines word 1-2 grams with character 2-5 grams, which copes better with typos and word variants ("card", "cards", "carrd").
3. Compare three classifiers on the same stratified 80/20 split, then confirm the best one with 5-fold cross-validation.
4. Train the best model on all labelled data and predict the test set (`submission.csv`).

## Results

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| TF-IDF words + characters + LinearSVC | 90.0% | 89.9% |
| TF-IDF words 1-2 grams + LogReg | 88.2% | 88.2% |
| Baseline: TF-IDF words + LogReg (`main.py`) | 85.3% | 84.9% |

5-fold cross-validation of the best model: 90.4% accuracy (folds from 89.7% to 90.8%), so the hold-out number is stable.

Where it still struggles: intents that share vocabulary. The most frequent confusion is between two intents about exchange rates and card payments abroad, for example "When I was traveling abroad, the exchange rate was applied wrong." The full list is in [`reports/results.md`](reports/results.md).

![Hardest intents](reports/hardest_intents.png)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                     # original baseline
python evaluate.py                 # model comparison, figures and submission.csv
```

## Next steps

- Compare with a sentence-embedding model and an LLM zero-shot classifier on the same split
- Add a confidence threshold so uncertain messages go to a human
- Serve the model behind a small FastAPI endpoint

## Tech

Python, pandas, scikit-learn, matplotlib
