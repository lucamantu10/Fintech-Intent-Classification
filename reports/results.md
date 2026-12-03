# Results

Data: 9,993 labelled customer messages, 77 intents. Hold-out: stratified 20% (1,999 messages), seed 42.

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| TF-IDF words + characters + LinearSVC | 90.0% | 89.9% |
| TF-IDF words 1-2 grams + LogReg | 88.2% | 88.2% |
| Baseline: TF-IDF words + LogReg (main.py) | 85.3% | 84.9% |

5-fold cross-validation of the best model: 90.4% accuracy (folds from 89.7% to 90.8%).

Most confused pairs (true -> predicted, count, example):

- intent 17 -> intent 76 (5x): "When I was traveling abroad, the exchange rate was applied wrong."
- intent 29 -> intent 37 (4x): "Are there downsides to using a disposable virtual cards?"
- intent 25 -> intent 53 (4x): "my payment was rejected"
- intent 74 -> intent 69 (3x): "Is it really necessary to verify my Identity?"
- intent 66 -> intent 48 (3x): "I haven't received money from a transfer?"
