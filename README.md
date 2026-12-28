# Spam and Ham Classification

A Python notebook project for classifying SMS messages as spam or ham using text preprocessing and Multinomial Naive Bayes.

## Included notebooks

| Notebook | Feature representation |
| --- | --- |
| [`BOW.ipynb`](BOW.ipynb) | Bag of Words using `CountVectorizer` |
| [`TF-IDF.ipynb`](TF-IDF.ipynb) | TF-IDF using `TfidfVectorizer` |

Both notebooks load the bundled tab-separated `sms-spam-collection` file, remove nonalphabetic characters, lowercase the text, remove English stopwords, lemmatize tokens, and split messages into training and test sets (80/20, random seed 42). The vectorizers use unigrams and bigrams with up to 2,500 features; they are fitted on the training data only. Each notebook trains a Multinomial Naive Bayes classifier and reports test accuracy and a classification report.

Word2Vec and average Word2Vec are possible extensions, not implementations included in this repository.

## Run locally

```bash
git clone https://github.com/SyedMaaz28/Simple-Spam-Ham-Classification.git
cd Simple-Spam-Ham-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt notebook
python -m nltk.downloader stopwords wordnet
jupyter notebook
```

On Windows, use `.venv\Scripts\activate` to activate the virtual environment. Start Jupyter in the repository root so the relative dataset path resolves. Open either notebook, choose the environment's Python kernel, and run its cells in order.

## Evaluation notes

The notebooks encode labels with `pandas.get_dummies` and select the first dummy column. Check the resulting class mapping before interpreting the classification report. Accuracy alone can be misleading on imbalanced spam datasets; inspect the class-level precision, recall and F1 scores as well. These notebooks are learning examples, not a production spam filter.
