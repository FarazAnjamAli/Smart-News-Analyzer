# Smart News Analyzer

An end-to-end Natural Language Processing pipeline for news articles.
Course project for **AIC365 – Natural Language Processing**, COMSATS University Islamabad.

**Group members:** Faraz Ali (FA23-BDS-049) · Saad Ahmad (FA23-BDS-060)

One news article goes in and passes through every NLP step we studied. The result is its category, key facts, names, topic and summary. You can also ask questions about the news, and the system says "not found" when the articles have no answer.

![Dashboard](docs/app.png)

## What is inside

| Step | Concepts | Lab |
|---|---|---|
| Data acquisition | text files, PDF, Word, HTML, encoding, pandas | 1, 2 |
| Regex and tokenization | money, dates, percentages, NLTK vs spaCy, sentence segmentation | 3 |
| Cleaning | stop words, stemming, lemmatization, edit distance, spelling correction | 4 |
| Language models | bigram, trigram, perplexity, five smoothing settings | 5 |
| Classification | Bag-of-Words, TF-IDF, Naive Bayes, Logistic Regression, confusion matrix | 6 |
| POS and NER | keywords, entities, custom EntityRuler | 7 |
| Topic modeling | LDA, LSA, coherence, pyLDAvis | 8 |
| Embeddings | co-occurrence, Word2Vec, GloVe, analogies, PCA, bias | 9, 10 |
| Neural networks | RNN, LSTM, GRU with packed sequences | 11 |
| Attention and Transformers | seq2seq date converter with and without attention, DistilBERT, BERT NER | 12 |
| Large language models | tokenizers, decoding, T5 summary, ROUGE, prompting, RAG | 13 |

## Results

Same train (1,463) / validation (313) / test (314) split for every model.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| **Logistic Regression + TF-IDF** | **0.990** | **0.990** |
| Logistic Regression + GloVe | 0.978 | 0.976 |
| Naive Bayes + TF-IDF | 0.959 | 0.956 |
| GRU | 0.844 | 0.838 |
| LSTM | 0.806 | 0.795 |
| RNN | 0.631 | 0.619 |

![Model comparison](figures/model_comparison.png)

- **Language model:** Witten-Bell is the best bigram smoothing (perplexity 110.8; Laplace 602.9; no smoothing gives infinity).
- **Topics:** LDA found 8 topics without labels, and 86.6% of articles sit in a topic that matches their real category.
- **Attention:** the date converter with attention gets 100% of 800 test dates right; without attention, 4%.
- **Question search (TF-IDF):** the correct article is first for 58.7% of questions and in the top 3 for 76.0%.

![Attention heatmap](figures/attention.png)

## How to run

**Notebook (all steps):** open `Smart_News_Analyzer.ipynb` in Google Colab, choose a T4 GPU, then *Run all*. The data downloads automatically.

The saved outputs come from a CPU run without access to Hugging Face. The cells that use Hugging Face models (DistilBERT, BERT NER, GPT-2, T5, Flan-T5, MiniLM) therefore have no saved output yet; they fill in when you run the notebook in Colab.

**Dashboard (no GPU needed):** four tabs: results dashboard, article analyzer, question answering and typing helper.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

The first start downloads the articles and trains the small models.

## Files

```
Smart_News_Analyzer.ipynb   full project with explanations and results
app.py                      Streamlit dashboard and demo
run_app.bat                 starts the dashboard on Windows
figures/                    charts and the interactive topic map (lda_topics.html)
models/date_model.pt        trained attention model for dates
models/results.json         all scores
```

## Dataset

BBC News: 2,225 articles from 2004-2005 in five categories, from the authors' page [derekgreene/bbc-datasets](https://github.com/derekgreene/bbc-datasets). The articles belong to the BBC and are available for non-commercial research only, so they are downloaded at run time and not stored here.

> D. Greene and P. Cunningham. "Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering", ICML 2006.
