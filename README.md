# Scientific Claim Source Retrieval (CheckThat! 2025, Task 4b)

Everything is in one notebook, `subtask4b_retrieval.ipynb`, which follows the structure of the organizers' getting-started notebook: import data, run the baseline, evaluate it, then our system, evaluation and export.

## 1. Introduction

Given a tweet that talks about a scientific paper without linking to it, the task is to find that paper in a fixed collection of 7,718 CORD-19 papers and return the 5 most likely candidates, best first. The metric is MRR@5.

Our system is a retrieve-and-rerank pipeline built only from open-source models. No LLM APIs are used; every model runs locally (Hugging Face is only used to download the model weights).

1. BM25 (sparse) and a fine-tuned bge-base bi-encoder (dense) both score every paper for a tweet.
2. The two score lists are normalised per tweet and blended with a weight tuned on dev.
3. A fine-tuned cross-encoder rescores the top candidates, and its scores are blended back with the retrieval scores.

All tuning (BM25 parameters, blend weight, number of reranked candidates, reranker mixing weight) was done on dev only. The test gold file is opened only in section 6 of the notebook.

## 2. Method

**Text preparation**
- Document text = `title. abstract`.
- Tweets are cleaned by removing URLs and @mentions, turning `#hashtag` into `hashtag`, unescaping a few HTML entities and collapsing whitespace.

**Starter baseline (sections 2 and 3)**
- The organizers' BM25 with `rank_bm25`, whitespace tokenization and raw tweet text, evaluated on train and dev. Its numbers are printed in section 3 of the notebook.

**Stage A: BM25**
- Our own implementation on a scikit-learn `CountVectorizer` (lowercase, English stop words), scored with sparse matrix products.
- `k1` and `b` are picked by grid search on dev (`k1` in {0.9, 1.2, 1.5, 2.0}, `b` in {0.5, 0.75, 0.9}).

**Stage B: Dense retrieval**
- Base model: `BAAI/bge-base-en-v1.5` with the standard bge query instruction prefix on tweets.
- Fine-tuned on the 12,853 training tweets with `MultipleNegativesRankingLoss`. Each example is (tweet, gold paper, hard negative). The hard negative is sampled from the top 10 non-gold results of a BM25 + zero-shot dense blend.
- `NoDuplicatesDataLoader` keeps the same paper from appearing twice in a batch, which would create false in-batch negatives.
- Batch size 32, 2 epochs, learning rate 2e-5, 10% warmup, max sequence length 256, mixed precision on GPU.

**Stage C: Hybrid fusion**
- Each system's scores are z-normalised per tweet, then `w * dense + (1 - w) * bm25`.
- `w` is searched on dev from 0 to 1 in steps of 0.05. A Reciprocal Rank Fusion (k = 60) variant is reported as an ablation.

**Stage D: Cross-encoder reranking**
- Base model: `cross-encoder/ms-marco-MiniLM-L-12-v2`, fine-tuned on (tweet, paper) pairs. Each training tweet gives 1 positive and 4 negatives sampled from its 30 mined hard negatives.
- 1 epoch, batch size 32, learning rate 3e-5, max length 320.
- At inference the top-N hybrid candidates are reranked. The final score is `alpha * z(cross-encoder) + (1 - alpha) * z(hybrid)`, with `N` in {10, 20, 30} and `alpha` in {0.0, 0.1, ..., 1.0} tuned on dev.

## 3. Results

Measured on the provided dev and test sets. The starter notebook's BM25 baseline (whitespace tokenization, raw tweets) scores MRR@1 0.5050 and MRR@5 0.5519 on dev.

| System | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---|---|---|
| BM25 (tuned) | 0.5907 | 0.6411 | 0.4654 | 0.5240 |
| Dense, zero-shot bge-base | 0.5379 | 0.6000 | 0.4440 | 0.5074 |
| Dense, fine-tuned bge-base | 0.5864 | 0.6517 | 0.5277 | 0.6030 |
| BM25 + zero-shot dense (weighted) | 0.6407 | 0.6898 | 0.5180 | 0.5769 |
| BM25 + fine-tuned dense (RRF) | 0.6307 | 0.6917 | 0.5339 | 0.6037 |
| BM25 + fine-tuned dense (weighted) | 0.6679 | 0.7220 | 0.5781 | 0.6444 |
| **BM25 + fine-tuned dense + cross-encoder (final)** | **0.6814** | **0.7341** | **0.5968** | **0.6589** |

Settings chosen on dev: BM25 `k1 = 1.2`, `b = 0.9`; blend weight 0.75 on the dense scores; the cross-encoder reranks the top 10 candidates with weight `alpha = 0.3` (saved in `artifacts/tuned_params.json`). The official `evaluate_4b.py` gives the same numbers as the table for the final system: dev MRR@1 0.6814 and MRR@5 0.7341, test MRR@1 0.5968 and MRR@5 0.6589.

What each component adds (test MRR@5): fine-tuning the dense model gives the biggest single jump (0.5074 to 0.6030), blending it with BM25 adds about 4 points (0.6444), and the cross-encoder adds about 1.5 points on top (0.6589).

## 4. Discussion

This project used the following parts of the course. For sparse retrieval we implemented BM25 ourselves, covering tokenisation, stop-word removal, inverted-index style sparse matrices, term-frequency saturation, document-length normalisation and IDF, and tuned `k1` and `b` on dev. For dense retrieval we used a bi-encoder (`bge-base-en-v1.5`) that maps tweets and papers into one vector space and ranks by cosine similarity, and fine-tuned it with a contrastive loss using in-batch and mined hard negatives. We combined the sparse and dense systems with z-score normalisation and a weighted sum, and compared it with Reciprocal Rank Fusion. We added a second ranking stage with a cross-encoder that reads the tweet and paper together, which is the standard retrieve-and-rerank design. We evaluated with MRR@1 and MRR@5, followed a strict train/dev/test protocol (all tuning on dev, test scored once at the end), and ran an ablation to show what each component adds.

## 5. How to run

Using the saved weights (skips training): download `dense_reranker_finetuned.zip` from the [Releases page](https://github.com/srishwank/ir-scientific-claim-retrieval/releases/tag/v1.0), unzip it, and move the two folders inside the extracted dense_reranker_finetuned/ folder, dense_finetuned and reranker_finetuned, into artifacts/. The final layout should be artifacts/dense_finetuned/ and artifacts/reranker_finetuned/. The notebook detects them and skips training.

A GPU is needed for the training sections (Kaggle or Colab T4 is enough). The five data files come from the course drive folder (https://drive.google.com/drive/folders/1ax7YegmabfTFYSUCUcmk3T76oINqOijA) and are not stored in this repository. Download them from there first.

**Kaggle**
1. Download the five data files from the [course drive folder](https://drive.google.com/drive/folders/1ax7YegmabfTFYSUCUcmk3T76oINqOijA) and create a private Kaggle dataset with them: `subtask4b_collection_data.pkl` and the four `subtask4b_query_tweets_*.tsv` files.
2. Create a notebook, import `subtask4b_retrieval.ipynb` (File, Import Notebook), add the dataset as an input, set the accelerator to GPU and turn Internet on.
3. Use Save Version, Save & Run All (Commit) to run everything on Kaggle's servers, then download `predictions/test_predictions.tsv` and `results.md` from the Output tab.

**Colab or local**
1. `pip install -r requirements.txt` (or run the first cell of the notebook).
2. Download the five data files from the [course drive folder](https://drive.google.com/drive/folders/1ax7YegmabfTFYSUCUcmk3T76oINqOijA) and put them in a folder called `data` next to the notebook.
3. Run all cells in order.

The notebook writes `predictions/dev_predictions.tsv` and `predictions/test_predictions.tsv`. Section 6 saves the official scorer as `evaluate_4b.py` and runs it on both files. To score by hand:

```bash
python evaluate_4b.py --gold data/subtask4b_query_tweets_dev.tsv --pred predictions/dev_predictions.tsv
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred predictions/test_predictions.tsv
```

Run section 6 only once the system is frozen; it is the only place the test gold file is opened.

## 6. Team

All members receive the same marks for this project.

| Name | Roll number | Contribution |
|---|---|---|
| Konchada Harshith Subudhi | 24AI10032 | Data loading and exploration, tweet cleaning and document text preparation, and the starter BM25 baseline with its evaluation (notebook sections 0 to 3 and 4.a). |
| Katta Srishwan | 24AI10030 | Our BM25 implementation with sparse scoring, the grid search over `k1` and `b` on dev, and the scoring helpers `top_k`, `zscore` and `mrr_at_k` (section 4.b). |
| Ruthvik Devarakonda | 24AI10023 | Dense retrieval: the bge bi-encoder wrapper, hard-negative mining, and fine-tuning with in-batch and hard negatives (sections 4.c and 4.d). |
| Banala Sai Chandan | 24AI10011 | Cross-encoder reranker: training pair construction, fine-tuning, candidate reranking and tuning of the number of candidates and reranker weight on dev (section 4.e and the reranking part of 4.f). |
| Aaron Jason Baptist | 24AI10015 | Score fusion (weighted blend and RRF), the ablation table and result analysis, prediction export, final test scoring with the official scorer, Kaggle runs, and the README and repository (sections 4.f, 5 and 6). |

## What each part of the notebook does

| Section | What it does |
|---|---|
| 0) Setup | Installs the libraries, turns off Weights & Biases logging, creates the `data`, `artifacts` and `predictions` folders and, on Kaggle, copies the data files from the input dataset. |
| 1) Importing data | Loads the collection pickle and the train, dev and test tweet files, and shows their structure with `info()` and `head()`. The test gold file is only named here. |
| 2) Running the baseline | The organizers' `rank_bm25` baseline: whitespace tokenization, raw tweets, top 5 per tweet. |
| 3) Evaluating the baseline | The starter's `get_performance_mrr`, printing MRR@1, 5 and 10 on train and dev. |
| 4.a) Preparing the text and settings | Imports, all hyperparameters in one cell, device selection (CUDA, Apple `mps`, CPU), seeding, tweet cleaning, the `title. abstract` document text, and the lookup tables from `cord_uid` to position. |
| 4.b) Scoring helpers and tuned BM25 | `zscore`, `blend`, `rrf`, `top_k`, `mrr_at_k`; the `BM25Index` class with sparse scoring; a grid search over `k1` and `b` on dev. |
| 4.c) Dense retriever and hard negatives | The `DenseRetriever` wrapper (normalised embeddings, bge query prefix); encodes all papers with the zero-shot model and mines 30 hard negatives per training tweet from a BM25 + zero-shot blend. Cached in `artifacts/hard_negatives.pkl`. |
| 4.d) Fine-tune the dense retriever | Builds (tweet, gold, hard negative) triplets and trains with in-batch plus hard negatives. Skipped if `artifacts/dense_finetuned` exists. |
| 4.e) Fine-tune the cross-encoder | Builds one positive and four negative pairs per tweet and trains the reranker. Skipped if `artifacts/reranker_finetuned` exists. |
| 4.f) Score dev and test | Scores every paper for every dev and test tweet with BM25, zero-shot dense and fine-tuned dense; tunes the blend weights, the number of reranked candidates and the reranker weight on dev; builds the rankings for every ablation. |
| 5) Evaluating on dev and exporting | Prints the dev table, writes `predictions/dev_predictions.tsv` and `predictions/test_predictions.tsv` in the required format, and saves the tuned settings. |
| 6) Final scoring on test | Saves the official scorer, opens the test gold file once, fills the test columns of the table, saves `results.md` and `results.json`, and runs the official scorer on both prediction files. |

Generated files: `artifacts/` holds the fine-tuned models, mined negatives and tuned parameters. `predictions/` holds the two prediction files.

## Data notes (checked on the provided files)

- The collection has 7,718 papers with no missing titles or abstracts, and every gold `cord_uid` is in the collection.
- The dev papers (772) never appear in the training tweets, so dev measures retrieval of papers the models have not been trained on. About 89% of test tweets point to papers that do appear in the training tweets (all test papers appear in train or dev), so the fine-tuned models can behave somewhat differently on test than on dev. Dev-tuned weights are tuned for the harder, unseen-paper case.
- With the cleaned tweets, our BM25 alone reaches dev MRR@1 0.5907 and MRR@5 0.6411 (k1 = 1.2, b = 0.9), measured on the provided dev file.
- Metadata other than title and abstract (authors, journal, date) is not used.
- Seeds are fixed, but GPU training can still vary slightly between machines.
