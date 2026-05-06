# BBC News Topic Detection with Unsupervised Learning

A complete, professionally structured pipeline for **unsupervised topic detection** on the BBC News dataset, built for Google Colab. The project compares how different text representations affect the quality and interpretability of K-Means clustering results.

---
### Check the Web Here https://nlp-project-news.vercel.app/
## Overview

This notebook explores whether K-Means clustering can recover the five original BBC news categories (business, entertainment, politics, sport, tech) without using the labels during training. It evaluates five document representations — TF-IDF, three embedding models, and a hybrid — using both quantitative metrics and qualitative interpretation.

---

## Dataset

**BBC News Dataset** — a collection of news articles organized into five topic categories:

| Category      | Description              |
|---------------|--------------------------|
| business      | Finance, markets, economy |
| entertainment | Film, music, celebrity   |
| politics      | Government, elections    |
| sport         | Football, athletics, etc. |
| tech          | Technology and gadgets   |

The dataset should be placed in one of the following locations before running:
- Google Drive: `MyDrive/bbc/`
- Colab local: `/content/bbc/`
- A `.zip` archive containing the `bbc/` folder (uploaded at runtime)

---

## Workflow

| Step | Description |
|------|-------------|
| **0** | Colab environment setup — install dependencies, mount Drive, define output directories |
| **1** | Data loading and exploration — category distribution, article lengths, vocabulary structure |
| **2** | Text preprocessing — separate pipelines for TF-IDF and embeddings, word clouds |
| **3** | TF-IDF clustering — build feature matrix, apply K-Means, evaluate with ARI |
| **4** | Embedding-based clustering — GloVe, fastText, Word2Vec, and a hybrid TF-IDF + GloVe representation |
| **5** | K selection — elbow curves and ARI vs K plots for all representations |
| **6** | Cluster visualization — t-SNE projections, annotated plots, confusion matrices |
| **7** | Failure analysis — misclustered articles, overlapping clusters, final comparison |

---

## Representations Compared

| Method | Description |
|--------|-------------|
| **TF-IDF** | Sparse bag-of-words with bigrams, sublinear TF, trained on BBC corpus |
| **GloVe 300d** | Pre-trained Wikipedia + Gigaword vectors, TF-IDF weighted mean pooling |
| **fastText 300d** | Pre-trained subword vectors from Wikipedia News, same pooling architecture |
| **Word2Vec 300d** | Skip-gram model trained directly on the BBC corpus |
| **Hybrid TF-IDF + GloVe** | Concatenated sparse TF-IDF block + weighted dense GloVe block |

All embedding models use the same downstream architecture: TF-IDF weighted pooling → 300-dimensional document vectors → L2 normalization → K-Means.

---

## Evaluation

Clustering quality is measured with **Adjusted Rand Index (ARI)**, which compares the discovered clusters to the original BBC labels without using those labels during training. ARI = 1.0 means perfect agreement; ARI = 0.0 means random assignment.

Additional metrics reported:
- **Silhouette score** — internal cluster compactness
- **Failure rate** — percentage of articles in a cluster whose dominant label doesn't match their true category
- **t-SNE projections** — 2D visualization of cluster separation and overlap

---

## Requirements

```
gensim
wordcloud
scikit-learn
pandas
numpy
matplotlib
scipy
```

Install automatically on first run (Google Colab handles most dependencies):

```python
pip install gensim wordcloud
```

---

## Usage

1. Open the notebook in **Google Colab**.
2. Place the BBC dataset in Google Drive at `MyDrive/bbc/` or upload a `.zip` during runtime.
3. Run all cells from top to bottom. Checkpoints are saved between major steps so individual sections can be rerun without repeating earlier computation.
4. Final outputs (document vectors, cluster labels, KMeans models, and a downloadable `.zip`) are saved to `/content/bbc_topic_outputs/`.

---

## Outputs

The following files are written to `/content/bbc_topic_outputs/`:

| File | Description |
|------|-------------|
| `df_final.pkl` | Full DataFrame with all cluster assignments |
| `doc_vectors_glove.npy` | GloVe document vectors |
| `doc_vectors_fasttext.npy` | fastText document vectors |
| `doc_vectors_word2vec.npy` | Word2Vec document vectors |
| `hybrid_tfidf_glove_matrix.npz` | Sparse hybrid feature matrix |
| `kmeans_*.pkl` | Fitted KMeans models for each representation |
| `cluster_*_series.pkl` | Cluster label series for each method |

---

## Key Design Decisions

- **Two preprocessing pipelines**: TF-IDF benefits from stop word removal and bigrams; embeddings keep natural language and are truncated to 1000 words for equal-length contribution.
- **TF-IDF weighted pooling**: word vectors are weighted by their TF-IDF score before averaging, giving more influence to topic-specific terms.
- **L2 normalization**: applied before K-Means on dense vectors so the algorithm effectively optimizes cosine distance.
- **Checkpoint system**: intermediate results are pickled so each section can be rerun independently.

---

## Project Structure

```
Final_Notebook.ipynb     # Main notebook (all steps)
README.md                # This file
``
