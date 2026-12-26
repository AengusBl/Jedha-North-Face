# The North Face — Product Recommendations and Topic Modelling

## Project Overview

This project explores the use of Natural Language Processing (NLP) and unsupervised machine learning to identify similar products in an e-commerce catalogue, generate product recommendations and extract latent topics from product descriptions.

It was completed as part of the Machine Learning module of Jedha's Data Science programme.

**Dataset:** [Product Item Data — Kaggle](https://www.kaggle.com/datasets/cclark/product-item-data), containing 500 product descriptions.

## Methodology

- **Text preprocessing:** HTML removal, stop-word removal and lemmatisation using spaCy.
- **Feature engineering:** TF-IDF vectorisation using 1–4-grams and feature filtering.
- **Product clustering:** Principal Component Analysis (PCA) and DBSCAN with cosine distance, exploring different hyperparameter configurations.
- **Product recommendations:** Development of an interactive Python script suggesting products belonging to the same cluster.
- **Topic modelling:** Latent Semantic Analysis (LSA) using TruncatedSVD, with word clouds and comparisons between extracted topics and DBSCAN clusters.

## Results

### DBSCAN Clustering

Two clustering configurations were retained, illustrating the trade-off between cluster size balance and the number of outliers.

| Metric | Recommendation model | Low-outlier model |
|---|---:|---:|
| Number of clusters | 17 | 23 |
| Outliers | 48 | 6 |
| Outlier rate | 9.6% | 1.2% |
| Standard deviation of cluster sizes | 20.63 | 39.30 |
| Minimum cluster size | 6 | 2 |
| `eps` | 0.7192 | 0.7016 |
| `min_samples` | 7 | 2 |

The 17-cluster configuration was selected for the recommendation script because it provides more balanced cluster sizes and allows five alternative products to be suggested for each non-outlier product.

The 23-cluster configuration reduces the number of outliers to six, at the expense of greater variability in cluster sizes.

### Latent Semantic Analysis

A TruncatedSVD model with 19 components was retained. Comparing the dominant topics of product descriptions with their DBSCAN cluster assignments revealed partial correspondence between the two approaches, although some topics remained difficult to interpret.

## Repository Structure

| File / Directory | Description |
|---|---|
| [EDA.ipynb](EDA.ipynb) | Exploratory data analysis |
| [pre-processing.ipynb](Part_1_DBSCAN/pre-processing.ipynb) | Text preprocessing and feature preparation |
| [research.ipynb](Part_1_DBSCAN/research.ipynb) | DBSCAN experiments, hyperparameter tuning and clustering results |
| [find_similar_items/](Part_1_DBSCAN/find_similar_items/) | Interactive product recommendation tool |
| [research_and_conclusions.ipynb](Part_2_TruncatedSVD/research_and_conclusions.ipynb) | Latent semantic analysis and comparison with DBSCAN clusters |
| [The_North_Face_ecommerce.ipynb](The_North_Face_ecommerce.ipynb) | Original project brief |

## Running the Recommendation Script

From the repository root, navigate to the recommendation script directory and install its dependencies:

```bash
cd Part_1_DBSCAN/find_similar_items
pip install -r requirements.txt
```

Download `sample-data.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/cclark/product-item-data) and place it in a `Data/` subdirectory within `find_similar_items/`.

Generate the clustering data:

```bash
python make_data_files.py
```

Run the recommendation script:

```bash
python find_similar_items.py
```

The script prompts the user for a product ID and randomly selects up to five other products from the same cluster. A fallback selection is provided for products classified as outliers.

## Limitations

- Minimising the number of outliers comes at the expense of cluster size balance.
- Some clusters and latent topics are difficult to interpret semantically.
- Product recommendations are based on cluster membership rather than ranked similarity. Their effectiveness has not been quantitatively evaluated.

## Technologies

Python, Jupyter Notebook, pandas, NumPy, spaCy, scikit-learn, Matplotlib, Plotly and WordCloud.
