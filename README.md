# Machine Learning Playlist

My day-by-day Jupyter notebooks from working through a "100 Days of Machine Learning" YouTube playlist.

![Python](https://img.shields.io/badge/python-3-blue) ![Jupyter](https://img.shields.io/badge/jupyter-notebooks-orange)

## What it is

Practice notebooks, not an original project. The `dayNN-*` folders (notebooks, datasets and video links)
follow the playlist and its companion `100-days-of-machine-learning` repo, covering data loading, EDA and
feature engineering up to scikit-learn pipelines. The day numbers are the playlist's, so there are gaps
(no day 23, days 1-12 and 14 are not here).

## Contents

| Path | Topic | What the notebook does |
|---|---|---|
| [`Tensors.ipynb`](Tensors.ipynb) | Tensors | NumPy scalars, vectors, matrices and 3D-5D arrays (text, image, video shapes) |
| [`Day13ipynb.ipynb`](Day13ipynb.ipynb) | First ML model | Student placement prediction: logistic regression, decision-region plot, pickling the model. Needs `placement.csv`, which is not in the repo |
| [`day15 - working with csv files/`](day15%20-%20working%20with%20csv%20files) | CSV files | `pd.read_csv` options: URL, `sep`, `index_col`, `dtype`, `parse_dates`, `converters`, `na_values`, `chunksize` |
| [`day16 - working-with-json-and-sql/`](day16%20-%20working-with-json-and-sql) | JSON and SQL | `pd.read_json` (file and URL) and `pd.read_sql_query` against a local MySQL `world` database |
| [`day17-api-to-dataframe/`](day17-api-to-dataframe) | APIs | Pulls top-rated movies from the TMDB API into a DataFrame and saves `movies.csv` |
| [`day18-pandas-dataframe-using-web-scraping/`](day18-pandas-dataframe-using-web-scraping) | Web scraping | `requests` + BeautifulSoup to build a DataFrame of company names, ratings and review counts from a listing site |
| [`day19-understanding-your-data-descriptive-stats/`](day19-understanding-your-data-descriptive-stats) | Know your data | Shape, dtypes, missing values, `describe`, duplicates, correlation on Titanic `train.csv` |
| [`day20-univariate-analysis/`](day20-univariate-analysis) | Univariate EDA | Countplot, pie chart, histogram, distplot, boxplot |
| [`day21-bivariate-analysis/`](day21-bivariate-analysis) | Bivariate EDA | Scatter, bar, box, dist, heatmap, clustermap, pair and line plots (tips, Titanic, flights, iris) |
| [`day22-pandas-profiling/`](day22-pandas-profiling) | Automated EDA | `pandas_profiling.ProfileReport` on Titanic, saved as `output.html` |
| [`day24-standardization/`](day24-standardization) | Standardization | `StandardScaler` and its effect on logistic regression and decision tree (Social Network Ads) |
| [`day25-normalization/`](day25-normalization) | Normalization | `MinMaxScaler` on the wine dataset |
| [`day26-ordinal-encoding/`](day26-ordinal-encoding) | Ordinal encoding | `OrdinalEncoder` and `LabelEncoder` on `customer.csv` |
| [`day27-one-hot-encoding/`](day27-one-hot-encoding) | One-hot encoding | `pd.get_dummies`, K-1 encoding, sklearn `OneHotEncoder`, grouping rare categories (`cars.csv`) |
| [`day28-column-transformer/`](day28-column-transformer) | ColumnTransformer | Imputing + encoding by hand vs. with `ColumnTransformer` (`covid_toy.csv`) |
| [`day29-sklearn-pipelines/`](day29-sklearn-pipelines) | Pipelines | Titanic decision tree with and without `Pipeline`, plus notebooks that load the pickled models (`pipe.pkl`, `model/*.pkl`) to predict |

Other files:

- [`ML.md`](ML.md): short notes on what ML is and how it differs from traditional programming.
- [`NOTEBOOK_DOCUMENTATION.md`](NOTEBOOK_DOCUMENTATION.md): write-up of a separate child malnutrition risk notebook (PCA + logistic regression). That notebook and its dataset are not in this repo.

## Tech

Python 3, Jupyter, pandas, NumPy, matplotlib, seaborn, scikit-learn, plus `requests`, BeautifulSoup,
`mysql-connector-python`, `mlxtend` and `pandas-profiling` in individual notebooks.

## How to run

```bash
pip install jupyter pandas numpy matplotlib seaborn scikit-learn requests beautifulsoup4
jupyter notebook
```

Open a notebook from inside its `dayNN` folder so the relative CSV paths resolve. Notes:

- Day 16 (SQL) needs a local MySQL server with the `world` sample database loaded.
- Day 17 needs your own TMDB API key.
- Day 22 uses `pandas_profiling`, which is now published as `ydata-profiling`.
- In day 29, `predict-without-pipeline.ipynb` loads from `models/`, but the pickles are in `model/`.
