# Which Spotify songs should a playlist editor review first?

Joseph Bush and Tzach Cohen, DS24 Machine Learning

## Get the data

**Run notebook 01.** It downloads [30,000 Spotify Songs from Kaggle](https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs) to `data/raw/spotify_songs.csv` and verifies the file. No key is needed. If the download service is unavailable, extract the original CSV from the linked dataset into that folder. Keep its filename and contents unchanged.

[Download the project](https://github.com/Bush-Code/spotify-hit-prediction/archive/refs/heads/main.zip) · [Project overview](docs/Project_Overview.docx) · [Presentation with speaker notes](docs/Presentation.pptx)

## Run in Cursor or JupyterLab

Open the extracted folder containing this README. The notebooks include their outputs. To run them yourself, select a Python 3.13 kernel with the packages in [requirements.txt](requirements.txt). We used Python 3.13.15 on a CPU. On macOS, XGBoost requires OpenMP. If missing, install it with `brew install libomp`.

For a new environment, start at the project root.

**macOS or Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

In Cursor, use the Python interpreter in `.venv` as your notebook kernel instead of launching JupyterLab. You can also use the course kernel if its package versions match. First use needs internet access for the packages and the Kaggle file. Subsequent runs reuse the local CSV.

Choose **Run All** in each notebook in this order, using a fresh kernel each time. Wait for each notebook to finish. Keep the notebooks and `src` folders together.

| Notebook | What it does | What it creates |
|---|---|---|
| [01 Data preparation and EDA](notebooks/01_data_preparation_and_eda.ipynb) | Counts one recording per matched song, sets aside the test songs and explores training data | `data/processed/train.parquet`, `test.parquet` and [data profile](reports/raw_profile.html) |
| [02 Cleaning and features](notebooks/02_cleaning_and_features.ipynb) | Checks missing values and outliers, builds 21 inputs and illustrates artist encoding | `data/processed/features.parquet` |
| [03 Modeling and evaluation](notebooks/03_modeling_and_evaluation.ipynb) | Compares feature groups, reproduces the two-song example, tunes the leading models and scores the test set | [Results](reports/results.json), [predictions](reports/test_predictions.csv) and [figures](reports/figures) |

After running all three, run `python src/check_results.py` from the project root in the same environment. On Windows use `.\.venv\Scripts\python.exe src/check_results.py`. The script checks the split, the recording choices, the two-song example and the metrics.

## What we learned

We defined a hit as a Spotify popularity score of at least 60. We kept 24,888 recordings from 32,833 playlist entries. Training used 19,910 songs. The remaining 4,978 formed our internal test set. We reused the source and split from an earlier revision.

We held the XGBoost settings fixed and added information in stages. Mean validation average precision (AP) rose from 0.338 with sound alone to 0.409 with genre and 0.463 with dates. Artist information raised it to 0.555. Two title flags brought it to 0.565. When artists did not overlap across folds, AP fell to 0.419.

In one validation fold, Satellite ranked ahead of Blame on sound alone. Adding artist information reversed the order. We deliberately picked this example to show a reversal. See notebook 03, section 1, for the numbers behind it.

| Test result | Value |
|---|---:|
| Average precision | 0.559 |
| ROC AUC | 0.806 |
| Precision | 44.2% |
| Recall | 70.7% |
| F1 | 0.543 |
| Accuracy | 74.5% |

For yes or no decisions we used an F1 cutoff of 0.234, rounded for display. For a fixed review budget we sorted the scores and took the first 5%. That list included **182 hits in 248 songs**, compared with about 53 expected at random. It captured 17% of all test hits.

The ranking may help when scores are missing. If the scores are known, simply sort them. This playlist snapshot cannot establish why a listener chose a song or predict future releases.
