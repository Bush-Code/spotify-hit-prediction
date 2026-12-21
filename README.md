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

We defined a hit as a Spotify popularity score of at least 60. We kept 24,888 recordings from 32,833 playlist entries. Training used 19,910 songs. The remaining 4,978 formed our internal test set. We stratified the split by hit status after sorting the table by track ID. Training contains 4,292 hits and the test set contains 1,073. This is an internal evaluation on a dataset we have used before.

With XGBoost fixed, mean validation average precision (AP) rose from 0.354 with sound to 0.415 with genre and 0.458 with dates. Artist information raised it to 0.546. Two title flags brought it to 0.552.

In one validation fold, How You Love Me ranked ahead of Outside on sound alone. Adding the artist reversed the order. We picked the pair to illustrate this switch. The five-fold results describe the wider sample.

We compared four classifiers and a constant baseline. After tuning, random forest narrowly led XGBoost in validation (0.5542 versus 0.5525 AP). We chose the forest. When artists did not overlap across folds, its AP fell to 0.416.

| Test result | Value |
|---|---:|
| Average precision | 0.566 |
| ROC AUC | 0.813 |
| Precision | 45.8% |
| Recall | 70.8% |
| F1 | 0.556 |
| Accuracy | 75.7% |

For yes or no decisions we chose a cutoff of about 0.231 using validation F1. For the listening budget we sorted the same test scores and took the first 5%. That list included **194 hits in 248 songs**, compared with about 53 expected at random. It captured 18.1% of all test hits.

The ranking may help when scores are missing. If the scores are known, simply sort them. This playlist snapshot cannot establish why a listener chose a song or predict future releases.

## Find the examples during the presentation

Search the notebook comments for a slide number. For example, search for `Slide 2` in notebook 01 to see why Blame appears four times. Use `Slide 4` in notebook 02 for the artist and title features. Notebook 01 also covers correlations on `Slide 5` and the full heatmap on `Slide 6`. The scatter plots show the same 450 training songs sampled with `random_state=42`. The correlations use all 19,910 training songs.

Notebook 03 shows the two songs on `Slide 7`, the information experiment on `Slide 8`, the model comparison on `Slide 9`, the forest score for Purpose on `Slide 10` and the listening budget on `Slide 11`.

In PowerPoint, start the slide show for slides 1–13. On slide 7, ask for a vote before revealing the answers. Slide 13 closes the talk. The three hidden slides (14–16) cover encoding and importance, classification errors and the sound correlations.
