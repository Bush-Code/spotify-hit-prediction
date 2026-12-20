# Can you spot a Spotify hit by sound alone?

**Joseph Bush and Tzach Cohen** · DS24 Machine Learning

## Data and downloads

**Notebook 1 downloads [30,000 Spotify Songs from Kaggle](https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs) on the first run.** It checks the CSV against the version used for this project. No API key is needed. If Kaggle is unavailable, extract `spotify_songs.csv` from the linked dataset and place it in `data/raw/` under the project root. Keep the original bytes and filename.

[Download the whole project as a ZIP](https://github.com/Bush-Code/spotify-hit-prediction/archive/refs/heads/main.zip) · [Project overview](docs/Project_Overview.docx) · [Presentation with speaker notes](docs/Presentation.pptx)

Unzip the download and open the folder containing this README in Cursor or JupyterLab. Keep the `notebooks` and `src` folders together. The notebooks already contain their outputs, so you can inspect the analysis without training a model.

## Run locally

Use **Python 3.13** and a CPU. We tested Python 3.13.15 with the versions in [requirements.txt](requirements.txt). You need an internet connection to install the packages and fetch the CSV on first use. The analysis then runs locally.

**If you already have the course environment**, select its Python kernel in Cursor and skip the installation. The kernel used for this project is called `Data Science Shared`. A different kernel works if it has the same packages.

**For a new setup**, start in the project root. On macOS, XGBoost also needs the OpenMP library. If it is missing and you use Homebrew, run `brew install libomp`.

### macOS or Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

For Cursor, select the Python interpreter in `.venv` as the notebook kernel instead of starting JupyterLab. In JupyterLab, choose the Python 3 kernel from the environment you just started. If the saved kernel name is unavailable, choose that interpreter manually.

## Run the four notebooks in order

Choose **Run All** in each notebook and wait for it to finish before continuing. Give each notebook a fresh kernel. The first two create the files that the next two read.

1. [Prepare the data and explore the training set](notebooks/01_data_prep_and_eda.ipynb) creates an 80/20 split and the initial data profile.
2. [Clean and build features](notebooks/02_cleansing_and_features.ipynb) compares outlier handling and encodings, then saves the training inputs.
3. [Compare models and evaluate the ranking](notebooks/03_modeling_and_evaluation.ipynb) uses five-fold validation to select a model and a decision threshold, then evaluates the chosen model on the test set.
4. [Run the additional experiments](notebooks/04_additional_experiments.ipynb) checks alternatives on training data. Sections 6 and 7 reproduce the two-song example and trace the first split of one tree.

To verify your run, open a terminal in the project root with the same environment active and run `python src/check_results.py`. On Windows you can use `.\.venv\Scripts\python.exe src/check_results.py`. The check verifies that recordings stay separate, recomputes metrics and checks the example in the slides. The expected test set has **4,978 recordings**, with **182 hits in the top 248**.

## Follow one recording through the notebooks

| Notebook | What to look for | Output |
|---|---|---|
| 01 | Filter for Blame by Calvin Harris. Four playlist entries share one recording ID and one popularity score. Count the recording once before splitting. | `data/processed/train.parquet` and `test.parquet` |
| 02 | Build song length, date and title features. Check that the model cannot see popularity or the hit label. | `data/processed/features.parquet` |
| 03 | Follow a small tree through fit and prediction. Then compare models on five folds, choose a cutoff and evaluate the final ranking. | `reports/test_predictions.csv` and `results.json` |
| 04 | Return to Blame and Satellite. Both stay out of the training fold used to score them. | `reports/classroom_pair.csv` and `artist_example.csv` |

The small tree in notebook 3 is a teaching example. It correctly classified 3,123 of 3,982 validation songs and missed all 859 hits. This explains why we check recall and ranking quality alongside accuracy. Slides 1–12 tell the main story. Slides 13–17 are hidden in the regular PowerPoint slide show and available for questions.

## What changes when we know the artist?

We compared two 2014 songs with similar audio measurements. The sound-only model ranked Satellite above Blame. The artist model reversed that order. The recorded Spotify scores were 35 and 75. We picked the pair to illustrate a reversal and tested the main question across five validation folds. See [the two recordings](reports/classroom_pair.csv) and [the first split](reports/artist_example.csv).

A hit here is a recording with a Spotify popularity score of at least 60. We use the earliest listed recording of each matched artist and title, regardless of popularity. We keep 24,888 recordings, with 19,910 in training and 4,978 in testing.

With fixed boosting settings, five-fold average precision (AP) rose from 0.338 with sound alone to 0.409 with genre and 0.463 with dates. Adding artist information took AP to 0.555. Two title flags took it to 0.565. In a separate check with no overlap in credited artists between folds, AP dropped to 0.419.

## Test results

The model ranked 182 hits among its top 248 songs (73.4%). A random list of the same length would contain about 53 hits. The cutoff of 0.2337 answers a separate question about how to classify the entire catalogue.

| Metric | Test |
|---|---:|
| AP | 0.559 |
| ROC AUC | 0.806 |
| Precision | 0.442 |
| Recall | 0.707 |
| F1 | 0.543 |
| Accuracy | 0.745 |

This is a curated playlist snapshot with existing artist information. We cannot infer future release success or the effect of promotion. This revision uses the same underlying source as an earlier project. Its test set is an internal evaluation, not a new external sample.

## Files

- [Project overview](docs/Project_Overview.docx) and [presentation with speaker notes](docs/Presentation.pptx)
- [Shared helpers](src/spotify_utils.py) for recording titles, features, preprocessing and figures
- [Results](reports/results.json) and [additional experiments](reports/extra_results.json)
- [Individual predictions](reports/test_predictions.csv) for the independent arithmetic checks

The report and slides describe the saved run. Refitting time varies by machine. Changing data or model settings requires refreshing both documents.
