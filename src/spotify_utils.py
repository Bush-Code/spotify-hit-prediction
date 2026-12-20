"""Shared data and plotting helpers for the Spotify notebooks."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import requests

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (StandardScaler, TargetEncoder, OrdinalEncoder,
                                   OneHotEncoder, FunctionTransformer)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK = "#1666AF", "#C94C13", "#14213D"
SOUND = ["danceability", "energy", "loudness", "valence", "tempo", "speechiness",
         "acousticness", "instrumentalness", "liveness", "minutes"]
SOURCE = "https://www.kaggle.com/api/v1/datasets/download/joebeachcapital/30000-spotify-songs"
CHECKSUM = "9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845"


def ensure_csv(path: Path) -> None:
    """Use this project's exact snapshot so changes to Kaggle are visible."""
    if not path.exists():
        response = requests.get(SOURCE, timeout=90)
        response.raise_for_status()
        with ZipFile(BytesIO(response.content)) as archive:
            data = archive.read(path.name)
        if sha256(data).hexdigest() != CHECKSUM:
            raise ValueError("Kaggle returned a different snapshot. Check the dataset version.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected CSV version. Use the original Spotify CSV as described in README.md.")



def short_title(titles: pd.Series) -> pd.Series:
    """Remove common edition labels, keeping unrelated subtitles."""
    full = titles.str.casefold().str.strip()
    tags = r"feat\.?|ft\.?|featuring|with|remix|remaster(?:ed)?|radio edit|live|acoustic|version|mix"
    pattern = r"\s*(?:[\[(]|\s-\s)(?=[^)\]]*\b(?:" + tags + r")\b).*$"
    short = full.str.replace(pattern, "", regex=True).str.replace(r"\s+(?:ft|feat|featuring)\.?\s+.*$", "", regex=True)
    return short.str.strip().where(short.str.strip().ne(""), full)


def plot_style() -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlelocation": "left", "axes.titleweight": "bold",
                         "axes.titlesize": 12, "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#C3CCD7",
                         "axes.axisbelow": True, "grid.color": "#DFE6ED", "legend.frameon": False})


def save(fig: Figure, label: str) -> None:
    fig.tight_layout(pad=1.2)
    fig.savefig(ROOT / "reports/figures" / f"{label}.png", dpi=180, facecolor="white")
    plt.show()
    plt.close(fig)


def eda_plot(gap: pd.Series, genre: pd.Series, rate: float) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.barh(gap.index, gap, color=BLUE)
    a.axvline(0, color=INK, linewidth=1)
    a.set(title="How hits differ in sound", xlabel="Hit minus non-hit mean (SD)")
    bars = b.barh(genre.index, genre, color=BLUE)
    b.bar_label(bars, labels=[f"{v:.0%}" for v in genre], padding=-32, color="white", fontweight="bold")
    b.axvline(rate, linestyle="--", color=ORANGE, label=f"All songs {rate:.1%}")
    b.set(title="Hit rate by playlist genre", xlabel="Share of training songs", xlim=(0, genre.max()*1.32))
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="lower right")
    save(fig, "01_sound_genre")



# The same feature definitions are used in all comparisons.
AUDIO = SOUND + ["key", "mode"]
STYLE = ["genre", "subgenre"]
WHEN = ["age", "month", "friday", "year_only"]
EXTRA = ["remix", "featuring", "live", "remaster", "words", "characters", "dance_energy", "valence_energy"]
BASE = AUDIO + STYLE + WHEN + ["artist"]
FULL = BASE + EXTRA
SKEWED = ["speechiness", "liveness", "acousticness", "instrumentalness"]
FOLDS = StratifiedKFold(5, shuffle=True, random_state=42)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the row formulas from notebook 2 to held-out songs. The notebook checks parity."""
    x = df.copy()
    x["minutes"] = df.duration_ms / 60_000
    # Incomplete dates get a mid-year or mid-month approximation for age.
    length = df.track_album_release_date.str.len()
    year_only = length.eq(4) | df.track_album_release_date.str.endswith("-01-01")
    x["year_only"] = year_only.astype(int)
    day = df.date.mask(year_only, pd.to_datetime(df.date.dt.year.astype(str) + "-07-01"))
    day = day + pd.to_timedelta(length.eq(7).astype(int) * 14, unit="D")
    x["age"] = ((pd.Timestamp("2020-02-01") - day).dt.days / 365.25).clip(lower=0)
    x["month"] = df.date.dt.month.where(~year_only, 0)
    x["friday"] = (length.eq(10) & ~year_only & df.date.dt.dayofweek.eq(4)).astype(int)
    title = df.track_name.str.lower()
    x["remix"] = title.str.contains(r"\b(?:remix|mix)\b").astype(int)
    x["featuring"] = title.str.contains(r"\b(?:feat|ft|featuring)\b|\(with ").astype(int)
    x["live"] = title.str.contains(r"\blive\b").astype(int)
    x["remaster"] = title.str.contains("remaster").astype(int)
    x["words"] = title.str.split().str.len()
    x["characters"] = title.str.len()
    x["dance_energy"] = df.danceability * df.energy
    x["valence_energy"] = df.valence * df.energy
    return x[FULL]


class ArtistCount(TransformerMixin, BaseEstimator):
    """Count training songs for a known artist. Unseen artists get zero."""
    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ArtistCount":
        self.counts_ = X["artist"].value_counts()
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X["artist"].map(self.counts_).fillna(0).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(["artist_count"])


class CapTails(TransformerMixin, BaseEstimator):
    """Fit limits within a fold so validation rows never set the cutoffs."""
    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CapTails":
        self.low_, self.high_ = X.quantile(0.01), X.quantile(0.99)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.clip(self.low_, self.high_, axis=1)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(self.low_.index)


def preprocess(cols: list[str], treatment: str = "raw", target_style: bool = False) -> ColumnTransformer:
    """Keep artist identity separate from its frequency and cross-fitted hit rate."""
    onehot = [c for c in ["key", "genre", "month"] if c in cols]
    if "subgenre" in cols and not target_style:
        onehot.append("subgenre")
    numeric = [c for c in cols if c not in onehot + ["artist", "subgenre"]]
    steps = [("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot)]
    if treatment == "log":
        skew = [c for c in numeric if c in SKEWED]
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), skew))
        numeric = [c for c in numeric if c not in skew]
    steps.append(("numeric", CapTails() if treatment == "cap" else "passthrough", numeric))
    if target_style and "subgenre" in cols:
        steps.append(("style", TargetEncoder(target_type="binary", cv=FOLDS), ["subgenre"]))
    if "artist" in cols:
        # Integer IDs only group rare levels. The model never sees an artist number.
        group = OrdinalEncoder(min_frequency=5, handle_unknown="use_encoded_value", unknown_value=-1)
        rate = TargetEncoder(target_type="binary", cv=FOLDS)
        steps.append(("rate", make_pipeline(group, rate), ["artist"]))
        steps.append(("count", ArtistCount(), ["artist"]))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def model(clf: BaseEstimator, cols: list[str], treatment: str = "raw",
          target_style: bool = False, select: bool = False, scale: bool = False) -> Pipeline:
    steps = [("prep", preprocess(cols, treatment, target_style))]
    if scale or select:
        steps.append(("scale", StandardScaler()))
    if select:
        sparse = LogisticRegression(solver="liblinear", l1_ratio=1, C=0.05, random_state=42)
        steps.append(("select", SelectFromModel(sparse, threshold=1e-5)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def bars(values: pd.Series, title: str, label: str, reference: float, decimals: int = 3) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.44*len(values)+1.5))
    bars = ax.barh(values.index, values, color=BLUE)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt=f"%.{decimals}f", padding=4)
    ax.axvline(reference, ls="--", color=ORANGE, label="Training hit share")
    ax.set(xlim=(0, values.max()*1.2), xlabel="Average precision", title=title)
    ax.grid(axis="x")
    save(fig, label)

