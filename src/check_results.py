"""Run after all three notebooks. Recompute the main results from the saved rows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

from sklearn.model_selection import train_test_split

import spotify_utils as su


def check() -> None:
    folder = su.ROOT / "reports"
    results = json.loads((folder / "results.json").read_text())
    rows = pd.read_csv(folder / "test_predictions.csv", float_precision="round_trip")
    train, test = [pd.read_parquet(su.ROOT / f"data/processed/{part}.parquet") for part in ["train", "test"]]
    assert len(rows) == len(test) == results["flow"]["Test"]
    assert len(train) + len(test) == results["flow"]["Retained"]
    assert set(rows.track_id).isdisjoint(train.track_id) and rows.track_id.is_unique
    assert rows.track_id.equals(test.track_id)
    assert rows.track_popularity.equals(test.track_popularity)
    assert rows.hit.equals((test.track_popularity >= 60).astype(int))
    assert rows.prediction.equals((rows.score >= results["cutoff"]).astype(int))
    assert rows.unseen.equals(~test.artist.isin(train.artist))
    assert rows.score.between(0, 1).all()
    assert confusion_matrix(rows.hit, rows.prediction).tolist() == results["matrix"]
    for name, metric in {"Precision": precision_score, "Recall": recall_score, "F1": f1_score,
                         "Accuracy": accuracy_score, "AP": average_precision_score, "ROC AUC": roc_auc_score}.items():
        values = rows.score if name in ["AP", "ROC AUC"] else rows.prediction
        assert np.isclose(metric(rows.hit, values), results["test"][name])
    for pct, summary in results["lift"].items():
        top = rows.sort_values(["score", "track_id"], ascending=[False, True]).head(len(rows)*int(pct)//100)
        assert (len(top), top.hit.sum()) == (summary["songs"], summary["hits"])
        assert np.isclose(top.hit.mean()/rows.hit.mean(), summary["lift"])
    # Independently verify that the earliest entry supplied the label.
    csv_file = su.ROOT / "data/raw/spotify_songs.csv"
    su.ensure_csv(csv_file)
    raw = pd.read_csv(csv_file)
    assert raw.shape == (results["flow"]["Playlist rows"], 23)
    source = raw.drop_duplicates("track_id").dropna(subset=["track_artist", "track_name"]).copy()
    source["artist"] = source.track_artist.str.casefold().str.strip()
    source["title"] = su.short_title(source.track_name)
    source["date"] = pd.to_datetime(source.track_album_release_date, format="mixed")
    first = source.sort_values(["date", "track_id"]).drop_duplicates(["artist", "title"]).set_index("track_id")
    joined = pd.concat([train, test]).set_index("track_id")
    assert joined.index.is_unique
    assert joined.track_popularity.equals(first.loc[joined.index].track_popularity)
    assert not joined.duplicated(["artist", "danceability", "energy", "loudness", "tempo", "valence", "duration_ms"]).any()
    features = pd.read_parquet(su.ROOT / "data/processed/features.parquet")
    pd.testing.assert_frame_equal(su.features(train), features, check_exact=True)
    assert not {"hit", "track_popularity", "track_id"}.intersection(features.columns)
    pair = pd.DataFrame(results["pair"]).set_index("track_name")
    assert len(pair) == 2 and pair.track_id.isin(train.track_id).all()
    blame = raw[(raw.track_artist == "Calvin Harris") & (raw.track_name == "Blame")]
    assert blame.track_id.nunique() == 1 and blame.playlist_id.nunique() == 4
    assert joined.index.isin(blame.track_id).sum() == 1
    ordered = joined.sort_index()
    expected_train, expected_test = train_test_split(
        ordered, test_size=0.2, random_state=42, stratify=ordered.hit
    )
    assert train.track_id.tolist() == expected_train.index.tolist()
    assert test.track_id.tolist() == expected_test.index.tolist()
    assert abs(test.hit.sum() - len(test) * ordered.hit.mean()) < 1
    first_song, second_song = pair.loc["How You Love Me"], pair.loc["Outside"]
    assert first_song.sound > second_song.sound
    assert first_song["plus artist"] < second_song["plus artist"]
    assert (first_song["artist songs"], first_song["artist hits"]) == (5, 1)
    assert (second_song["artist songs"], second_song["artist hits"]) == (14, 10)
    assert len(features.columns) == 21
    assert len(results["comparison"]) == 5 and len(results["tuned"]) == 2
    print("Split, recording choices, decisions, test scores and shortlist match.")


if __name__ == "__main__":
    check()
