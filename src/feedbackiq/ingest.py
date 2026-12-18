"""Reproducible, pinned-source extract, clean, validate and load."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.request
import unicodedata

import duckdb
import pandas as pd

from .config import APP_IDS, BASE_URL, DB, RAW, DATASET, REVISION, START_DATE, END_DATE
from .topics import tags

FILES = {"apps_info.csv", "apps_reviews.csv"}
REVIEW_COLUMNS = ["app_id", "review_text", "review_score", "review_date", "helpful_count"]
APP_COLUMNS = ["app_id", "app_name", "section"]
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
URL = re.compile(r"https?://[^\s]+|www\.[^\s]+", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)")
LONG_NUMBER = re.compile(r"(?<!\d)\d{9,}(?!\d)")

def clean_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value)
    text = EMAIL.sub("[email redacted]", text)
    text = URL.sub("[link redacted]", text)
    text = PHONE.sub("[phone redacted]", text)
    text = LONG_NUMBER.sub("[number redacted]", text)
    return " ".join(text.split())

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def acquire(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name in sorted(FILES):
        dest = raw / name
        if dest.exists() and dest.stat().st_size:
            print(f"Using cached source: {name}")
            continue
        temp = dest.with_suffix(".tmp")
        print(f"Downloading pinned source: {name}", flush=True)
        try:
            with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=120) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)

def prepare(raw: Path, app_ids=APP_IDS, start=START_DATE, end=END_DATE):
    # Explicit columns cause a useful error if the source schema changes.
    app = pd.read_csv(raw / "apps_info.csv", usecols=APP_COLUMNS, dtype={"app_id": "Int64"})
    app = app[app.app_id.isin(app_ids)].copy()
    if app.app_id.duplicated().any() or app.app_name.isna().any() or set(app.app_id) != set(app_ids):
        raise ValueError("Selected app metadata is missing, duplicated or incomplete")
    rows = pd.read_csv(raw / "apps_reviews.csv", usecols=REVIEW_COLUMNS, dtype={"app_id": "Int64", "review_text": "string"})
    n_source = len(rows)
    rows = rows[rows.app_id.isin(app_ids)].copy()
    n_scope_apps = len(rows)
    rows["review_date"] = pd.to_datetime(rows.review_date, errors="coerce", format="mixed").dt.normalize()
    # Report in-scope malformed dates separately from the cutoff.
    n_invalid_dates = int(rows.review_date.isna().sum())
    rows = rows[rows.review_date.between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    n_date_scope = len(rows)
    rows["rating"] = pd.to_numeric(rows.review_score, errors="coerce")
    valid_rating = rows.rating.isin([1, 2, 3, 4, 5])
    n_invalid_rating = int((~valid_rating).sum())
    rows = rows[valid_rating & rows.review_text.notna()].copy()
    rows["review_text"] = rows.review_text.map(clean_text)
    rows = rows[rows.review_text.str.len() > 0].copy()
    n_clean = len(rows)
    rows = rows.drop_duplicates(["app_id", "review_date", "rating", "review_text"]).copy()
    rows["rating"] = rows.rating.astype("int64")
    rows["helpful_count"] = pd.to_numeric(rows.helpful_count, errors="coerce").fillna(0).clip(lower=0).astype("int64")
    rows["review_id"] = [
        hashlib.sha256(f"{aid}|{day:%Y-%m-%d}|{rating}|{content}".encode()).hexdigest()[:20]
        for aid, day, rating, content in rows[["app_id", "review_date", "rating", "review_text"]].itertuples(index=False, name=None)
    ]
    rows["sentiment"] = rows.rating.map({1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"})
    rows = rows[["review_id", "app_id", "review_date", "rating", "sentiment", "helpful_count", "review_text"]].sort_values(["review_date", "review_id"]).reset_index(drop=True)
    tag_rows = [(rid, topic) for rid, text in rows[["review_id", "review_text"]].itertuples(index=False, name=None) for topic in tags(text)]
    topic_df = pd.DataFrame(tag_rows, columns=["review_id", "topic"])
    if rows.empty or rows.review_id.duplicated().any() or rows.isna().any().any():
        raise ValueError("No reviews or invalid IDs/nulls in cleaned data")
    if set(rows.app_id) != set(app_ids):
        raise ValueError("At least one requested app has no valid reviews")
    audit = {
        "source": DATASET, "revision": REVISION, "source_review_rows": n_source,
        "selected_app_ids": list(app_ids), "scope_start": start, "scope_end": end,
        "selected_app_rows_before_date_filter": n_scope_apps,
        "invalid_dates_selected_apps": n_invalid_dates,
        "rows_in_date_scope": n_date_scope, "invalid_rating_in_date_scope": n_invalid_rating,
        "rows_after_rating_text_checks": n_clean, "removed_duplicates": n_clean - len(rows),
        "loaded_reviews": len(rows), "loaded_apps": len(app),
        "review_topic_links": len(topic_df), "reviews_with_topic": topic_df.review_id.nunique(),
        "source_sha256": {name: sha256(raw / name) for name in sorted(FILES)},
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }
    return app, rows, topic_df, audit

def build_db(raw: Path, dest: Path, app_ids=APP_IDS, start=START_DATE, end=END_DATE):
    app, rows, topic_df, audit = prepare(raw, app_ids, start, end)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".building.duckdb")
    temp.unlink(missing_ok=True)
    try:
        with duckdb.connect(str(temp)) as con:
            con.register("src_apps", app)
            con.register("src_reviews", rows)
            con.register("src_topics", topic_df)
            con.execute("CREATE TABLE products(app_id BIGINT PRIMARY KEY, app_name VARCHAR NOT NULL, section VARCHAR)")
            con.execute("INSERT INTO products SELECT app_id, app_name, section FROM src_apps")
            con.execute("""CREATE TABLE reviews(
                review_id VARCHAR PRIMARY KEY, app_id BIGINT REFERENCES products(app_id),
                review_date DATE NOT NULL, rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                sentiment VARCHAR NOT NULL CHECK(sentiment IN ('Positive','Neutral','Negative')),
                helpful_count BIGINT NOT NULL CHECK(helpful_count >= 0), review_text VARCHAR NOT NULL)""")
            con.execute("INSERT INTO reviews SELECT review_id, app_id, review_date, rating, sentiment, helpful_count, review_text FROM src_reviews")
            con.execute("CREATE TABLE review_topics(review_id VARCHAR REFERENCES reviews(review_id), topic VARCHAR, PRIMARY KEY(review_id, topic))")
            con.execute("INSERT INTO review_topics SELECT review_id, topic FROM src_topics")
            con.execute("CREATE VIEW review_detail AS SELECT r.*, p.app_name, p.section FROM reviews r JOIN products p USING(app_id)")
            con.execute("CREATE TABLE ingestion_audit AS SELECT CAST(? AS VARCHAR) AS audit_json", [json.dumps(audit)])
            assert con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == len(rows)
            assert con.execute("SELECT COUNT(*) FROM review_topics").fetchone()[0] == len(topic_df)
            assert con.execute("SELECT COUNT(*) FROM reviews r LEFT JOIN products p USING(app_id) WHERE p.app_id IS NULL").fetchone()[0] == 0
            con.execute("CHECKPOINT")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
        temp.with_name(temp.name + ".wal").unlink(missing_ok=True)
    return audit

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--offline", action="store_true", help="Use already downloaded source CSVs")
    args = parser.parse_args()
    if not args.offline:
        acquire(args.raw_dir)
    print(json.dumps(build_db(args.raw_dir, args.db), indent=2))
    print(f"Warehouse ready: {args.db}")

if __name__ == "__main__":
    main()
