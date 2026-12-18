"""Read-only, parameterized SQL analytics. All counts refer to the current filter."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import json

import duckdb
import pandas as pd

from .config import DB

@dataclass(frozen=True)
class Scope:
    app_ids: tuple[int, ...]
    start: date
    end: date

    def __post_init__(self):
        if not self.app_ids or self.start > self.end:
            raise ValueError("Select at least one product and a valid date range")

    def parameters(self):
        return [*self.app_ids, self.start, self.end]

    def where(self):
        return f"app_id IN ({','.join('?' for _ in self.app_ids)}) AND review_date BETWEEN ? AND ?"

class Warehouse:
    def __init__(self, path: Path = DB):
        self.path = Path(path)

    def query(self, sql, params=()) -> pd.DataFrame:
        with duckdb.connect(str(self.path), read_only=True) as con:
            return con.execute(sql, list(params)).fetchdf()

    def audit(self):
        return json.loads(self.query("SELECT audit_json FROM ingestion_audit").iloc[0, 0])

    def products(self):
        return self.query("SELECT app_id, app_name FROM products ORDER BY app_name")

    def date_range(self):
        d = self.query("SELECT MIN(review_date) AS lo, MAX(review_date) AS hi FROM reviews").iloc[0]
        return d.lo.date(), d.hi.date()

    def metrics(self, scope: Scope):
        df = self.query(f"""SELECT COUNT(*) AS reviews, ROUND(AVG(rating), 2) AS avg_rating,
            COUNT(*) FILTER(WHERE rating>=4) AS positive,
            COUNT(*) FILTER(WHERE rating=3) AS neutral,
            COUNT(*) FILTER(WHERE rating<=2) AS negative,
            COUNT(DISTINCT app_id) AS products
            FROM review_detail WHERE {scope.where()}""", scope.parameters())
        r = df.iloc[0]
        n = int(r.reviews)
        return {
            "reviews": n, "avg_rating": None if not n else float(r.avg_rating),
            "positive": int(r.positive), "neutral": int(r.neutral), "negative": int(r.negative),
            "positive_pct": round(100 * int(r.positive) / n, 2) if n else None,
            "negative_pct": round(100 * int(r.negative) / n, 2) if n else None,
            "products": int(r.products),
        }

    def monthly(self, scope: Scope):
        return self.query(f"""SELECT DATE_TRUNC('month', review_date)::DATE AS month,
            COUNT(*) AS reviews, ROUND(AVG(rating), 2) AS avg_rating,
            ROUND(100.0 * COUNT(*) FILTER(WHERE rating<=2)/COUNT(*), 2) AS negative_pct
            FROM review_detail WHERE {scope.where()} GROUP BY 1 ORDER BY 1""", scope.parameters())

    def by_product(self, scope: Scope):
        return self.query(f"""SELECT app_name, COUNT(*) AS reviews, ROUND(AVG(rating), 2) AS avg_rating,
            COUNT(*) FILTER(WHERE rating<=2) AS negative_reviews,
            ROUND(100.0*COUNT(*) FILTER(WHERE rating<=2)/COUNT(*),2) AS negative_pct
            FROM review_detail WHERE {scope.where()} GROUP BY 1 ORDER BY reviews DESC""", scope.parameters())

    def topics(self, scope: Scope):
        return self.query(f"""WITH scoped AS (SELECT * FROM review_detail WHERE {scope.where()})
            SELECT t.topic, COUNT(*) AS tagged_reviews,
            COUNT(*) FILTER(WHERE s.rating<=2) AS negative_reviews,
            ROUND(100.0 * COUNT(*) FILTER(WHERE s.rating<=2)/COUNT(*),2) AS negative_pct
            FROM scoped s JOIN review_topics t USING(review_id)
            GROUP BY t.topic ORDER BY negative_reviews DESC, tagged_reviews DESC, t.topic""", scope.parameters())

    def rating_counts(self, scope: Scope):
        return self.query(f"""SELECT rating, COUNT(*) AS reviews FROM review_detail
            WHERE {scope.where()} GROUP BY rating ORDER BY rating""", scope.parameters())

    def corpus(self, scope: Scope):
        return self.query(f"""SELECT r.review_id, r.app_name, r.review_date, r.rating, r.sentiment,
            r.helpful_count, r.review_text,
            COALESCE(string_agg(t.topic, ' · ' ORDER BY t.topic),'') AS topics
            FROM (SELECT * FROM review_detail WHERE {scope.where()}) r
            LEFT JOIN review_topics t USING(review_id)
            GROUP BY ALL ORDER BY r.review_date DESC, r.review_id""", scope.parameters())

    def evidence_context(self, scope: Scope):
        def records(df):
            return json.loads(df.to_json(orient="records", date_format="iso"))
        return {
            "scope": {"app_ids": list(scope.app_ids), "start": scope.start.isoformat(), "end": scope.end.isoformat()},
            "metrics": self.metrics(scope),
            "products": records(self.by_product(scope)),
            "monthly": records(self.monthly(scope)),
            "topics": records(self.topics(scope)),
            "definitions": "Negative=1–2 stars, Neutral=3, Positive=4–5. Topic tags use multi-label keyword screening; counts overlap. Historical public reviews, not survey or user-level satisfaction.",
        }
