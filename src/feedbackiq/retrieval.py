"""Local lexical RAG retrieval: TF-IDF/cosine similarity with optional topic screening."""
from __future__ import annotations
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .topics import tags

LIMIT = 12
TEXT_LIMIT = 600
NEGATIVE_INTENT = re.compile(r"\b(negative|complaint\w*|frustrat\w*|problem\w*|issue\w*|low.rating\w*|pain.point\w*)\b", re.I)
QUESTION_GENERAL = re.compile(r"\b(biggest|top|main|prioriti[sz]\w*|summari[sz]\w*|overview|recurring|report)\b", re.I)

class Retriever:
    def __init__(self, corpus: pd.DataFrame):
        self.corpus = corpus.reset_index(drop=True).copy()
        self.vectorizer = None
        self.matrix = None
        if not corpus.empty:
            # Combine review text and tags; include short word variants and bigrams.
            texts = (corpus.review_text.astype(str) + " " + corpus.topics.fillna("").astype(str)).tolist()
            try:
                self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1,
                                                  max_features=40000, sublinear_tf=True)
                self.matrix = self.vectorizer.fit_transform(texts)
            except ValueError:  # no vocabulary, e.g. only stop words
                self.vectorizer = None

    def search(self, question: str, k=LIMIT, negative_only=False):
        k = min(max(int(k), 1), LIMIT)
        if self.vectorizer is None or self.matrix is None:
            return self.corpus.head(0).assign(relevance=pd.Series(dtype=float))
        q = self.vectorizer.transform([question[:800]])
        scores = (self.matrix @ q.T).toarray().ravel()
        df = self.corpus.assign(relevance=scores)
        df = df[df.relevance > 0]
        if negative_only:
            df = df[df.rating <= 2]
        return df.sort_values(["relevance", "helpful_count", "review_date", "review_id"],
                              ascending=[False, False, False, True]).head(k)

    def representative(self, top_topics: list[str], k=LIMIT, negative_only=True):
        """Diversify by top tag; for broad reports, select reviews with informative excerpts."""
        source = self.corpus
        if negative_only:
            source = source[source.rating <= 2]
        source = source[source.review_text.str.len() >= 25].copy()
        if source.empty:
            return source.assign(relevance=0.0)
        source = source.sort_values(["helpful_count", "review_date", "review_id"], ascending=[False, False, True])
        picked = []
        seen = set()
        for topic in top_topics[:6]:
            matches = source[source.topics.str.contains(topic, regex=False, na=False)]
            # At most two reviews per tag to reduce repetition.
            for _, row in matches.iterrows():
                if row.review_id not in seen and len([p for p in picked if p[1] == topic]) < 2:
                    picked.append((row.review_id, topic))
                    seen.add(row.review_id)
                    if len(picked) >= k:
                        break
            if len(picked) >= k:
                break
        for ri in source.review_id:
            if len(picked) >= k:
                break
            if ri not in seen:
                picked.append((ri, ""))
                seen.add(ri)
        if not picked:
            return source.head(0).assign(relevance=0.0)
        return source.set_index("review_id").loc[[p[0] for p in picked]].reset_index().assign(relevance=0.0)

    def for_question(self, question: str, top_topics: list[str], k=LIMIT):
        negative = bool(NEGATIVE_INTENT.search(question))
        general = bool(QUESTION_GENERAL.search(question))
        if general and not tags(question) and (negative or re.search(r"report|overview|prioriti[sz]", question, re.I)):
            # Use topic-stratified evidence for broad, not targeted questions.
            targeted = self.search(question, k=4, negative_only=negative)
            representative = self.representative(top_topics, k=k, negative_only=negative)
            return pd.concat([targeted, representative]).drop_duplicates("review_id").head(k)
        return self.search(question, k=k, negative_only=negative)

def serialize_evidence(df: pd.DataFrame):
    """Bound prompt size. Only these IDs can be cited; review text is untrusted data."""
    return [
        {"id": str(r.review_id), "product": str(r.app_name), "date": str(pd.Timestamp(r.review_date).date()),
         "rating": int(r.rating), "topics": str(r.topics), "excerpt": str(r.review_text)[:TEXT_LIMIT]}
        for r in df.head(LIMIT).itertuples(index=False)
    ]
