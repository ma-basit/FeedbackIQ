"""FeedbackIQ local Streamlit interface."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from feedbackiq.analytics import Warehouse, Scope
from feedbackiq.config import DB, SOURCE_URL, llm_config
from feedbackiq.retrieval import Retriever, serialize_evidence
from feedbackiq.llm import generate, cache_key, format_report, LLMFailure

st.set_page_config(
    page_title="FeedbackIQ · Product Experience",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.block-container {padding-top:2rem; padding-bottom:2.5rem; max-width:1420px;}
[data-testid="stMetric"] {background:#f2f6f7; border:1px solid #dfe8e9; padding:16px; border-radius:12px;}
[data-testid="stMetricLabel"] {color:#42596a;}
[data-testid="stSidebar"] {background:#f5f8f8;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-color:#dce7e7;}
h1,h2,h3 {letter-spacing:-.025em;}
</style>
""", unsafe_allow_html=True)

PAGES = [
    "Product overview",
    "Feedback explorer",
    "AI insights",
    "Ask FeedbackIQ",
    "Data & methodology"
]

COLORS = [
    "#0E766E",
    "#387E9A",
    "#7894A4",
    "#1B5265",
    "#D28B44"
]

if not DB.is_file():
    st.title("FeedbackIQ")
    st.error(
        "The prepared database is missing. In the project terminal, run: "
        "python -m feedbackiq.ingest"
    )
    st.stop()

warehouse = Warehouse()
mtime = DB.stat().st_mtime_ns


@st.cache_data(show_spinner=False)
def base_info(version):
    w = Warehouse()
    return w.products(), w.date_range(), w.audit()


@st.cache_data(show_spinner=False, max_entries=32)
def load_scope(scope, version):
    w = Warehouse()
    return (
        w.metrics(scope),
        w.monthly(scope),
        w.by_product(scope),
        w.topics(scope),
        w.rating_counts(scope)
    )


@st.cache_data(show_spinner=False, max_entries=12)
def load_corpus(scope, version):
    return Warehouse().corpus(scope)


@st.cache_resource(show_spinner=False, max_entries=8)
def local_index(scope, version):
    return Retriever(load_corpus(scope, version))


products, (date_min, date_max), audit = base_info(mtime)

product_names = dict(
    zip(products.app_id.astype(int), products.app_name)
)

# Load credentials from environment configuration.
api_key, model = llm_config()

with st.sidebar:
    st.markdown("## FeedbackIQ")
    st.caption("Product experience analytics")

    page = st.radio(
        "Navigate",
        PAGES,
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("**Analysis scope**")

    app_ids = st.multiselect(
        "Products",
        list(product_names),
        default=list(product_names),
        format_func=product_names.get
    )

    date_window = st.date_input(
        "Review period",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max
    )

    st.caption("Historical public reviews, not live feedback.")

    st.divider()
    st.markdown("**Generative AI**")

    if api_key:
        st.success("AI service configured")
    else:
        st.info("AI service not configured")

    st.caption(f"Model: {model}")

    st.caption(
        "AI requests run only when you submit a question "
        "or generate a report."
    )


if not app_ids or len(date_window) != 2:
    st.info("Select at least one product and a complete date range.")
    st.stop()

scope = Scope(
    tuple(sorted(int(x) for x in app_ids)),
    *date_window
)

metrics, monthly, by_product, topic_df, ratings = load_scope(
    scope, mtime
)

if metrics["reviews"] == 0:
    st.info("No feedback in this selection. Broaden the filters.")
    st.stop()

st.caption(
    f"{scope.start:%d %b %Y} – {scope.end:%d %b %Y}"
    f"   ·   {metrics['products']} products"
    f"   ·   {metrics['reviews']:,} reviews"
)


def chart(fig):
    fig.update_layout(
        margin=dict(l=12, r=12, t=30, b=14),
        height=350,
        font=dict(color="#172B39"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(
        gridcolor="#E6EDED",
        zeroline=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displaylogo": False}
    )


def kpis(m):
    a, b, c, d = st.columns(4)

    a.metric("Reviews", f"{m['reviews']:,}")

    b.metric(
        "Average rating",
        f"{m['avg_rating']:.2f} / 5"
    )

    c.metric(
        "Positive ratings",
        f"{m['positive_pct']:.1f}%"
    )

    d.metric(
        "Negative ratings",
        f"{m['negative_pct']:.1f}%"
    )


def review_table(df):
    cols = [
        "review_id",
        "app_name",
        "review_date",
        "rating",
        "topics",
        "review_text"
    ]

    st.dataframe(
        df[cols],
        hide_index=True,
        use_container_width=True,
        height=430,
        column_config={
            "review_id": st.column_config.TextColumn("Evidence ID"),
            "app_name": "Product",
            "review_date": st.column_config.DateColumn(
                "Date",
                format="YYYY-MM-DD"
            ),
            "rating": st.column_config.NumberColumn(
                "Rating",
                format="%d ★"
            ),
            "topics": "Topic tags",
            "review_text": st.column_config.TextColumn(
                "Review",
                width="large"
            )
        }
    )


def display_evidence(evidence):
    if not evidence:
        st.info(
            "No review excerpts matched this question. "
            "SQL totals remain available for aggregate-only questions."
        )
        return

    for e in evidence:
        with st.expander(
            f"{e['product']} · {e['rating']} ★ · "
            f"{e['date']} · {e['id']}"
        ):
            st.write(e["excerpt"])
            st.caption(
                e["topics"] or "No keyword topic tags"
            )


def get_context():
    return warehouse.evidence_context(scope)


def render_ai_result(result, evidence, meta, context, question):
    st.markdown("### AI-generated response")

    st.caption(
        f"{meta['provider']} · {meta['model']} · "
        f"{meta.get('prompt_tokens') or '–'} input tokens · "
        f"{meta.get('completion_tokens') or '–'} output tokens"
    )

    if result.status == "insufficient_evidence":
        st.warning(result.summary)
    else:
        st.write(result.summary)

    index = {x["id"]: x for x in evidence}

    for i, finding in enumerate(result.findings, 1):
        with st.container(border=True):
            st.markdown(f"**Finding {i}**")
            st.write(finding.observation)

            st.markdown("**Suggested action**")
            st.write(finding.suggested_action)

            with st.expander("Supporting review evidence"):
                display_evidence(
                    [index[rid] for rid in finding.review_ids]
                )

    st.markdown("**Limitations**")

    for item in result.limitations:
        st.write("• " + item)

    st.caption(
        "Citation IDs are validated locally; a matching ID alone "
        "does not guarantee that the claim is supported."
    )

    st.download_button(
        "Download AI report (.md)",
        format_report(
            result,
            evidence,
            context,
            meta,
            question
        ),
        file_name="feedbackiq_insights.md",
        mime="text/markdown"
    )


# Suggested questions are editable templates.
# Selecting one does not trigger an API request.

QUESTION_EXAMPLES = [
    "Write your own question",
    "What are the main complaints about login and access?",
    "Which product has the highest negative-rating share?",
    "What problems do users report with notifications?",
    "Which recurring issues should product teams investigate first?",
    "What improvements could address common usability complaints?"
]


def question_input(key):
    question_key = f"{key}-question"
    example_key = f"{key}-example"

    def use_example():
        selected = st.session_state[example_key]

        st.session_state[question_key] = (
            "" if selected == QUESTION_EXAMPLES[0]
            else selected
        )

    if question_key not in st.session_state:
        st.session_state[question_key] = ""

    st.selectbox(
        "Suggested questions (optional)",
        QUESTION_EXAMPLES,
        key=example_key,
        on_change=use_example
    )

    return st.text_area(
        "Ask a question",
        placeholder=(
            "What are users struggling with, and what "
            "should the product team investigate?"
        ),
        max_chars=800,
        height=100,
        key=question_key
    ).strip()


def ai_panel(key, report=False):
    st.title(
        "AI insights" if report else "Ask FeedbackIQ"
    )

    st.write(
        "Generate an evidence-based product-issue report."
        if report else
        "Ask a question about the selected products and period. "
        "Answers use SQL metrics and relevant review excerpts."
    )

    if not api_key:
        st.info(
            "AI generation is unavailable. Analytics and "
            "retrieved evidence remain available offline."
        )

    if report:
        question = (
            "Identify the main negative feedback themes and "
            "prioritize practical product improvement actions. "
            "Separate evidence from recommendations."
        )

        st.markdown("**Report objective**")
        st.write(question)

    else:
        question = question_input(key)

    if not question.strip():
        st.caption(
            "Write your own question or select a suggested one "
            "to preview the supporting evidence."
        )
        return

    negative = topic_df.sort_values(
        "negative_reviews",
        ascending=False
    ).topic.tolist()

    with st.spinner("Preparing local retrieval index…"):
        retriever = local_index(scope, mtime)

        if report:
            retrieved = retriever.representative(
                negative,
                negative_only=True
            )
        else:
            retrieved = retriever.for_question(
                question,
                negative
            )

        evidence = serialize_evidence(retrieved)

    context = get_context()

    kpis(metrics)

    with st.expander(
        f"Preview retrieved evidence ({len(evidence)} excerpts)",
        expanded=not bool(api_key)
    ):
        display_evidence(evidence)

    consent = st.checkbox(
        "Send these selected public review excerpts and "
        "SQL context to Groq for analysis.",
        key=f"{key}-consent",
        disabled=not bool(api_key)
    )

    # No automatic API calls on widget changes,
    # app reruns or page loads.

    if "ai_cache" not in st.session_state:
        st.session_state.ai_cache = {}

    ck = cache_key(
        question,
        context,
        evidence,
        model
    )

    cached = ck in st.session_state.ai_cache

    if cached:
        st.caption(
            "Showing a previously generated response. "
            "No additional API request is needed."
        )
    else:
        st.caption(
            "Generation needs one API request. "
            "Changing filters or previewing evidence "
            "does not use API quota."
        )

    clicked = st.button(
        "Generate AI report" if report else "Ask AI",
        type="primary",
        key=f"{key}-submit",
        disabled=cached or not (
            api_key and consent and question.strip()
        )
    )

    if clicked and not cached:
        with st.spinner("Generating a grounded response…"):
            try:
                result, meta = generate(
                    question,
                    context,
                    evidence,
                    api_key,
                    model
                )

            except LLMFailure as exc:
                st.error(str(exc))

            else:
                if len(st.session_state.ai_cache) >= 30:
                    st.session_state.ai_cache.pop(
                        next(iter(st.session_state.ai_cache))
                    )

                st.session_state.ai_cache[ck] = (
                    result.model_dump(),
                    meta
                )

                st.rerun()

    if ck in st.session_state.ai_cache:
        from feedbackiq.llm import Insight

        saved, meta = st.session_state.ai_cache[ck]

        result = Insight.model_validate(saved)

        if report:
            render_ai_result(
                result,
                evidence,
                meta,
                context,
                question
            )

        else:
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                render_ai_result(
                    result,
                    evidence,
                    meta,
                    context,
                    question
                )


# PAGE 1: Product overview

if page == "Product overview":

    st.title("Product experience overview")

    st.write(
        "Understand how users rate selected software products, "
        "track changes over time and identify areas to investigate."
    )

    kpis(metrics)

    c1, c2 = st.columns([1.7, 1])

    with c1:
        st.subheader("Monthly rating trend")

        fig = px.line(
            monthly,
            x="month",
            y="avg_rating",
            markers=True,
            labels={
                "month": "",
                "avg_rating": "Average rating"
            },
            color_discrete_sequence=[COLORS[0]]
        )

        fig.update_yaxes(range=[1, 5], dtick=1)

        chart(fig)

    with c2:
        st.subheader("Rating distribution")

        fig = px.bar(
            ratings,
            x="rating",
            y="reviews",
            labels={
                "rating": "Stars",
                "reviews": "Reviews"
            },
            color_discrete_sequence=[COLORS[1]]
        )

        fig.update_xaxes(dtick=1)

        chart(fig)

    c1, c2 = st.columns([1, 1])

    with c1:
        st.subheader("Product comparison")

        fig = px.bar(
            by_product.sort_values("negative_pct"),
            x="negative_pct",
            y="app_name",
            orientation="h",
            labels={
                "negative_pct": "Negative rating share (%)",
                "app_name": ""
            },
            color_discrete_sequence=[COLORS[3]],
            hover_data=["reviews", "avg_rating"]
        )

        fig.update_xaxes(range=[0, 100])

        chart(fig)

    with c2:
        st.subheader("Negative reviews by topic")

        if topic_df.empty:
            st.info(
                "No topic matches in the selected reviews."
            )
        else:
            fig = px.bar(
                topic_df.sort_values("negative_reviews"),
                x="negative_reviews",
                y="topic",
                orientation="h",
                labels={
                    "negative_reviews": "Negative review count",
                    "topic": ""
                },
                color_discrete_sequence=[COLORS[4]]
            )

            chart(fig)

    st.caption(
        "Topics are overlapping keyword-based tags; "
        "a review may match several topics. "
        "The number of negative reviews is not a root-cause estimate."
    )

    st.download_button(
        "Download product KPIs (.csv)",
        by_product.to_csv(index=False),
        "product_kpis.csv",
        "text/csv"
    )


# PAGE 2: Feedback explorer

elif page == "Feedback explorer":

    st.title("Feedback explorer")

    st.write(
        "Inspect the actual review text behind the metrics."
    )

    corpus = load_corpus(scope, mtime)

    l, r = st.columns(2)

    query = l.text_input(
        "Search review text",
        placeholder="e.g. password, missing notifications"
    )

    rating_filter = r.multiselect(
        "Star ratings",
        [1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5]
    )

    selected_topic = st.selectbox(
        "Screening topic",
        ["All topics"] + topic_df.topic.tolist()
    )

    result = corpus[
        corpus.rating.isin(rating_filter)
    ]

    if query.strip():
        result = result[
            result.review_text.str.contains(
                query.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    if selected_topic != "All topics":
        result = result[
            result.topics.str.contains(
                selected_topic,
                regex=False,
                na=False
            )
        ]

    st.markdown(
        f"**{len(result):,} matching reviews**"
    )

    st.caption(
        "Table limited to the newest 500 matches; "
        "export includes all matches."
    )

    review_table(result.head(500))

    st.download_button(
        "Export filtered reviews (.csv)",
        result.to_csv(index=False),
        "filtered_reviews.csv",
        "text/csv"
    )


# PAGE 3: AI insights

elif page == "AI insights":

    ai_panel("report", report=True)


# PAGE 4: Natural language AI assistant

elif page == "Ask FeedbackIQ":

    ai_panel("qa")


# PAGE 5: Data and methodology

else:

    st.title("Data & methodology")

    st.write(
        "A reproducible, educational portfolio project "
        "using a published historical dataset."
    )

    st.markdown(
        f"**Source:** [Play Market 2025 dataset]({SOURCE_URL}) "
        f"· pinned revision: `{audit['revision'][:12]}`"
    )

    st.write(
        "Scope: selected enterprise, communication and productivity "
        "apps, 2024 through April 2025. All valid in-scope review rows "
        "are loaded after deduplication."
    )

    st.subheader("Data quality & lineage")

    st.dataframe(
        pd.DataFrame([
            {
                "Measure": "Source review rows",
                "Count": audit["source_review_rows"]
            },
            {
                "Measure": "Selected app rows, all dates",
                "Count": audit["selected_app_rows_before_date_filter"]
            },
            {
                "Measure": "Rows in date scope",
                "Count": audit["rows_in_date_scope"]
            },
            {
                "Measure": "Rows after text/rating checks",
                "Count": audit["rows_after_rating_text_checks"]
            },
            {
                "Measure": "Duplicate rows removed",
                "Count": audit["removed_duplicates"]
            },
            {
                "Measure": "Loaded review rows",
                "Count": audit["loaded_reviews"]
            },
            {
                "Measure": "Reviews with screening topic",
                "Count": audit["reviews_with_topic"]
            }
        ]),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Analytics and AI methodology")

    st.markdown("""
- **Data preparation:** pinned source files, typed fields, redaction of common contact patterns, exact duplicate removal, key and count checks.
- **Analytics:** DuckDB SQL, filter-aware counts, average rating and negative-rating share. Star ratings are a proxy, not survey sentiment labels.
- **Retrieval:** local TF-IDF word/bigram vectors with cosine similarity; broad questions also select diverse topic examples.
- **Generative AI:** one bounded LLM request with SQL metrics and up to 12 retrieved excerpts, JSON output validation and citation allowlisting.
- **Evaluation:** deterministic unit checks and offline retrieval examples; a live-model evaluation requires your own API key.
- **Limitations:** historical, selected apps only; public reviews can be biased. Topic tags are approximate and overlapping. Suggestions require human review. Redaction is best-effort, not a guarantee of anonymity.
""")

    st.download_button(
        "Download data quality audit (.json)",
        json.dumps(audit, indent=2),
        "ingestion_audit.json",
        "application/json"
    )

    st.caption(
        "Dataset author labels the source MIT and describes "
        "the data as educational/research use; this project is "
        "noncommercial. The raw source files are not included."
    )