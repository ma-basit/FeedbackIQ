# FeedbackIQ | AI-Powered Product Experience Analytics

FeedbackIQ turns historical public app reviews into product experience insights. It combines SQL analytics, local information retrieval and generative AI to help product teams explore customer feedback, identify recurring issues and prioritize improvements.

## Project highlights

| Metric | Result |
|---|---:|
| Reviews analyzed | 16,971 |
| Products | 5 |
| Average rating | 2.92 / 5 |
| Positive ratings | 40.4% |
| Negative ratings | 44.6% |
| Automated tests passed | 13 |

**Stack:** Python, pandas, DuckDB, SQL, scikit-learn, TF-IDF, Groq API, GPT-OSS-20B, OpenAI Python SDK, Pydantic, Streamlit, Plotly, pytest.

## Architecture

```mermaid
flowchart TD
    A[Historical public app reviews] --> B[Ingestion and quality checks]
    B --> C[(DuckDB)]
    C --> D[SQL metrics and topic screening]
    C --> E[Local TF-IDF retrieval]
    D --> F[Streamlit dashboard]
    D --> G[Scoped metrics and review excerpts]
    E --> G
    G --> H[Explicit user consent and request]
    H --> I[Groq GPT-OSS-20B]
    I --> J[Schema and evidence ID validation]
    J --> F
    J --> K[Downloadable report]
```

## Data and preparation

The project uses the historical **Play Market 2025** dataset, pinned to revision `8b1de18dfe29fe6d678646adb9f0beba1e1ff585`. The source link is available in the application's Data & methodology page. The selected scope covers Google Calendar, Google Voice, Okta Verify, Workday and Yahoo Mail from January 1, 2024 to April 21, 2025.

The ingestion workflow filters products and dates, validates ratings and dates, removes exact duplicates, redacts common contact patterns and checks review identifiers and topic relationships. Raw source data and generated databases are not distributed in this repository.

## Application features

### Product overview

Filter by product and date to explore review volumes, rating trends, rating distributions, product comparisons and negative feedback topics. Positive and negative categories use star ratings as proxies rather than a trained sentiment classifier.

![Product overview](screenshots/product-overview.png)

### Feedback explorer

Search review text and filter by rating or topic. Inspect individual reviews and export matching records.

![Feedback explorer](screenshots/feedback-explorer.png)

### AI insights

Generate a structured product feedback report with observations, supporting review references, suggested actions and limitations. The example below examines Google Calendar feedback.

![AI insights](screenshots/ai-insights.png)

<details>
<summary>Additional findings and limitations</summary>

![AI report findings](screenshots/ai-insights-findings.png)

</details>

### Ask FeedbackIQ

Ask natural-language questions about selected products. Local retrieval supplies relevant review excerpts and SQL metrics to the language model. The example below explores Workday login, navigation and reliability complaints.

![Ask FeedbackIQ](screenshots/ask-feedbackiq.png)

<details>
<summary>Additional findings and limitations</summary>

![Question response findings](screenshots/ask-feedbackiq-findings.png)

</details>

### Data and methodology

Inspect ingestion counts, data quality checks, analytical assumptions and AI methodology. Download the ingestion audit as JSON.

![Data and methodology](screenshots/data-methodology.png)

## Generative AI implementation

- Retrieval-augmented generation (RAG) using local TF-IDF word and bigram features with cosine similarity.
- Product and date filters constrain retrieval and SQL context. Broad questions can use diverse topic examples; targeted questions use relevant matches.
- At most 12 retrieved review excerpts are supplied to the model alongside scoped analytical context.
- Groq hosts GPT-OSS-20B, accessed through the OpenAI-compatible Python SDK.
- Strict JSON schema output for supported models, followed by local Pydantic validation and checks that cited review IDs belong to the supplied evidence.
- A maximum of two generation attempts, with a second attempt only for response validation failures. API rate-limit errors are not automatically retried.
- Explicit consent before transmitting review excerpts and metrics, token usage reporting and session-level response caching to avoid repeated requests.
- Downloadable reports separate observations, suggested actions, evidence and limitations.

## Example findings

| Product | Reviews | Average rating | Negative ratings |
|---|---:|---:|---:|
| Google Calendar | 3,755 | 3.20 / 5 | 36.6% |
| Workday | 5,092 | 3.14 / 5 | 38.9% |

The AI demonstrations surfaced issues such as login friction, navigation, synchronization and notification handling. These are exploratory findings from selected review excerpts, not verified root causes or representative prevalence estimates.

## Run locally

Use Python 3.12 (the environment used for local development). From the repository root, install the project and its dependencies using its dependency configuration. For a standard editable Python package setup:

```bash
conda create -n feedbackiq python=3.12 -y
conda activate feedbackiq
python -m pip install -e .
python -m feedbackiq.ingest
python -m streamlit run app.py
```

If the project supplies a requirements file instead of installable package metadata, install from that file and make the `src` directory available on the Python import path before running ingestion.

The analytics features run locally without an API key. To enable AI features, create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Obtain a personal key from [Groq Console](https://console.groq.com/keys). Never commit `.env` or real credentials. Provider availability and quotas may change.

## Testing

```bash
python -m pip install pytest
python -m pytest -q
```

Final local result: **13 passed in 1.13 seconds**.

Tests cover data quality, contact-pattern redaction, multilabel topic screening, SQL metrics, scope filtering, retrieval, evidence limits, structured response validation, unknown review IDs, report formatting and mocked API integration. The mocked test does not call Groq. Both AI features were also manually exercised using the live API.

## Limitations

- Historical public reviews are not live customer feedback or internal enterprise data.
- Keyword topic tags overlap and are approximate; star ratings are not sentiment ground truth.
- Retrieved excerpts may not represent the entire user population.
- Valid review IDs do not guarantee that generated claims are semantically supported. Recommendations require human review.
- Redaction is best effort, not a guarantee of anonymity.
- This is a locally run portfolio prototype, not a production deployment or an autonomous AI agent.
