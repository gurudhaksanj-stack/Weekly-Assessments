# RAG Evaluation - Client Report

Generated: 2026-12-10 17:01:28

## 1. Project Overview

This project evaluates an HR document question-answering system.
The system uses BM25 and semantic vector search for hybrid retrieval.
A CrossEncoder reranker is used in Config B.

## 2. Evaluation Dataset

- Total questions: 15
- Answerable questions: 12
- Unanswerable questions: 3
- Configurations: 2
- Total experiment records: 30

## 3. Configuration Comparison

### Config A - Hybrid Search

- Total questions: 15
- Answerable questions: 12
- Unanswerable questions: 3
- Correct unknown responses: 3

### Config B - Hybrid + Reranker

- Total questions: 15
- Answerable questions: 12
- Unanswerable questions: 3
- Correct unknown responses: 3

## 4. RAGAS Evaluation

- Status: Failed

- Evaluation issue: Missing credentials. Please pass an `api_key`, `workload_identity`, `admin_api_key`, or set the `OPENAI_API_KEY` or `OPENAI_ADMIN_KEY` environment variable.

## 5. Failure Analysis

- Total failures identified: 3

- Config: Config A - Hybrid Search
- Question ID: 4
- Reason: Answerable question received unknown response.

- Config: Config B - Hybrid + Reranker
- Question ID: 4
- Reason: Answerable question received unknown response.

- Config: Config B - Hybrid + Reranker
- Question ID: 9
- Reason: Answerable question received unknown response.


## 6. Conclusion

The evaluation compares hybrid retrieval with hybrid retrieval combined with CrossEncoder reranking.
The results should be reviewed to identify the better-performing configuration.

RAGAS metrics provide additional insight into answer quality and retrieval performance.

## 7. Generated Reports

- golden_dataset.json
- evaluation_results.json
- ragas_metrics.json
- failure_analysis.json
- experiment_log.json
- client_report.md