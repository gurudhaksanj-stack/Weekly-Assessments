Task 2: Hybrid Search and Reranking

Objective

Build a hybrid retrieval system combining BM25 keyword search and vector similarity search, followed by Reciprocal Rank Fusion (RRF) and Cross-Encoder reranking.

Implementation

1. BM25 index built over 209 chunks from Task 1.
2. ChromaDB vector index built over the same 209 chunks.
3. Reciprocal Rank Fusion combines BM25 and vector rankings.
4. Cross-Encoder reranks the top 20 candidates and keeps the top 5.
5. Evaluated using 10 questions.

Models

- Embedding: sentence-transformers/all-MiniLM-L6-v2
- Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2

Evaluation Results

Method| Hits @3| Hit Rate
BM25| 9/10| 90%
Vector| 9/10| 90%
Hybrid (RRF)| 10/10| 100%
Hybrid + Rerank| 10/10| 100%

Reports

- reports/hit_rate_comparison.csv
- reports/summary.csv
- reports/exact_code_diagnostic.csv

Exact Code Test

HR-204 was checked separately. It was not found in the Task 1 indexed text and is excluded from the 10-question evaluation.

Run

C:\Users\Admin\Desktop\pythontrain\.venv\Scripts\python.exe main.py

Conclusion

Hybrid RRF achieved 100% Hit Rate @3 on the evaluation dataset. Cross-Encoder reranking maintained the same hit rate.