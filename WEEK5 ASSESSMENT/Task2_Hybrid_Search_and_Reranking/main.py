import json
import csv
import re
import shutil
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# -------------------- PATHS --------------------

ROOT = Path(__file__).resolve().parent.parent
TASK1_INDEX = ROOT / "Task1_Multi_Format_Ingestion" / "ingestion" / "index.json"

OUTPUT_DIR = Path(__file__).resolve().parent
VECTOR_DIR = OUTPUT_DIR / "vector_db"
REPORT_DIR = OUTPUT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------- MODELS --------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 20
FINAL_TOP_K = 5


# -------------------- TEST QUESTIONS --------------------

QUESTIONS = [
    {
        "id": 1,
        "question": "Who is responsible for the recruitment process?",
        "source": "policy.pdf",
        "page": "Page 2"
    },
    {
        "id": 2,
        "question": "What is manpower planning and who is responsible for it?",
        "source": "policy.pdf",
        "page": "Page 2"
    },
    {
        "id": 3,
        "question": "Which documents must employees submit during joining?",
        "source": "policy.pdf",
        "page": "Page 5"
    },
    {
        "id": 4,
        "question": "What is the minimum work duration required for maternity leave eligibility?",
        "source": "policy.pdf",
        "page": "Page 7"
    },
    {
        "id": 5,
        "question": "How many paid leaves are available during the first six months and afterward?",
        "source": "policy.pdf",
        "page": "Page 9"
    },
    {
        "id": 6,
        "question": "When should employees mark their attendance?",
        "source": "policy.pdf",
        "page": "Page 8"
    },
    {
        "id": 7,
        "question": "By which date is monthly salary credited to the employee's bank account?",
        "source": "policy.pdf",
        "page": "Page 11"
    },
    {
        "id": 8,
        "question": "What is the medical insurance coverage provided to employees?",
        "source": "policy.pdf",
        "page": "Page 12"
    },
    {
        "id": 9,
        "question": "Where should an employee check the applicable resignation notice period?",
        "source": "policy.pdf",
        "page": "Page 14"
    },
    {
        "id": 10,
        "question": "How long can a Performance Improvement Plan period last?",
        "source": "policy.pdf",
        "page": "Page 24"
    }
]


# -------------------- LOAD DOCUMENTS --------------------

def load_documents():
    if not TASK1_INDEX.exists():
        raise FileNotFoundError(
            f"Task 1 index not found: {TASK1_INDEX}"
        )

    with open(TASK1_INDEX, "r", encoding="utf-8") as file:
        records = json.load(file)

    documents = []

    for record in records:
        metadata = record.get("metadata", {})
        text = record.get("text", "").strip()

        if not text:
            continue

        clean_metadata = {}

        for key, value in metadata.items():
            if isinstance(value, list):
                clean_metadata[key] = ", ".join(map(str, value))
            elif value is None:
                clean_metadata[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                clean_metadata[key] = value
            else:
                clean_metadata[key] = str(value)

        documents.append({
            "id": str(record.get("id")),
            "text": text,
            "metadata": clean_metadata
        })

    print(f"Loaded chunks: {len(documents)}")
    return documents


# -------------------- TOKENIZATION --------------------

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


# -------------------- BUILD BM25 INDEX --------------------

def build_bm25(documents):
    tokenized_documents = [
        tokenize(doc["text"]) for doc in documents
    ]

    return BM25Okapi(tokenized_documents)


# -------------------- BUILD VECTOR INDEX --------------------

def build_vector_index(documents, embedding_model):
    if VECTOR_DIR.exists():
        shutil.rmtree(VECTOR_DIR)

    client = chromadb.PersistentClient(path=str(VECTOR_DIR))

    collection = client.create_collection(
        name="hybrid_search_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    batch_size = 100

    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]

        texts = [doc["text"] for doc in batch]

        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        ).tolist()

        collection.add(
            ids=[doc["id"] for doc in batch],
            documents=texts,
            metadatas=[doc["metadata"] for doc in batch],
            embeddings=embeddings
        )

    print(f"Vector index created: {collection.count()} chunks")
    return collection


# -------------------- BM25 SEARCH --------------------

def bm25_search(query, bm25, documents, top_k=20):
    scores = bm25.get_scores(tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    return [
        {
            **documents[i],
            "score": float(scores[i])
        }
        for i in ranked_indices
    ]


# -------------------- VECTOR SEARCH --------------------

def vector_search(query, collection, embedding_model, top_k=20):
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    ).tolist()

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    output = []

    for i in range(len(result["ids"][0])):
        output.append({
            "id": result["ids"][0][i],
            "text": result["documents"][0][i],
            "metadata": result["metadatas"][0][i],
            "score": float(result["distances"][0][i])
        })

    return output


# -------------------- RECIPROCAL RANK FUSION --------------------

def hybrid_search(bm25_results, vector_results, k=60):
    scores = {}
    documents_by_id = {}

    for results in [bm25_results, vector_results]:
        for rank, document in enumerate(results, start=1):
            doc_id = document["id"]

            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (k + rank)
            )

            documents_by_id[doc_id] = document

    ranked_ids = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True
    )

    output = []

    for doc_id in ranked_ids:
        document = documents_by_id[doc_id].copy()
        document["score"] = scores[doc_id]
        output.append(document)

    return output


# -------------------- CROSS-ENCODER RERANKING --------------------

def rerank_results(query, candidates, reranker):
    candidates = candidates[:TOP_K]

    if not candidates:
        return []

    pairs = [
        [query, document["text"]]
        for document in candidates
    ]

    scores = reranker.predict(pairs)

    reranked = []

    for document, score in zip(candidates, scores):
        item = document.copy()
        item["rerank_score"] = float(score)
        reranked.append(item)

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return reranked[:FINAL_TOP_K]


# -------------------- HIT RATE @3 --------------------

def is_hit(result, expected_source, expected_page):
    metadata = result.get("metadata", {})

    actual_source = metadata.get("source", "")
    actual_page = metadata.get("page_or_section", "")

    return (
        actual_source == expected_source
        and str(actual_page).strip().lower()
        == str(expected_page).strip().lower()
    )


def calculate_hit_at_3(results, expected_source, expected_page):
    return any(
        is_hit(result, expected_source, expected_page)
        for result in results[:3]
    )


# -------------------- SAVE CSV --------------------

def save_csv(filename, rows, fieldnames):
    path = REPORT_DIR / filename

    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Report saved: {path}")


# -------------------- MAIN --------------------

def main():
    print("\nHYBRID SEARCH AND RERANKING")
    print("=" * 45)

    documents = load_documents()

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    print("\nBuilding BM25 index...")
    bm25 = build_bm25(documents)

    print("\nBuilding vector index...")
    collection = build_vector_index(
        documents,
        embedding_model
    )

    print("\nLoading cross-encoder...")
    reranker = CrossEncoder(RERANKER_MODEL)

    methods = [
        "BM25",
        "Vector",
        "Hybrid",
        "Hybrid + Rerank"
    ]

    hit_counts = {method: 0 for method in methods}
    detailed_rows = []

    print("\nRunning 10 evaluation questions...")
    print("=" * 45)

    for item in QUESTIONS:
        query = item["question"]

        bm25_results = bm25_search(
            query, bm25, documents, TOP_K
        )

        vector_results = vector_search(
            query, collection, embedding_model, TOP_K
        )

        hybrid_results = hybrid_search(
            bm25_results, vector_results
        )

        reranked_results = rerank_results(
            query, hybrid_results, reranker
        )

        result_sets = {
            "BM25": bm25_results,
            "Vector": vector_results,
            "Hybrid": hybrid_results,
            "Hybrid + Rerank": reranked_results
        }

        row = {
            "question_id": item["id"],
            "question": query,
            "expected_source": item["source"],
            "expected_page": item["page"]
        }

        for method, results in result_sets.items():
            hit = calculate_hit_at_3(
                results,
                item["source"],
                item["page"]
            )

            if hit:
                hit_counts[method] += 1

            row[method] = "Y" if hit else "N"

        detailed_rows.append(row)

        print(
            f"Q{item['id']:02d} | "
            + " | ".join(
                f"{method}: {row[method]}"
                for method in methods
            )
        )

    # Detailed evaluation report
    save_csv(
        "hit_rate_comparison.csv",
        detailed_rows,
        [
            "question_id",
            "question",
            "expected_source",
            "expected_page",
            "BM25",
            "Vector",
            "Hybrid",
            "Hybrid + Rerank"
        ]
    )

    # Summary report
    summary_rows = []

    for method in methods:
        hits = hit_counts[method]

        summary_rows.append({
            "method": method,
            "hits": f"{hits}/10",
            "hit_rate_at_3": round(hits / 10, 2)
        })

    save_csv(
        "summary.csv",
        summary_rows,
        ["method", "hits", "hit_rate_at_3"]
    )

    # Exact code diagnostic
    code_query = "HR-204"

    code_results = hybrid_search(
        bm25_search(code_query, bm25, documents, TOP_K),
        vector_search(
            code_query, collection, embedding_model, TOP_K
        )
    )

    code_rows = []

    for rank, result in enumerate(code_results[:5], start=1):
        code_rows.append({
            "rank": rank,
            "source": result["metadata"].get("source", ""),
            "page": result["metadata"].get("page_or_section", ""),
            "text_preview": result["text"][:250]
        })

    save_csv(
        "exact_code_diagnostic.csv",
        code_rows,
        ["rank", "source", "page", "text_preview"]
    )

    print("\nFINAL HIT RATE @3")
    print("=" * 45)

    for method in methods:
        print(
            f"{method}: "
            f"{hit_counts[method]}/10 "
            f"({hit_counts[method] * 10}%)"
        )

    print("\nTASK 2 EVALUATION COMPLETED")
    print(f"Total chunks indexed: {len(documents)}")
    print("Reranker: Top 20 -> Top 5")
    print(f"Reports directory: {REPORT_DIR}")


if __name__ == "__main__":
    main()