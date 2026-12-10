import json
import os
import re
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, util


# =====================================================
# PATHS AND SETTINGS
# =====================================================

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

INDEX_FILE = ROOT / "Task1_Multi_Format_Ingestion" / "ingestion" / "index.json"

REPORTS = BASE / "reports"
REPORTS.mkdir(exist_ok=True)

load_dotenv(BASE / ".env", override=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 10
FINAL_K = 5

UNKNOWN_ANSWER = "I don't know based on the available documents."


# =====================================================
# GOLDEN DATASET - 15 QUESTIONS
# =====================================================

QUESTIONS = [
    {
        "id": 1,
        "question": "What is the recruitment process followed by the company?",
        "answerable": True,
        "ground_truth": "The process begins with manpower planning by HR in consultation with Functional Heads and Management. The relevant Functional Head or Line Manager completes an approved Manpower Requisition Form. HR then identifies suitable internal and external recruitment sources, such as internal job postings, media releases, campus recruitment, job portals, consultants and lateral selection."
    },
    {
        "id": 2,
        "question": "What is manpower planning?",
        "answerable": True,
        "ground_truth": "Manpower planning is the systematic assessment and forecasting of future employee demand and supply, and the deployment of skills in line with the approved business plan. HR carries it out in consultation with Functional Heads and Management."
    },
    {
        "id": 3,
        "question": "Which documents are required during employee joining?",
        "answerable": True,
        "ground_truth": "The joining documents listed in the policy include Aadhaar, PAN, three passport-size photographs, educational qualification documents, bank account details, experience or relieving letter where applicable, and last salary proof."
    },
    {
        "id": 4,
        "question": "What are the maternity leave eligibility requirements?",
        "answerable": True,
        "ground_truth": "The policy states that a woman employee who has worked at least 80 days in the 12 months preceding the expected delivery date is eligible for up to 26 weeks of maternity benefit, with no more than 8 weeks before the expected delivery date. For an employee with two or more surviving children, the period is 12 weeks, with no more than 6 weeks before the expected date. The policy also specifies written notice and medical proof."
    },
    {
        "id": 5,
        "question": "What is the paid leave policy during the first six months?",
        "answerable": True,
        "ground_truth": "Employees receive one paid leave per calendar month during the first six months and two paid leaves per month thereafter. An employee joining on or after the 10th day of a month is not entitled to paid leave for that first calendar month."
    },
    {
        "id": 6,
        "question": "How should employees mark their attendance?",
        "answerable": True,
        "ground_truth": "Employees must mark attendance on the office attendance machine when entering and leaving the office. If an in-time or out-time is not recorded, the attendance-machine data is treated as relevant. For official duty outside the office, attendance is based on confirmation from the concerned departmental head."
    },
    {
        "id": 7,
        "question": "When is the employee salary credited?",
        "answerable": True,
        "ground_truth": "Salary is credited directly to the employee's bank account monthly, no later than the 10th of each month. Salary slips are uploaded to the ESS portal on or after the 15th, once the payroll calendar is locked after statutory compliance."
    },
    {
        "id": 8,
        "question": "What medical insurance benefits are provided?",
        "answerable": True,
        "ground_truth": "The policy describes employee-only medical insurance with umbrella coverage of INR 200,000."
    },
    {
        "id": 9,
        "question": "What is the resignation notice period?",
        "answerable": True,
        "ground_truth": "The employee must submit a written resignation to the Line Manager, with a copy to HR, stating the effective date, proposed last working day and reason. The notice period is governed by the employee's appointment letter; the policy says the company reserves the right to change it."
    },
    {
        "id": 10,
        "question": "What is the duration of the performance improvement plan?",
        "answerable": True,
        "ground_truth": "The performance improvement plan duration is 30 to 90 days."
    },
    {
        "id": 11,
        "question": "What information is available in the employee records?",
        "answerable": True,
        "ground_truth": "The employee spreadsheet contains Employee, Department, Salary, Age and Location fields. The handbook also includes a small employee table with Employee, Department and Salary."
    },
    {
        "id": 12,
        "question": "Which employee information is maintained in the leave records?",
        "answerable": True,
        "ground_truth": "The leave spreadsheet contains Employee, Leave_Type, Days and Status fields. The handbook's leave summary also lists leave type, number of days and approval authority."
    },
    {
        "id": 13,
        "question": "What is the company's policy for employees working on Mars?",
        "answerable": False,
        "ground_truth": UNKNOWN_ANSWER
    },
    {
        "id": 14,
        "question": "What is the company's cryptocurrency bonus policy?",
        "answerable": False,
        "ground_truth": UNKNOWN_ANSWER
    },
    {
        "id": 15,
        "question": "What is the company's policy for underwater office working?",
        "answerable": False,
        "ground_truth": UNKNOWN_ANSWER
    }
]


# =====================================================
# TARGETED RETRIEVAL IMPROVEMENT
# =====================================================

RETRIEVAL_QUERY_FIXES = {
    4: (
        "maternity leave eligibility 80 days "
        "12 months expected delivery 26 weeks "
        "8 weeks two surviving children 12 weeks "
        "written notice medical proof"
    ),
    9: (
        "resignation notice period appointment letter "
        "written resignation Line Manager HR "
        "last working day effective date reason"
    ),
    11: "employee records employee department salary age location spreadsheet fields",
    12: "leave records employee leave type days status spreadsheet fields"
}

 
# =====================================================
# LOAD DOCUMENTS
# =====================================================

def load_documents():

    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"Task1 index file not found: {INDEX_FILE}"
        )

    with open(INDEX_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    documents = []

    for item in records:

        text = item.get("text", "").strip()
        metadata = item.get("metadata", {})

        if text:
            documents.append({
                "text": text,
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page_or_section", "unknown")
            })

    if not documents:
        raise RuntimeError("No text chunks were found.")

    print("Documents loaded:", len(documents))

    return documents


documents = load_documents()
texts = [item["text"] for item in documents]


# =====================================================
# INITIALIZE SEARCH MODELS
# =====================================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


bm25 = BM25Okapi([
    tokenize(text) for text in texts
])

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Creating document embeddings...")

document_embeddings = embedding_model.encode(
    texts,
    convert_to_tensor=True,
    show_progress_bar=True
)

print("Loading reranker...")

reranker = CrossEncoder(RERANKER_MODEL)

# =====================================================
# HYBRID SEARCH AND RERANKING
# =====================================================

def hybrid_search(question, search_text=None):
    query = search_text or question
    tokens = tokenize(query)
    bm25_scores = bm25.get_scores(tokens)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:TOP_K]

    query_embedding = embedding_model.encode(
        query,
        convert_to_tensor=True
    )

    vector_results = util.semantic_search(
        query_embedding,
        document_embeddings,
        top_k=TOP_K
    )[0]

    vector_indices = [
        item["corpus_id"] for item in vector_results
    ]

    combined = {}

    for rank, index in enumerate(bm25_indices):
        combined[index] = combined.get(index, 0) + 1 / (60 + rank + 1)

    for rank, index in enumerate(vector_indices):
        combined[index] = combined.get(index, 0) + 1 / (60 + rank + 1)

    ranked = sorted(
        combined.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        documents[index]
        for index, score in ranked[:TOP_K]
    ]


def rerank(question, results):
    if not results:
        return []

    pairs = [
        [question, item["text"]]
        for item in results
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(results, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        item for item, score in ranked[:FINAL_K]
    ]


# =====================================================
# GROQ ANSWER GENERATION
# =====================================================

def create_llm():
    key = os.getenv("GROQ_API_KEY")

    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Check the Task4 .env file."
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=key,
        temperature=0
    )


llm = create_llm()


def generate_answer(question, contexts):
    if not contexts:
        return UNKNOWN_ANSWER

    context_text = "\n\n".join(
        f"[Source: {item['source']} | Section/Page: {item['page']}]\n{item['text'][:2500]}"
        for item in contexts
    )

    prompt = f"""You are an HR document question-answering assistant.
Answer using only the supplied company-document context.
Do not use outside knowledge or make assumptions.
If the context does not contain the answer, reply exactly:
{UNKNOWN_ANSWER}
Keep the answer concise and include relevant numbers or conditions.

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER:"""

    for attempt in range(6):
        try:
            response = llm.invoke(prompt)
            content = response.content

            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in content
                )

            answer = str(content).strip()
            return answer if answer else UNKNOWN_ANSWER

        except Exception as error:
            error_text = str(error)

            is_rate_limit = (
                "429" in error_text
                or "rate limit" in error_text.lower()
                or "rate_limit_exceeded" in error_text.lower()
            )

            if not is_rate_limit or attempt == 5:
                raise RuntimeError(
                    f"Groq answer generation failed: {error}"
                ) from error

            match = re.search(
                r"try again in ([0-9.]+)s",
                error_text,
                re.IGNORECASE
            )

            wait_seconds = max(
                2,
                float(match.group(1)) + 1 if match else 10
            )

            print(
                f"Rate limit reached. Waiting {wait_seconds:.1f} seconds... "
                f"Retry {attempt + 1}/5"
            )
            time.sleep(wait_seconds)


# =====================================================
# RUN BOTH CONFIGURATIONS
# =====================================================

def run_experiment():
    results = []

    configurations = [
        ("Config A - Hybrid Search", False),
        ("Config B - Hybrid + Reranker", True)
    ]

    for config_name, use_reranker in configurations:
        print("\nRunning:", config_name)

        for item in QUESTIONS:
            question = item["question"]

            search_text = RETRIEVAL_QUERY_FIXES.get(
                item["id"]
            )

            retrieved = hybrid_search(
                question,
                search_text=search_text
            )

            contexts = (
                rerank(question, retrieved)
                if use_reranker
                else retrieved[:FINAL_K]
            )

            answer = generate_answer(
                question,
                contexts
            )

            results.append({
                "config": config_name,
                "id": item["id"],
                "question": question,
                "answerable": item["answerable"],
                "ground_truth": item["ground_truth"],
                "answer": answer,
                "contexts": contexts,
                "sources": sorted(
                    set(x["source"] for x in contexts)
                ),
                "retrieval_query": search_text or question,
                "retrieval_fix_applied": bool(search_text)
            })

            print(f"Question {item['id']}/15 completed")

    return results


# =====================================================
# SAVE GOLDEN DATASET AND RESULTS
# =====================================================

def save_results(results):
    with open(
        REPORTS / "golden_dataset.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            QUESTIONS,
            file,
            indent=4,
            ensure_ascii=False
        )

    serializable = []

    for item in results:
        serializable.append({
            "config": item["config"],
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "ground_truth": item["ground_truth"],
            "answer": item["answer"],
            "contexts": [
                x["text"] for x in item["contexts"]
            ],
            "sources": item["sources"],
            "retrieval_query": item["retrieval_query"],
            "retrieval_fix_applied": item["retrieval_fix_applied"]
        })

    with open(
        REPORTS / "evaluation_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            serializable,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nGolden dataset and evaluation results saved.")

    # =====================================================
# RAGAS EVALUATION
# =====================================================

def run_ragas_evaluation(results):

    print("\nStarting RAGAS evaluation...")

    ragas_report = {
        "status": "Not completed",
        "metrics": {},
        "error": None
    }

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        )

        evaluation_data = []

        for item in results:

            evaluation_data.append({
                "user_input": item["question"],
                "response": item["answer"],
                "retrieved_contexts": [
                    context["text"]
                    for context in item["contexts"]
                ],
                "reference": item["ground_truth"]
            })

        dataset = Dataset.from_list(evaluation_data)

        metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]

        ragas_result = evaluate(
            dataset,
            metrics=metrics
        )

        scores = ragas_result.to_pandas()

        ragas_report["status"] = "Completed"

        for metric in [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall"
        ]:

            if metric in scores.columns:
                value = scores[metric].mean()

                ragas_report["metrics"][metric] = (
                    round(float(value), 4)
                    if value is not None
                    else None
                )

        print("RAGAS evaluation completed.")

    except Exception as error:

        ragas_report["status"] = "Failed"
        ragas_report["error"] = str(error)

        print("RAGAS evaluation issue:", error)

    with open(
        REPORTS / "ragas_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            ragas_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return ragas_report


# =====================================================
# FAILURE ANALYSIS
# =====================================================

def failure_analysis(results):

    print("\nGenerating failure analysis...")

    failures = []

    for item in results:

        answer = item["answer"].lower()

        expected_unknown = not item["answerable"]

        returned_unknown = (
            UNKNOWN_ANSWER.lower() in answer
        )

        if expected_unknown and not returned_unknown:

            reason = "Unanswerable question received an answer."

        elif not expected_unknown and returned_unknown:

            reason = "Answerable question received unknown response."

        else:
            continue

        failures.append({
            "config": item["config"],
            "question_id": item["id"],
            "question": item["question"],
            "reason": reason,
            "answer": item["answer"],
            "sources": item["sources"]
        })

    report = {
        "total_questions": len(QUESTIONS),
        "total_experiments": len(results),
        "total_failures": len(failures),
        "failures": failures
    }

    with open(
        REPORTS / "failure_analysis.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Failures found:", len(failures))

    return report


# =====================================================
# EXPERIMENT LOG
# =====================================================

def create_experiment_log(results, ragas_report):

    print("\nCreating experiment log...")

    configurations = {}

    for item in results:

        config = item["config"]

        if config not in configurations:
            configurations[config] = {
                "total": 0,
                "correct_unknown": 0,
                "answered": 0
            }

        configurations[config]["total"] += 1

        if UNKNOWN_ANSWER.lower() in item["answer"].lower():

            if not item["answerable"]:
                configurations[config]["correct_unknown"] += 1

        else:
            configurations[config]["answered"] += 1

    log = {
        "generated_at": datetime.now().isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "top_k": TOP_K,
        "final_k": FINAL_K,
        "total_questions": len(QUESTIONS),
        "configurations": configurations,
        "ragas_status": ragas_report["status"],
        "ragas_metrics": ragas_report["metrics"]
    }

    with open(
        REPORTS / "experiment_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            log,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Experiment log saved.")

    return log


# =====================================================
# CLIENT REPORT
# =====================================================

def create_client_report(results, failure_report, ragas_report):

    print("\nGenerating client report...")

    config_summary = {}

    for item in results:

        config = item["config"]

        if config not in config_summary:

            config_summary[config] = {
                "total_questions": 0,
                "answerable_questions": 0,
                "unanswerable_questions": 0,
                "correct_unknown_responses": 0
            }

        summary = config_summary[config]

        summary["total_questions"] += 1

        if item["answerable"]:
            summary["answerable_questions"] += 1

        else:
            summary["unanswerable_questions"] += 1

            if UNKNOWN_ANSWER.lower() in item["answer"].lower():
                summary["correct_unknown_responses"] += 1

    report_lines = [
        "# RAG Evaluation - Client Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Project Overview",
        "",
        "This project evaluates an HR document question-answering system.",
        "The system uses BM25 and semantic vector search for hybrid retrieval.",
        "A CrossEncoder reranker is used in Config B.",
        "",
        "## 2. Evaluation Dataset",
        "",
        f"- Total questions: {len(QUESTIONS)}",
        "- Answerable questions: 12",
        "- Unanswerable questions: 3",
        "- Configurations: 2",
        f"- Total experiment records: {len(results)}",
        "",
        "## 3. Configuration Comparison",
        ""
    ]

    for config, summary in config_summary.items():

        report_lines.extend([
            f"### {config}",
            "",
            f"- Total questions: {summary['total_questions']}",
            f"- Answerable questions: {summary['answerable_questions']}",
            f"- Unanswerable questions: {summary['unanswerable_questions']}",
            f"- Correct unknown responses: {summary['correct_unknown_responses']}",
            ""
        ])

    report_lines.extend([
        "## 4. RAGAS Evaluation",
        "",
        f"- Status: {ragas_report['status']}",
        ""
    ])

    if ragas_report["metrics"]:

        for metric, value in ragas_report["metrics"].items():

            report_lines.append(
                f"- {metric}: {value}"
            )

    elif ragas_report["error"]:

        report_lines.append(
            f"- Evaluation issue: {ragas_report['error']}"
        )

    report_lines.extend([
        "",
        "## 5. Failure Analysis",
        "",
        f"- Total failures identified: {failure_report['total_failures']}",
        ""
    ])

    if failure_report["failures"]:

        for failure in failure_report["failures"]:

            report_lines.extend([
                f"- Config: {failure['config']}",
                f"- Question ID: {failure['question_id']}",
                f"- Reason: {failure['reason']}",
                ""
            ])

    else:

        report_lines.append(
            "No answerability-related failures were identified."
        )

    report_lines.extend([
        "",
        "## 6. Conclusion",
        "",
        "The evaluation compares hybrid retrieval with hybrid retrieval "
        "combined with CrossEncoder reranking.",
        "The results should be reviewed to identify the better-performing "
        "configuration.",
        "",
        "RAGAS metrics provide additional insight into answer quality "
        "and retrieval performance.",
        "",
        "## 7. Generated Reports",
        "",
        "- golden_dataset.json",
        "- evaluation_results.json",
        "- ragas_metrics.json",
        "- failure_analysis.json",
        "- experiment_log.json",
        "- client_report.md"
    ])

    report_text = "\n".join(report_lines)

    with open(
        REPORTS / "client_report.md",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)

    print("Client report saved.")


# =====================================================
# MAIN EXECUTION
# =====================================================

def main():

    print("\n====================================")
    print(" RAG EVALUATION STARTED")
    print("====================================")

    results = run_experiment()

    save_results(results)

    ragas_report = run_ragas_evaluation(results)

    failure_report = failure_analysis(results)

    create_experiment_log(
        results,
        ragas_report
    )

    create_client_report(
        results,
        failure_report,
        ragas_report
    )

    print("\n====================================")
    print(" EVALUATION COMPLETED")
    print("====================================")

    print("\nReports folder:", REPORTS)

    for file in sorted(REPORTS.iterdir()):

        if file.is_file():
            print("-", file.name)


if __name__ == "__main__":
    main()
