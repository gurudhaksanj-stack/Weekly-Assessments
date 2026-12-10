Week 5 Assessment – Task 1

Multi-Format Document Ingestion Pipeline

1. Project Overview

This project implements a multi-format document ingestion pipeline for an enterprise HR search assistant.

It supports PDF, scanned PDF with OCR fallback, DOCX, and Excel documents.

2. Supported Formats

- PDF – PyMuPDF
- Scanned PDF – Tesseract OCR fallback
- DOCX – python-docx
- Excel – openpyxl (multiple sheets)

3. Features

- Unified "load_document(path)" function.
- SHA-256 document hashing.
- Automatic skipping of unchanged documents.
- Re-indexing only modified documents.
- Chunk-level metadata:
  - source
  - page_or_section
  - created_date
  - last_synced_at
  - allowed_roles
- Asynchronous ingestion using a background thread queue.
- FastAPI endpoints for ingestion and task status.

4. Project Structure

Task1_Multi_Format_Ingestion/
├── data/
│   ├── policy.pdf
│   ├── scanned_policy.pdf
│   ├── handbook.docx
│   └── leave_data.xlsx
├── ingestion/
│   ├── manifest.json
│   └── index.json
├── reports/
│   └── latest_ingestion.json
├── main.py
├── requirements.txt
└── README.md

5. Test Results

Run 1 – Initial Ingestion

Metric| Result
Files indexed| 4
Total chunks| 208
OCR fallback| Successful

Run 2 – Unchanged Files

Metric| Result
Files skipped| 4
New chunks| 0

Run 3 – Modified Document

Metric| Result
Files re-indexed| 1
Files skipped| 3
Total chunks| 209

6. API Endpoints

Method| Endpoint| Purpose
POST| "/ingest"| Start asynchronous ingestion
GET| "/ingest/{task_id}"| Check task status
GET| "/health"| Health check

7. Execution

Run ingestion:

python main.py --run-once

Start API:

uvicorn main:app --reload --port 8000

Swagger documentation:

"http://127.0.0.1:8000/docs"

8. Technologies

- Python
- FastAPI
- PyMuPDF
- Tesseract OCR
- python-docx
- openpyxl
- SHA-256
- ThreadPoolExecutor

9. Conclusion

Successfully implemented and tested a multi-format document ingestion pipeline with OCR fallback, document hashing, metadata management, change detection, and asynchronous API-based ingestion.