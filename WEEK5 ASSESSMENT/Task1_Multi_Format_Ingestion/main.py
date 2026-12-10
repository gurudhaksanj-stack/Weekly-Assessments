import os
import re
import json
import uuid
import hashlib
import argparse
import threading
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser

import pymupdf
import pytesseract
import openpyxl

from PIL import Image
from docx import Document
from fastapi import FastAPI
from pydantic import BaseModel


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
INGESTION_DIR = BASE_DIR / "ingestion"

MANIFEST_FILE = INGESTION_DIR / "manifest.json"
INDEX_FILE = INGESTION_DIR / "index.json"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

ALLOWED_ROLES = ["employee", "hr", "admin"]

# Update only if Tesseract is installed elsewhere.
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ==========================================
# DIRECTORY SETUP
# ==========================================

for folder in [DATA_DIR, REPORT_DIR, INGESTION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# DOCUMENT HASHING
# ==========================================

def calculate_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


# ==========================================
# HTML EXTRACTION
# ==========================================

class TextExtractor(HTMLParser):

    def __init__(self):
        super().__init__()
        self.text = []

    def handle_data(self, data):
        if data.strip():
            self.text.append(data.strip())


# ==========================================
# UNIFIED DOCUMENT LOADER
# ==========================================

def load_document(path):

    path = Path(path)
    extension = path.suffix.lower()

    items = []

    # PDF EXTRACTION + OCR FALLBACK
    if extension == ".pdf":

        pdf = pymupdf.open(path)

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text().strip()

            if len(text) < 30:

                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2)
                )

                image = Image.frombytes(
                    "RGB",
                    [pix.width, pix.height],
                    pix.samples
                )

                text = pytesseract.image_to_string(image)

                print(
                    f"OCR processed: {path.name}, "
                    f"page {page_number}"
                )

            if text.strip():

                items.append({
                    "text": text,
                    "source": path.name,
                    "page_or_section": f"Page {page_number}"
                })

        pdf.close()

    # DOCX EXTRACTION
    elif extension == ".docx":

        document = Document(path)

        section_number = 0

        for paragraph in document.paragraphs:

            text = paragraph.text.strip()

            if text:
                section_number += 1

                items.append({
                    "text": text,
                    "source": path.name,
                    "page_or_section": f"Paragraph {section_number}"
                })

        for table_number, table in enumerate(
            document.tables, start=1
        ):

            rows = []

            for row in table.rows:

                rows.append(
                    " | ".join(cell.text for cell in row.cells)
                )

            items.append({
                "text": "\n".join(rows),
                "source": path.name,
                "page_or_section": f"Table {table_number}"
            })

    # EXCEL EXTRACTION
    elif extension in [".xlsx", ".xlsm"]:

        workbook = openpyxl.load_workbook(
            path,
            data_only=True
        )

        for sheet in workbook.worksheets:

            rows = []

            for row in sheet.iter_rows(values_only=True):

                values = [
                    str(value)
                    for value in row
                    if value is not None
                ]

                if values:
                    rows.append(" | ".join(values))

            if rows:

                items.append({
                    "text": "\n".join(rows),
                    "source": path.name,
                    "page_or_section": f"Sheet: {sheet.title}"
                })

        workbook.close()

    # HTML EXTRACTION
    elif extension in [".html", ".htm"]:

        parser = TextExtractor()

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            parser.feed(file.read())

        items.append({
            "text": "\n".join(parser.text),
            "source": path.name,
            "page_or_section": "HTML Document"
        })

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    return items


# ==========================================
# TEXT CHUNKING
# ==========================================

def create_chunks(items, source_hash):

    chunks = []

    for item in items:

        text = re.sub(
            r"\s+",
            " ",
            item["text"]
        ).strip()

        if not text:
            continue

        start = 0

        while start < len(text):

            end = min(
                start + CHUNK_SIZE,
                len(text)
            )

            chunk_text = text[start:end].strip()

            if chunk_text:

                now = datetime.now(
                    timezone.utc
                ).isoformat()

                chunks.append({

                    "id": str(uuid.uuid4()),

                    "text": chunk_text,

                    "metadata": {

                        "source": item["source"],

                        "page_or_section":
                            item["page_or_section"],

                        "created_date": now,

                        "last_synced_at": now,

                        "allowed_roles":
                            ALLOWED_ROLES.copy(),

                        "document_hash": source_hash
                    }
                })

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# ==========================================
# MANIFEST MANAGEMENT
# ==========================================

def load_json(path, default):

    if path.exists():

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    return default


def save_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# INGESTION ENGINE
# ==========================================

def process_ingestion():

    manifest = load_json(
        MANIFEST_FILE,
        {}
    )

    index = load_json(
        INDEX_FILE,
        []
    )

    files = sorted(
        [
            path
            for path in DATA_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in [
                ".pdf",
                ".docx",
                ".xlsx",
                ".xlsm",
                ".html",
                ".htm"
            ]
        ]
    )

    indexed_count = 0
    skipped_count = 0
    changed_count = 0

    total_new_chunks = 0

    for path in files:

        file_hash = calculate_hash(path)

        old_hash = manifest.get(path.name, {}).get(
            "hash"
        )

        # UNCHANGED DOCUMENT
        if old_hash == file_hash:

            print(f"SKIPPED: {path.name}")

            skipped_count += 1

            continue

        print(f"PROCESSING: {path.name}")

        # Remove old chunks belonging to this source
        index = [
            chunk
            for chunk in index
            if chunk["metadata"]["source"] != path.name
        ]

        # Load document
        items = load_document(path)

        # Create chunks
        new_chunks = create_chunks(
            items,
            file_hash
        )

        index.extend(new_chunks)

        total_new_chunks += len(new_chunks)

        manifest[path.name] = {

            "hash": file_hash,

            "last_synced_at":
                datetime.now(timezone.utc).isoformat(),

            "chunk_count": len(new_chunks)
        }

        indexed_count += 1

        if old_hash is not None:
            changed_count += 1

        print(
            f"INDEXED: {path.name} "
            f"({len(new_chunks)} chunks)"
        )

    # Save index and manifest
    save_json(INDEX_FILE, index)

    save_json(MANIFEST_FILE, manifest)

    result = {

        "total_files": len(files),

        "indexed_files": indexed_count,

        "skipped_files": skipped_count,

        "changed_files": changed_count,

        "new_chunks": total_new_chunks,

        "total_chunks": len(index),

        "timestamp":
            datetime.now(timezone.utc).isoformat()
    }

    save_json(
        REPORT_DIR / "latest_ingestion.json",
        result
    )

    print("\n========== INGESTION SUMMARY ==========")

    print(json.dumps(result, indent=4))

    print("=======================================")

    return result


# ==========================================
# FASTAPI + SIMPLE ASYNC QUEUE
# ==========================================

app = FastAPI(
    title="Multi-Format Document Ingestion API",
    version="1.0"
)

executor = ThreadPoolExecutor(max_workers=2)

tasks = {}

task_lock = threading.Lock()


def run_background_task(task_id):

    with task_lock:

        tasks[task_id] = {
            "status": "processing"
        }

    try:

        result = process_ingestion()

        with task_lock:

            tasks[task_id] = {
                "status": "completed",
                "result": result
            }

    except Exception as error:

        with task_lock:

            tasks[task_id] = {
                "status": "failed",
                "error": str(error)
            }


class IngestionRequest(BaseModel):

    source: str = "all"


@app.post("/ingest")
def start_ingestion(request: IngestionRequest):

    task_id = str(uuid.uuid4())

    with task_lock:

        tasks[task_id] = {
            "status": "queued"
        }

    executor.submit(
        run_background_task,
        task_id
    )

    return {
        "message": "Ingestion queued successfully",
        "task_id": task_id,
        "status": "queued"
    }


@app.get("/ingest/{task_id}")
def get_task_status(task_id: str):

    with task_lock:

        task = tasks.get(task_id)

    if task is None:

        return {
            "error": "Task not found"
        }

    return {
        "task_id": task_id,
        **task
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "Document Ingestion API"
    }


# ==========================================
# COMMAND LINE EXECUTION
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-once",
        action="store_true"
    )

    args = parser.parse_args()

    if args.run_once:

        process_ingestion()

    else:

        import uvicorn

        uvicorn.run(
            app,
            host="127.0.0.1",
            port=8000
        )
        