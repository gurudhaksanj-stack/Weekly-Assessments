import os
import json
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sarvamai import SarvamAI

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Configuration
BASE_DIR = Path(__file__).parent
ASSESSMENT_DIR = BASE_DIR.parent

load_dotenv(ASSESSMENT_DIR / ".env")

API_KEY = os.getenv("SARVAM_API_KEY")

if not API_KEY:
    raise ValueError("SARVAM_API_KEY not found")

client = SarvamAI(api_subscription_key=API_KEY)

MODEL = "glm5.3-flash"

PDF_PATH = ASSESSMENT_DIR / "novahome_smart_router_product_manual.pdf"
CHROMA_PATH = BASE_DIR / "chroma_db"

app = FastAPI(title="RAG Support Assistant")


# Request model
class AskRequest(BaseModel):
    question: str


class ClassifyRequest(BaseModel):
    ticket: str


class ChatRequest(BaseModel):
    message: str


# Load PDF and create Chroma database
loader = PyPDFLoader(str(PDF_PATH))
pages = loader.load()

for page in pages:
    page.metadata["page"] = page.metadata.get("page", 0) + 1

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)

chunks = splitter.split_documents(pages)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(CHROMA_PATH),
    collection_name="product_manual"
)

print(f"PDF pages: {len(pages)}")
print(f"Chunks created: {len(chunks)}")


# Retrieve relevant context
def retrieve_context(question):
    results = vectorstore.similarity_search_with_relevance_scores(
        question,
        k=3
    )
    print("RETRIEVAL DEBUG:", [(doc.page_content[:150], score) for doc, score in results])

    if not results:
        return [], []

    if results[0][1] < 0.15:
        return [], []

    documents = [item[0] for item in results]

    sources = sorted({
        doc.metadata["page"]
        for doc in documents
    })

    return documents, sources


# RAG answer
def generate_answer(question, documents):
    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    response = client.chat.completions_v2(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a product manual assistant. "
                    "Answer ONLY using the supplied context. "
                    "Do not use outside knowledge. "
                    "If the context does not contain the answer, "
                    "respond exactly: I don't know."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ],
        temperature=0
    )

    answer = response.choices[0].message.content.strip()

    if "I don't know" in answer:
        return "I don't know."

    return answer


# POST /ask
@app.post("/ask")
def ask(request: AskRequest):
    documents, sources = retrieve_context(request.question)

    if not documents:
        return {
            "answer": "I don't know.",
            "sources": []
        }

    answer = generate_answer(request.question, documents)

    if answer == "I don't know.":
        return {
            "answer": answer,
            "sources": []
        }

    return {
        "answer": answer,
        "sources": [{"page": page} for page in sources]
    }


# POST /classify
@app.post("/classify")
def classify(request: ClassifyRequest):
    prompt_path = ASSESSMENT_DIR / "prompts" / "classifier_v2.txt"

    if not prompt_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Classifier prompt V2 not found"
        )

    system_prompt = prompt_path.read_text(encoding="utf-8")

    response = client.chat.completions_v2(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.ticket}
        ],
        temperature=0
    )

    return {
        "category": response.choices[0].message.content.strip()
    }


# Existing Task 3 customer data
customers = {
    1: {"customer_id": 1, "plan": "Basic"},
    2: {"customer_id": 2, "plan": "Premium"},
    3: {"customer_id": 3, "plan": "Standard"}
}

DB_PATH = ASSESSMENT_DIR / "Task3_Tool_Calling" / "orders.db"


def get_customer(customer_id):
    customer = customers.get(int(customer_id))

    if customer is None:
        return {"success": False, "error": "Customer not found"}

    return {"success": True, "customer": customer}


def get_order_status(order_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT status FROM orders WHERE order_id = ?",
        (int(order_id),)
    )

    result = cursor.fetchone()
    conn.close()

    if result is None:
        return {"success": False, "error": "Order not found"}

    return {
        "success": True,
        "order_id": int(order_id),
        "status": result[0]
    }


# Tool definitions
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Get customer plan using customer ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "integer"}
                },
                "required": ["customer_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get order status using order ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "integer"}
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_manual",
            "description": "Search the product manual for product questions",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"}
                },
                "required": ["question"]
            }
        }
    }
]


def execute_tool(name, arguments):
    try:
        if name == "get_customer":
            return get_customer(arguments["customer_id"])

        if name == "get_order_status":
            return get_order_status(arguments["order_id"])

        if name == "search_manual":
            documents, sources = retrieve_context(
                arguments["question"]
            )

            if not documents:
                return {"answer": "I don't know."}

            return {
                "answer": generate_answer(
                    arguments["question"],
                    documents
                ),
                "sources": sources
            }

        return {"success": False, "error": "Unknown tool"}

    except Exception as error:
        return {"success": False, "error": str(error)}


# POST /chat
@app.post("/chat")
def chat(request: ChatRequest):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a customer support assistant. "
                "Use customer and order tools for account/order questions. "
                "Use search_manual for product manual questions. "
                "Do not invent information."
            )
        },
        {
            "role": "user",
            "content": request.message
        }
    ]

    for attempt in range(3):
        response = client.chat.completions_v2(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0
        )

        message = response.choices[0].message

        if not message.tool_calls:
            return {"answer": message.content}

        messages.append(
            message.model_dump(exclude_none=True)
        )

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            arguments = json.loads(
                tool_call.function.arguments
            )

            result = execute_tool(name, arguments)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result)
            })

    raise HTTPException(
        status_code=500,
        detail="Maximum tool calls reached"
    )


@app.get("/")
def home():
    return {"message": "RAG Support Assistant is running"}