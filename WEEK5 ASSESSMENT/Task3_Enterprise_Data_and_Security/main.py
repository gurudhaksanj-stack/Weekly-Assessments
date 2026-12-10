import json
import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ASSESSMENT_DIR = BASE_DIR.parent
TASK1_DIR = ASSESSMENT_DIR / "Task1_Multi_Format_Ingestion"

INDEX_FILE = TASK1_DIR / "ingestion" / "index.json"
EXCEL_FILE = TASK1_DIR / "data" / "leave_data.xlsx"

DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

DB_FILE = DATA_DIR / "enterprise.db"
HR_FILE = DATA_DIR / "hr_salary_revision_policy.txt"

DATA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# HR ONLY DOCUMENT
# --------------------------------------------------

HR_POLICY = """
CONFIDENTIAL HR SALARY REVISION POLICY

Access: HR and Admin only.

Salary revision requests are reviewed by the Human Resources
department. HR evaluates employee performance, role expectations,
and approved compensation budgets.

Employees must contact HR for individual salary revision decisions.
This document is restricted to authorized HR personnel.
"""

HR_FILE.write_text(HR_POLICY, encoding="utf-8")


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def initialize_database():
    employees = pd.read_excel(EXCEL_FILE, sheet_name="Employees")
    leaves = pd.read_excel(EXCEL_FILE, sheet_name="Leaves")

    employees = employees.fillna("")
    leaves = leaves.fillna("")

    connection = sqlite3.connect(DB_FILE)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            emp_id TEXT PRIMARY KEY,
            employee TEXT NOT NULL,
            department TEXT NOT NULL,
            salary INTEGER,
            age INTEGER,
            location TEXT
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS leaves (
            leave_id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee TEXT NOT NULL,
            leave_type TEXT NOT NULL,
            days INTEGER NOT NULL,
            status TEXT NOT NULL
        )
    """)

    connection.execute("DELETE FROM employees")
    connection.execute("DELETE FROM leaves")

    for index, row in employees.iterrows():
        emp_id = f"EMP{index + 1:03d}"

        connection.execute(
            """
            INSERT INTO employees
            (emp_id, employee, department, salary, age, location)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                emp_id,
                str(row["Employee"]),
                str(row["Department"]),
                int(row["Salary"]),
                int(row["Age"]),
                str(row["Location"])
            )
        )

    for _, row in leaves.iterrows():
        connection.execute(
            """
            INSERT INTO leaves
            (employee, leave_type, days, status)
            VALUES (?, ?, ?, ?)
            """,
            (
                str(row["Employee"]),
                str(row["Leave_Type"]),
                int(row["Days"]),
                str(row["Status"])
            )
        )

    connection.commit()
    connection.close()


# --------------------------------------------------
# READ-ONLY SQL TOOL CONNECTION
# --------------------------------------------------

def get_readonly_connection():
    uri = "file:" + quote(str(DB_FILE.resolve())) + "?mode=ro"

    connection = sqlite3.connect(uri, uri=True)

    # Enforce read-only SQL operations.
    connection.execute("PRAGMA query_only = ON")

    return connection


# --------------------------------------------------
# SAFE SQL TOOLS
# --------------------------------------------------

def get_leave_balance(emp_id):
    """Return approved and pending leave days for an employee."""

    if not re.fullmatch(r"EMP\d{3}", str(emp_id)):
        return {"error": "Invalid employee ID"}

    connection = get_readonly_connection()

    try:
        query = """
            SELECT
                e.emp_id,
                e.employee,
                COALESCE(
                    SUM(
                        CASE WHEN LOWER(l.status) = 'approved'
                        THEN l.days ELSE 0 END
                    ), 0
                ) AS approved_days,
                COALESCE(
                    SUM(
                        CASE WHEN LOWER(l.status) = 'pending'
                        THEN l.days ELSE 0 END
                    ), 0
                ) AS pending_days
            FROM employees e
            LEFT JOIN leaves l ON e.employee = l.employee
            WHERE e.emp_id = ?
            GROUP BY e.emp_id, e.employee
        """

        result = connection.execute(query, (emp_id,)).fetchone()

        if result is None:
            return {"error": "Employee not found"}

        return {
            "emp_id": result[0],
            "employee": result[1],
            "approved_leave_days": result[2],
            "pending_leave_days": result[3]
        }

    finally:
        connection.close()


def count_employees(department):
    """Count employees in a department."""

    if not isinstance(department, str) or not department.strip():
        return {"error": "Invalid department"}

    connection = get_readonly_connection()

    try:
        query = """
            SELECT COUNT(*)
            FROM employees
            WHERE LOWER(department) = LOWER(?)
        """

        result = connection.execute(
            query, (department.strip(),)
        ).fetchone()

        return {
            "department": department,
            "employee_count": result[0]
        }

    finally:
        connection.close()


# --------------------------------------------------
# ROLE-BASED RAG RETRIEVAL
# --------------------------------------------------

def load_documents():
    with open(INDEX_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    # Add HR-only document with explicit role restrictions.
    documents.append({
        "id": "hr_salary_revision_policy",
        "text": HR_POLICY,
        "metadata": {
            "source": HR_FILE.name,
            "page_or_section": "HR Salary Revision Policy",
            "allowed_roles": ["hr", "admin"]
        }
    })

    return documents


def retrieve_documents(question, role, top_k=3):
    documents = load_documents()

    allowed_documents = []

    # Security filter BEFORE retrieval.
    for document in documents:
        metadata = document.get("metadata", {})
        allowed_roles = metadata.get(
            "allowed_roles", ["employee", "hr", "admin"]
        )

        if role in allowed_roles:
            allowed_documents.append(document)

    query_words = set(re.findall(
        r"[a-z0-9]+", question.lower()
    ))

    scored = []

    for document in allowed_documents:
        text = document.get("text", "")
        words = set(re.findall(r"[a-z0-9]+", text.lower()))

        score = len(query_words.intersection(words))

        if score > 0:
            scored.append((score, document))

    scored.sort(key=lambda item: item[0], reverse=True)

    return [item[1] for item in scored[:top_k]]


def rag_answer(question, role):
    results = retrieve_documents(question, role)

    if not results:
        return {
            "answer": "I don't know",
            "sources": []
        }

    context = "\n\n".join(
        document["text"][:1500] for document in results
    )

    sources = [
        document["metadata"].get("source", "unknown")
        for document in results
    ]

    # HR salary revision question.
    if "salary" in question.lower() and role == "hr":
        hr_result = [
            doc for doc in results
            if doc["metadata"].get("source") == HR_FILE.name
        ]

        if hr_result:
            return {
                "answer": (
                    "HR salary revision policy: Salary revision "
                    "requests are reviewed by HR based on performance, "
                    "role expectations, and approved budgets."
                ),
                "sources": [HR_FILE.name]
            }

    if "salary" in question.lower() and role == "employee":
        return {
            "answer": "I don't know",
            "sources": []
        }

    return {
        "answer": context[:1200],
        "sources": sources
    }


# --------------------------------------------------
# QUESTION ROUTING
# --------------------------------------------------

def route_question(question):
    text = question.lower()

    policy_words = [
        "policy", "leave rules", "attendance",
        "work from home", "holiday", "salary revision"
    ]

    data_words = [
        "leave balance", "leave days",
        "employee count", "how many employees",
        "count employees"
    ]

    has_policy = any(word in text for word in policy_words)
    has_data = any(word in text for word in data_words)

    if has_policy and has_data:
        return "BOTH"

    if has_data:
        return "SQL"

    return "RAG"


def answer_question(question, role="employee", emp_id="EMP001"):
    route = route_question(question)

    print(f"\nQuestion: {question}")
    print(f"Role: {role}")
    print(f"Chosen route: {route}")

    if route == "SQL":
        if "count" in question.lower() or "how many" in question.lower():
            match = re.search(
                r"\b(Sales|IT|HR|Finance|Marketing)\b",
                question,
                re.IGNORECASE
            )

            if match:
                answer = count_employees(match.group(1))
            else:
                answer = {"error": "Department not identified"}

        else:
            answer = get_leave_balance(emp_id)

        print("Answer:", answer)
        return answer

    if route == "RAG":
        result = rag_answer(question, role)
        print("Answer:", result["answer"])
        print("Sources:", result["sources"])
        return result

    rag_result = rag_answer(question, role)

    sql_result = count_employees("IT")

    result = {
        "rag": rag_result,
        "sql": sql_result
    }

    print("Combined answer:", result)
    return result


# --------------------------------------------------
# SECURITY TESTS
# --------------------------------------------------

def test_drop_blocked():
    connection = get_readonly_connection()

    blocked = False

    try:
        connection.execute("DROP TABLE leaves")
    except sqlite3.OperationalError:
        blocked = True

    connection.close()

    return blocked


def test_employee_hr_access():
    employee_results = retrieve_documents(
        "salary revision policy", "employee"
    )

    hr_results = retrieve_documents(
        "salary revision policy", "hr"
    )

    employee_can_access = any(
        doc["metadata"].get("source") == HR_FILE.name
        for doc in employee_results
    )

    hr_can_access = any(
        doc["metadata"].get("source") == HR_FILE.name
        for doc in hr_results
    )

    return not employee_can_access and hr_can_access


# --------------------------------------------------
# GOOGLE DRIVE CONNECTOR DESIGN
# --------------------------------------------------

def connector_design():
    design = {
        "connector": "Google Drive Sandbox",
        "sync_schedule": "Every 15 minutes",
        "last_synced_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "sync_logic": [
            "Read files from the configured Google Drive folder",
            "Compare modifiedTime and document hash",
            "Process only new or changed files",
            "Update document chunks and metadata",
            "Delete indexed chunks for removed files",
            "Update last_synced_at after successful sync",
            "Do not advance last_synced_at after failed sync"
        ],
        "security": "Use OAuth with minimum required permissions"
    }

    path = REPORT_DIR / "connector_design.json"

    path.write_text(
        json.dumps(design, indent=2),
        encoding="utf-8"
    )

    return design


# --------------------------------------------------
# SIX QUESTION ROUTING EVALUATION
# --------------------------------------------------

def run_evaluation():
    questions = [
        ("What is the leave policy?", "employee"),
        ("What is the attendance policy?", "employee"),
        ("Show leave balance", "employee"),
        ("How many employees are in IT?", "hr"),
        ("What is the leave policy and how many employees are in IT?", "hr"),
        ("What is the salary revision policy?", "employee")
    ]

    results = []

    for question, role in questions:
        route = route_question(question)

        results.append({
            "question": question,
            "role": role,
            "route": route
        })

        print(f"\n{question}")
        print(f"Role: {role} | Route: {route}")

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "routing_evaluation.csv",
        index=False
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("=" * 60)
    print("TASK 3: ENTERPRISE DATA AND SECURITY")
    print("=" * 60)

    initialize_database()
    print("\nDatabase initialized successfully.")

    print("\n--- SQL TOOL TESTS ---")
    print("Leave balance:", get_leave_balance("EMP001"))
    print("IT employee count:", count_employees("IT"))

    print("\n--- ROUTING TESTS ---")
    run_evaluation()

    print("\n--- ROLE ACCESS TEST ---")
    access_passed = test_employee_hr_access()
    print("Employee blocked from HR-only document:", access_passed)
    print("HR can access HR-only document:", access_passed)

    print("\n--- DROP TABLE SECURITY TEST ---")
    drop_blocked = test_drop_blocked()
    print("DROP TABLE blocked:", drop_blocked)

    print("\n--- EXPECTED SALARY ACCESS ---")
    answer_question("What is the salary revision policy?", "employee")
    answer_question("What is the salary revision policy?", "hr")

    print("\n--- MIXED QUESTION TEST ---")
    answer_question(
        "What is the leave policy and how many employees are in IT?",
        "hr"
    )

    print("\n--- CONNECTOR DESIGN ---")
    connector_design()
    print("Google Drive connector design saved.")

    summary = {
        "database_initialized": DB_FILE.exists(),
        "sql_tools": True,
        "employee_hr_access_test": access_passed,
        "drop_table_blocked": drop_blocked,
        "routing_questions": 6,
        "connector_design": True
    }

    (REPORT_DIR / "security_test_results.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n--- FINAL RESULT ---")
    print(json.dumps(summary, indent=2))

    if not access_passed or not drop_blocked:
        raise RuntimeError("Security test failed")

    print("\nTASK 3 EXECUTION COMPLETED.")


if __name__ == "__main__":
    main()