Task 3 – Enterprise Data and Security

Objective

Implement secure SQL tools, question routing, role-based document access, SQL safety checks, and a Google Drive connector design.

Project Structure

- "main.py" – Main implementation and security tests.
- "data/hr_salary_revision_policy.txt" – HR-only policy document.
- "data/enterprise.db" – Generated SQLite database.
- "reports/routing_evaluation.csv" – Six-question routing evaluation.
- "reports/security_test_results.json" – Security test summary.
- "reports/connector_design.json" – Google Drive connector design.

SQL Tools

Implemented two parameterized SQL tools:

- "get_leave_balance(emp_id)"
- "count_employees(department)"

The application uses a SQLite read-only connection with "PRAGMA query_only = ON" for SQL tool queries. This prevents write operations through the tool connection.

Question Routing

The router selects:

- RAG – Policy-related questions.
- SQL – Employee data questions.
- BOTH – Questions requiring policy and employee data.

Six test questions were evaluated and their routes were saved in "routing_evaluation.csv".

Role-Based Access Control

- Employees cannot retrieve HR-only salary revision policy content.
- HR users can retrieve the HR-only document.
- Access filtering is applied before document retrieval.

Security Test

A "DROP TABLE" operation was attempted through the read-only SQL connection. The operation was blocked successfully.

Salary Revision Test

- Employee role: Returns "I don't know" without exposing HR-only content.
- HR role: Retrieves the salary revision policy with its source.

Connector Design

A Google Drive connector design is provided in "connector_design.json".

The design includes:

- OAuth-based access.
- A 15-minute synchronization schedule.
- Detection of new and modified documents.
- Removal of chunks for deleted documents.
- Updating "last_synced_at" only after successful synchronization.

Run Instructions

Run from the repository root:

C:\Users\Admin\Desktop\pythontrain\.venv\Scripts\python.exe "WEEK5 ASSESSMENT\Task3_Enterprise_Data_and_Security\main.py"

Result

Task 3 execution completed successfully:

- SQL tools tested.
- Six routing questions evaluated.
- Employee and HR access controls tested.
- DROP TABLE operation blocked.
- Connector design generated.