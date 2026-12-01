import csv
import json
import logging
from pathlib import Path
from typing import List, Optional, Union

import fitz
from openpyxl import Workbook, load_workbook


logging.basicConfig(
    level=logging.ERROR,
    format="%(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent


def load_employees(path: Path) -> List[dict]:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        employees = []

        for row in reader:
            row["salary"] = int(row["salary"])
            employees.append(row)

    return employees


def write_employee_files(employees: List[dict]) -> int:
    json_path = BASE_DIR / "employees.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(employees, file, indent=4)

    high_earners = [
        employee for employee in employees
        if employee["salary"] > 50000
    ]

    with (BASE_DIR / "high_earners.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=employees[0].keys()
        )
        writer.writeheader()
        writer.writerows(high_earners)

    return len(high_earners)


def create_salary_excel(employees: List[dict]) -> int:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Employees"

    sheet.append(["id", "name", "department", "salary"])

    for employee in employees:
        sheet.append(list(employee.values()))

    excel_path = BASE_DIR / "salary.xlsx"
    workbook.save(excel_path)

    read_workbook = load_workbook(excel_path)
    read_sheet = read_workbook.active

    rows = read_sheet.max_row - 1
    read_workbook.close()

    return rows


def extract_pdf_text(path: Path) -> str:
    if not path.exists():
        document = fitz.open()
        page = document.new_page()
        page.insert_text((72, 72), "Sample PDF document for Task 2.")
        document.save(path)
        document.close()

    document = fitz.open(path)
    text = document[0].get_text()
    document.close()

    print(text[:100])
    return text


def read_file(path: Union[str, Path]) -> Optional[dict]:
    file_path = Path(path)

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except FileNotFoundError:
        logger.error("File not found: %s", file_path.name)

    except json.JSONDecodeError:
        logger.error("Invalid JSON file: %s", file_path.name)

    return None


def find_employee(name: Union[int, str]) -> Optional[dict]:
    employees = read_file(BASE_DIR / "employees.json")

    if employees is None:
        return None

    for employee in employees:
        if employee["name"].lower() == str(name).lower():
            return employee

    return None


def main() -> None:
    csv_path = BASE_DIR / "employees.csv"

    employees = load_employees(csv_path)
    print(f"Rows read: {len(employees)}")

    high_earners = write_employee_files(employees)
    print(f"High earners written: {high_earners}")

    excel_rows = create_salary_excel(employees)
    print(f"salary.xlsx created and read back: {excel_rows} rows")

    extract_pdf_text(BASE_DIR / "sample.pdf")

    read_file(BASE_DIR / "missing.txt")


if __name__ == "__main__":
    main()