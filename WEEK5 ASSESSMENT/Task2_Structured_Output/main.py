import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from sarvamai import SarvamAI


BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")

API_KEY = os.getenv("SARVAM_API_KEY")

if not API_KEY:
    raise ValueError("SARVAM_API_KEY not found in .env file")

client = SarvamAI(api_subscription_key=API_KEY)


class TicketInfo(BaseModel):
    customer_name: str
    product: str
    issue_type: str
    urgency: int = Field(ge=1, le=5)
    summary: str


tickets = [
    "Customer Ravi reports that his laptop screen is flickering. He needs it fixed soon.",
    "Priya cannot log in to her mobile banking application. She needs immediate assistance.",
    "Arun received a damaged headphone from the online store.",
    "Meena says her internet connection is very slow and affecting her work.",
    "Karthik was charged twice for a single purchase of a smartphone."
]


def extract_ticket(text):
    error_feedback = ""

    for attempt in range(1, 4):
        prompt = f"""
Extract ticket information from the text.

Return JSON with:
customer_name, product, issue_type, urgency, summary.

Urgency must be an integer between 1 and 5.

Ticket:
{text}

{error_feedback}
"""

        response = client.chat.completions(
            model="sarvam-105b-conversations",
            messages=[
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        raw_output = response.choices[0].message.content

        try:
            ticket = TicketInfo.model_validate_json(raw_output)
            print(f"Attempt {attempt}: success")
            return ticket

        except ValidationError as error:
            print(f"Attempt {attempt}: validation error")
            error_feedback = (
                f"Previous response failed validation:\n{error}\n"
                "Correct the errors and return valid JSON."
            )

    return {
        "status": "failed",
        "message": "Validation failed after 3 attempts."
    }


for index, text in enumerate(tickets, start=1):
    print(f"\nTICKET {index}")
    print("-" * 30)

    result = extract_ticket(text)

    if isinstance(result, TicketInfo):
        print(result.model_dump_json(indent=2))
    else:
        print(result)