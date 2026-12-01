import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from sarvamai import SarvamAI


BASE_DIR = Path(__file__).parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("SARVAM_API_KEY")

if not API_KEY:
    raise ValueError("SARVAM_API_KEY not found in .env file")

client = SarvamAI(api_subscription_key=API_KEY)


def run_eval(version):
    prompt_path = BASE_DIR / "prompts" / f"classifier_{version}.txt"
    dataset_path = BASE_DIR / "golden.jsonl"

    with open(prompt_path, "r", encoding="utf-8") as file:
        system_prompt = file.read()

    correct = 0
    total = 0

    with open(dataset_path, "r", encoding="utf-8") as file:
        for line in file:
            ticket_data = json.loads(line)

            ticket = ticket_data["ticket"]
            expected = ticket_data["category"]

            response = client.chat.completions(
                model="sarvam-105b-conversations",
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": ticket
                    }
                ],
                temperature=0
            )

            answer = response.choices[0].message.content.strip()

            match = re.search(
                r"\b(Billing|Technical|Account)\b",
                answer,
                re.IGNORECASE
            )

            predicted = match.group(1).capitalize() if match else ""

            if predicted == expected:
                correct += 1

            total += 1

    accuracy = (correct / total) * 100

    print(
        f"{version}: {correct}/{total} "
        f"({accuracy:.0f}%)"
    )

    return accuracy


if __name__ == "__main__":
    accuracy_v1 = run_eval("v1")
    accuracy_v2 = run_eval("v2")

    print("\nACCURACY COMPARISON")
    print(f"v1: {accuracy_v1:.0f}%")
    print(f"v2: {accuracy_v2:.0f}%")
    print(f"Difference: {accuracy_v2 - accuracy_v1:.0f}%")
