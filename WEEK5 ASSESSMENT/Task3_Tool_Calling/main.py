import os
import json
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from sarvamai import SarvamAI


BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")

API_KEY = os.getenv("SARVAM_API_KEY")

if not API_KEY:
    raise ValueError("SARVAM_API_KEY not found")

client = SarvamAI(api_subscription_key=API_KEY)


# Mock CRM data
customers = {
    1: {"customer_id": 1, "plan": "Basic"},
    2: {"customer_id": 2, "plan": "Premium"},
    3: {"customer_id": 3, "plan": "Standard"}
}


# SQLite database
DB_PATH = BASE_DIR / "orders.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    status TEXT
)
""")

cursor.execute("""
INSERT OR IGNORE INTO orders VALUES
(1042, 'out for delivery'),
(1043, 'processing'),
(1044, 'delivered')
""")

conn.commit()
conn.close()


# Tool 1
def get_customer(customer_id):
    customer = customers.get(int(customer_id))

    if customer is None:
        return {
            "success": False,
            "error": f"Customer {customer_id} not found"
        }

    return {
        "success": True,
        "customer": customer
    }


# Tool 2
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
        return {
            "success": False,
            "error": f"Order {order_id} not found"
        }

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
    }
]


# Safe tool execution
def execute_tool(name, arguments):
    try:
        if name == "get_customer":
            return get_customer(arguments["customer_id"])

        elif name == "get_order_status":
            return get_order_status(arguments["order_id"])

        else:
            return {
                "success": False,
                "error": f"Unknown tool: {name}"
            }

    except (KeyError, ValueError, TypeError) as error:
        return {
            "success": False,
            "error": str(error)
        }


# Ask model to decide tool calls
messages = [
    {
        "role": "user",
        "content": "Which plan is customer 2 on and where is order 1042?"
    }
]

print("USER: Which plan is customer 2 on and where is order 1042?")

response = client.chat.completions_v2(
    model="glm5.3-flash",
    messages=messages,
    tools=tools,
    tool_choice="auto",
    temperature=0
)

message = response.choices[0].message
messages.append(message.model_dump(exclude_none=True))

# Execute model-requested tools
if message.tool_calls:
    for tool_call in message.tool_calls:
        name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        print(f"\nTool: {name}({arguments})")

        result = execute_tool(name, arguments)

        print("Tool result:", result)

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result)
        })

    # Get final answer
    final_response = client.chat.completions_v2(
        model="glm5.3-flash",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0
    )

    print("\nAnswer:")
    print(final_response.choices[0].message.content)

else:
    print("\nAnswer:")
    print(message.content)


# Test unknown ID and unknown tool
print("\n--- ERROR HANDLING TESTS ---")

print("Unknown customer:", get_customer(999))
print("Unknown order:", get_order_status(9999))
print("Unknown tool:", execute_tool("delete_customer", {}))