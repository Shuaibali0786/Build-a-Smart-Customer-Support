import asyncio
from agents import Agent, Runner, RunConfig, handoff, function_tool, input_guardrail
from agents.guardrail import GuardrailFunctionOutput
from conections.config import config


# ------------------------------------------------
# 1. Guardrail (Negative / Offensive Input Handling)
# ------------------------------------------------
@input_guardrail
def block_negative_input(user_input: str) -> GuardrailFunctionOutput:
    """Block or rephrase offensive/negative input."""
    bad_words = ["stupid", "idiot", "hate"]
    if any(word in user_input.lower() for word in bad_words):
        return GuardrailFunctionOutput(
            valid=False,
            message="⚠️ Please keep your query respectful."
        )
    return GuardrailFunctionOutput(valid=True)


# ------------------------------------------------
# 2. Tools
# ------------------------------------------------

# FAQ Tool
@function_tool
def product_faq(question: str) -> str:
    """Answer basic product FAQs."""
    faqs = {
        "return policy": "Our return policy allows returns within 30 days.",
        "shipping time": "Shipping usually takes 3-5 business days.",
        "warranty": "We provide a 1-year warranty on all products."
    }
    return faqs.get(question.lower(), "Sorry, I don’t know the answer to that.")


# Order Status Tool (Simulated API)
@function_tool
def fetch_order_status(order_id: str) -> str:
    """Fetch order status from a simulated database."""
    fake_db = {
        "123": "Your order #123 is shipped and will arrive tomorrow.",
        "456": "Your order #456 is still being processed.",
        "789": "Your order #789 has been delivered."
    }
    return fake_db.get(order_id, "Order not found.")


# Escalation Tool (Human Agent)
@function_tool
def escalate_to_human(query: str) -> str:
    """Escalate to a human agent for complex queries."""
    return f"📞 Escalated to human support. Query: {query}"


# ------------------------------------------------
# 3. Smart Customer Support Agent
# ------------------------------------------------
customer_support_agent = Agent(
    name="CustomerSupportBot",
    instructions="""
    You are a smart customer support bot. 
    - Use product_faq for FAQs. 
    - Use fetch_order_status when asked about an order.
    - If the query is too complex or user seems unhappy, use escalate_to_human.
    """,
    tools=[product_faq, fetch_order_status, escalate_to_human],
    guardrails=[block_negative_input],
    model_settings={
        "tool_choice": "auto",   # Let the model auto-pick tools
        "metadata": {"team": "support-bot", "version": "1.0"}
    }
)


# ------------------------------------------------
# 4. Run Example
# ------------------------------------------------
async def run_agent():
    while True:
        user_input = input("💬 Customer: ")
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        result = await Runner.run(
            starting_agent=customer_support_agent,
            input=user_input,
            run_config=config
        )
        print("🤖 SupportBot:", result.final_output)


if __name__ == "__main__":
    asyncio.run(run_agent())
