"""
baseline.py

The naive baseline: answer a research question with a single LLM call.
No tools. No workflow. No iteration.

Used as the "before" in the before/after comparison.
"""

from openai import OpenAI

client = OpenAI()
MODEL = "gpt-4o"


def research_baseline(task: str) -> dict:
    """
    Naive single-prompt research: just ask GPT-4o to answer directly.
    Returns {"task", "report", "citations", "claims"} to match ResearchAgent output format.
    """
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=800,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research assistant. "
                    "Answer the user's research question as thoroughly as you can "
                    "based on your training knowledge."
                ),
            },
            {
                "role": "user",
                "content": task,
            },
        ],
    )
    report = response.choices[0].message.content.strip()
    return {
        "task": task,
        "report": report,
        "citations": [],   # no citations — it's a single prompt
        "claims": [],
        "eval": None,
    }
