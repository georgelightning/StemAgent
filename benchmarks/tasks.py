"""
benchmarks/tasks.py

A fixed set of research tasks used to measure baseline vs. stem agent.
Designed to span difficulty levels and topic domains.
"""

BENCHMARK_TASKS = [
    {
        "id": "T1",
        "task": "What is the current state of nuclear fusion energy research, "
                "and what are the main technical barriers to commercial viability?",
        "difficulty": "medium",
    },
    {
        "id": "T2",
        "task": "How are large language models being used in drug discovery, "
                "and what are the most promising recent results?",
        "difficulty": "hard",
    },
    {
        "id": "T3",
        "task": "What are the main approaches to carbon capture technology today, "
                "and how do their costs and scalability compare?",
        "difficulty": "medium",
    },
    {
        "id": "T4",
        "task": "What is the current regulatory landscape for AI in the European Union, "
                "and how does the EU AI Act affect foundation model providers?",
        "difficulty": "medium",
    },
    {
        "id": "T5",
        "task": "What are the leading theories explaining the Fermi Paradox, "
                "and what recent astronomical findings are relevant?",
        "difficulty": "easy",
    },
]
