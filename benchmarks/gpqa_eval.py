"""
benchmarks/gpqa_eval.py

Evaluates baseline vs stem-grown ResearchAgent on GPQA Diamond —
an industry-standard benchmark of 198 graduate-level science questions
used to evaluate frontier models like GPT-4, Claude, and Gemini.

Metric: Success Rate — proportion of questions where the agent's
research report supports the correct answer over the wrong ones.

Usage:
    python main.py gpqa
"""

import os
import json
import random
from datasets import load_dataset
from baseline import research_baseline
from specialized.agent import ResearchAgent
from openai import OpenAI

CLIENT = OpenAI()
SAMPLE_SIZE = 20  # number of GPQA questions to evaluate (full = 198, slow)


# ---------------------------------------------------------------------------
# Load GPQA Diamond
# ---------------------------------------------------------------------------

def load_gpqa(sample_size: int = SAMPLE_SIZE) -> list[dict]:
    """
    Load GPQA Diamond from HuggingFace and return a random sample.
    Each item: {question, correct_answer, incorrect_answers}
    """
    token = os.getenv("HF_TOKEN")
    dataset = load_dataset(
        "Idavidrein/gpqa",
        "gpqa_diamond",
        token=token,
        trust_remote_code=True,
    )

    items = []
    for row in dataset["train"]:
        items.append({
            "question": row["Question"],
            "correct_answer": row["Correct Answer"],
            "incorrect_answers": [
                row["Incorrect Answer 1"],
                row["Incorrect Answer 2"],
                row["Incorrect Answer 3"],
            ],
        })

    random.seed(42)  # reproducible sample
    return random.sample(items, min(sample_size, len(items)))


# ---------------------------------------------------------------------------
# Answer checker
# ---------------------------------------------------------------------------

def check_answer(report: str, question: str, correct: str, incorrect: list[str]) -> bool:
    """
    Ask GPT to do a binary check: does the report support the correct answer
    over the incorrect ones?

    This is much more constrained than general quality scoring —
    the LLM is checking a specific fact, not judging overall quality.
    """
    wrong_str = "\n".join(f"- {w}" for w in incorrect)

    response = CLIENT.chat.completions.create(
        model="gpt-4o",
        max_tokens=10,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise answer checker. "
                    "Reply with only YES or NO, nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Correct answer: {correct}\n\n"
                    f"Wrong answers:\n{wrong_str}\n\n"
                    f"Research report:\n{report[:2000]}\n\n"
                    "Does the research report contain information that "
                    "supports or points toward the correct answer "
                    "rather than the wrong answers? Reply YES or NO only."
                ),
            },
        ],
    )
    reply = response.choices[0].message.content.strip().upper()
    return reply.startswith("YES")


# ---------------------------------------------------------------------------
# Main evaluation runner
# ---------------------------------------------------------------------------

def run_gpqa_eval(
    agent: ResearchAgent,
    sample_size: int = SAMPLE_SIZE,
    output_file: str = "gpqa_results.json",
) -> dict:
    """
    Run GPQA Diamond evaluation on baseline and stem-grown agent.
    Returns results dict with success rates for both.
    """
    print("\n" + "=" * 70)
    print("GPQA DIAMOND EVALUATION")
    print(f"Industry-standard benchmark — {sample_size} graduate-level science questions")
    print("=" * 70)

    print("\nLoading GPQA Diamond dataset...")
    questions = load_gpqa(sample_size)
    print(f"Loaded {len(questions)} questions")

    baseline_correct = 0
    agent_correct = 0
    results = []

    for i, q in enumerate(questions):
        question = q["question"]
        correct = q["correct_answer"]
        incorrect = q["incorrect_answers"]

        print(f"\n[{i+1}/{len(questions)}] {question[:80]}...")

        # Baseline
        print("  Running baseline...")
        baseline_result = research_baseline(question)
        baseline_right = check_answer(
            baseline_result["report"], question, correct, incorrect
        )
        if baseline_right:
            baseline_correct += 1
        print(f"  Baseline: {'CORRECT' if baseline_right else 'WRONG'}")

        # Agent
        print("  Running ResearchAgent...")
        agent_result = agent.research(question, verbose=False)
        agent_right = check_answer(
            agent_result["report"], question, correct, incorrect
        )
        if agent_right:
            agent_correct += 1
        print(f"  Agent:    {'CORRECT' if agent_right else 'WRONG'}")

        results.append({
            "question": question[:100],
            "correct_answer": correct,
            "baseline_correct": baseline_right,
            "agent_correct": agent_right,
            "agent_citations": len(agent_result["citations"]),
        })

    # Compute success rates
    baseline_rate = baseline_correct / len(questions)
    agent_rate = agent_correct / len(questions)
    random_baseline = 0.25  # 4-choice multiple choice random chance

    summary = {
        "total_questions": len(questions),
        "baseline_correct": baseline_correct,
        "agent_correct": agent_correct,
        "baseline_success_rate": round(baseline_rate, 3),
        "agent_success_rate": round(agent_rate, 3),
        "improvement": round(agent_rate - baseline_rate, 3),
        "random_baseline": random_baseline,
        "agent_vs_random": round(agent_rate - random_baseline, 3),
    }

    print("\n" + "=" * 70)
    print("GPQA DIAMOND RESULTS")
    print("=" * 70)
    print(f"  Random chance baseline:     {random_baseline:.1%}")
    print(f"  Naive baseline (GPT-4o):    {baseline_rate:.1%} ({baseline_correct}/{len(questions)})")
    print(f"  Stem Agent:                 {agent_rate:.1%} ({agent_correct}/{len(questions)})")
    print(f"  Improvement over baseline:  {agent_rate - baseline_rate:+.1%}")
    print(f"  Improvement over random:    {agent_rate - random_baseline:+.1%}")
    print("=" * 70)

    output = {"summary": summary, "results": results}
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {output_file}")

    return output
