"""
evaluate.py

Self-evaluation module.
Given a rubric (from introspect.py) and an agent's output,
ask the LLM to score the output on each criterion.

Returns a structured score dict and a weighted total.
"""

import json
from openai import OpenAI


MODEL = "gpt-4o"

PASSING_THRESHOLD = 4.0  # weighted average score out of 5 to stop evolving


def score_output(
    task: str,
    output: str,
    rubric: list[dict],
) -> dict:
    """
    Score an agent's output against the rubric.

    Returns:
      {
        "scores": {criterion_name: score (1–5), ...},
        "comments": {criterion_name: comment, ...},
        "weighted_total": float,
        "passed": bool,
      }
    """
    client = OpenAI()
    rubric_text = json.dumps(rubric, indent=2)

    system = (
        "You are a strict but fair evaluator of AI-generated research outputs. "
        "Respond only with valid JSON — no markdown, no explanation."
    )
    user = f"""
Task given to the agent:
\"\"\"{task}\"\"\"

Agent's output:
\"\"\"{output[:3000]}\"\"\"

Evaluation rubric:
{rubric_text}

Score the output on each criterion from 1 (very poor) to 5 (excellent).
Return a JSON object with:
  - "scores": dict mapping criterion name to integer score 1–5
  - "comments": dict mapping criterion name to a one-sentence justification

Be honest. Penalize vague, shallow, or unsupported output.
"""
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    data = json.loads(raw)

    scores = data.get("scores", {})
    comments = data.get("comments", {})

    # Compute weighted total
    weighted_total = 0.0
    total_weight = 0.0
    for criterion in rubric:
        name = criterion["criterion"]
        weight = float(criterion.get("weight", 1.0 / len(rubric)))
        score = scores.get(name, 1)
        weighted_total += score * weight
        total_weight += weight

    if total_weight > 0:
        weighted_total = weighted_total / total_weight # normalize to 5
    else:
        weighted_total = 0.0

    return {
        "scores": scores,
        "comments": comments,
        "weighted_total": round(weighted_total, 2),
        "passed": weighted_total >= PASSING_THRESHOLD,
    }


def format_score_report(eval_result: dict, rubric: list[dict]) -> str:
    """Pretty-print evaluation results for logging."""
    lines = ["=" * 50, "EVALUATION REPORT", "=" * 50]
    for criterion in rubric:
        name = criterion["criterion"]
        score = eval_result["scores"].get(name, "N/A")
        comment = eval_result["comments"].get(name, "")
        lines.append(f"  {name}: {score}/5 — {comment}")
    lines.append("-" * 50)
    lines.append(f"  Weighted Total: {eval_result['weighted_total']:.2f} / 5.00")
    lines.append(f"  Passed: {'YES' if eval_result['passed'] else 'NO'}")
    lines.append("=" * 50)
    return "\n".join(lines)
