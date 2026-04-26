"""
introspect.py

The stem agent's self-discovery module.
Given a task class (e.g. "Deep Research"), it asks the LLM:
  1. What workflow steps does an expert follow?
  2. What tools are needed?
  3. What does a high-quality result look like (rubric)?
  4. What's a good sample task to self-test on?
"""

import json
from openai import OpenAI


MODEL = "gpt-4o"


def _chat(system: str, user: str, temperature: float = 0.7) -> str:
    client = OpenAI()
    response = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def discover_workflow(task_class: str) -> list[dict]:
    """
    Ask the LLM to describe the workflow an expert uses for this task class.
    Returns a list of steps: [{name, description, input, output}, ...]
    """
    system = (
        "You are an expert in AI agent design. "
        "Respond only with valid JSON — no markdown, no explanation."
    )
    user = f"""
Task class: "{task_class}"

Describe the step-by-step workflow an expert human (or agent) follows to do this well.
Return a JSON array of steps. Each step must have:
  - "name": short step name (string)
  - "description": what happens in this step (string)
  - "input": what this step takes as input (string)
  - "output": what this step produces (string)

Be specific. Aim for 5–8 steps that reflect how real experts work.
"""
    raw = _chat(system, user, temperature=0.5)
    return json.loads(raw)


def discover_tools(task_class: str, workflow: list[dict]) -> list[dict]:
    """
    Given the workflow, determine what tools the agent needs.
    Returns: [{name, description, why_needed, implementation_hint}, ...]
    """
    system = (
        "You are an expert in AI agent design. "
        "Respond only with valid JSON — no markdown, no explanation."
    )
    workflow_text = json.dumps(workflow, indent=2)
    user = f"""
Task class: "{task_class}"

Workflow:
{workflow_text}

What tools does an agent need to execute this workflow?
Return a JSON array of tools. Each tool must have:
  - "name": tool identifier, snake_case (string)
  - "description": what it does (string)
  - "why_needed": which workflow step(s) it supports (string)
  - "implementation_hint": how to implement it in Python (e.g. "use requests + BeautifulSoup", "use OpenAI API", "pure Python string ops") (string)

Only include tools that are genuinely necessary. Avoid bloat.
"""
    raw = _chat(system, user, temperature=0.5)
    return json.loads(raw)


def discover_rubric(task_class: str) -> list[dict]:
    """
    Generate a self-evaluation rubric for this task class.
    Returns: [{criterion, description, weight, scoring_guide}, ...]
    """
    system = (
        "You are an expert evaluator of AI-generated outputs. "
        "Respond only with valid JSON — no markdown, no explanation."
    )
    user = f"""
Task class: "{task_class}"

Design a rubric to evaluate the quality of outputs. 
IMPORTANT: One criterion MUST be "Source Grounding" which measures 
whether claims are backed by real cited sources. Weight it at least 0.25.
Return a JSON array of criteria. Each criterion must have:
  - "criterion": short name (string)
  - "description": what it measures (string)
  - "weight": relative importance, float, all weights must sum to 1.0 (number)
  - "scoring_guide": how to score 1–5 for this criterion (string)

Aim for 4–6 criteria that capture what truly matters for quality.
"""
    raw = _chat(system, user, temperature=0.5)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    return json.loads(raw)


def generate_sample_task(task_class: str) -> str:
    """
    Generate a concrete sample task the stem agent can use for self-testing.
    """
    system = "You are a task designer for AI agents."
    user = f"""
Task class: "{task_class}"

Generate ONE specific, concrete sample task that is:
- Representative of this task class
- Non-trivial but solvable in a few minutes
- Has a clearly evaluable output

Return just the task description as a plain string. No JSON, no formatting.
"""
    return _chat(system, user, temperature=0.8)


def diagnose_weakness(
    task_class: str,
    workflow: list[dict],
    rubric: list[dict],
    scores: dict,
    output_sample: str,
) -> dict:
    """
    Given scores from a trial run, ask the LLM what went wrong and how to patch.
    Returns: {weakness_summary, workflow_patches, tool_additions}
    """
    system = (
        "You are an expert in AI agent design and improvement. "
        "Respond only with valid JSON — no markdown, no explanation."
    )
    scores_text = json.dumps(scores, indent=2)
    workflow_text = json.dumps(workflow, indent=2)
    rubric_text = json.dumps(rubric, indent=2)

    user = f"""
Task class: "{task_class}"

Current workflow:
{workflow_text}

Evaluation rubric:
{rubric_text}

Trial run scores (1–5 per criterion):
{scores_text}

Sample of the output produced:
\"\"\"
{output_sample[:1500]}
\"\"\"

Diagnose what is weak and suggest concrete improvements.
Return a JSON object with:
  - "weakness_summary": what is most wrong (string)
  - "workflow_patches": list of {{step_name, change_description}} to apply (array)
  - "tool_additions": list of new tools needed, same format as before (array, can be empty)
"""
    raw = _chat(system, user, temperature=0.6)
    return json.loads(raw)
