"""
specialized/agent.py

The ResearchAgent — what the StemAgent becomes after metamorphosis.

Loaded from a crystallized snapshot, it executes research tasks using
the workflow and tools it grew into. This is the agent users actually interact with.
"""

from stem import snapshot
from stem.tools import (
    web_search,
    summarize,
    extract_claims,
    synthesize,
    format_report,
    CitationTracker,
)
from stem.evaluate import score_output, format_score_report
from openai import OpenAI

MODEL = "gpt-4o"



class ResearchAgent:
    def __init__(self, state: dict):
        self.task_class = state["task_class"]
        self.workflow = state["workflow"]
        self.tools = state["tools"]
        self.rubric = state["rubric"]

    @classmethod
    def from_snapshot(cls, label: str = "deep_research") -> "ResearchAgent":
        """Load the most recent crystallized agent for a task class."""
        state = snapshot.load_latest(label=label)
        if not state:
            raise FileNotFoundError(
                f"No snapshot found for '{label}'. Run metamorphosis first."
            )
        return cls(state)

    @classmethod
    def from_state(cls, state: dict) -> "ResearchAgent":
        return cls(state)


    def research(self, task: str, verbose: bool = True) -> dict:
        """
        Execute a research task using the grown workflow.

        Returns:
          {
            "task": str,
            "report": str,
            "citations": list[dict],
            "claims": list[str],
            "eval": dict (optional self-evaluation),
          }
        """
        if verbose:
            print(f"\n ResearchAgent executing: {task[:80]}...")

        citations = CitationTracker()
        summaries = []
        claims = []
        synthesis = ""
        report = ""


        topic = self._extract_topic(task)
        if verbose:
            print(f"   Topic identified: {topic}")


        for step in self.workflow:
            step_name = step["name"]
            step_desc = step["description"].lower()


            if any(k in step_desc for k in ["search", "query", "gather", "find", "collect", "identify"]):
                queries = self._generate_queries(task, topic, n=3)
                for q in queries:
                    results = web_search(q, max_results=4)
                    citations.add_from_results(results)
                    for r in results:
                        if r["content"]:
                            summary = summarize(r["content"], context=topic)
                            summaries.append(summary)
                            claims += extract_claims(r["content"])


            elif any(k in step_desc for k in ["synthesize", "analyze", "integrate", "combine", "cross"]):
                if summaries:
                    synthesis = synthesize(summaries[:8], topic)  # cap to avoid token overflow


            elif any(k in step_desc for k in ["evaluat", "verif", "assess", "check", "review"]):
                if synthesis:
                    synthesis = self._verify_synthesis(synthesis, task)


            elif any(k in step_desc for k in ["report", "write", "format", "present", "output", "draft"]):
                if synthesis:
                    report = format_report(synthesis, topic, citations.all())

        if not report:
            if synthesis:
                report = format_report(synthesis, topic, citations.all())
            elif summaries:
                synthesis = synthesize(summaries, topic)
                report = format_report(synthesis, topic, citations.all())
            else:
                report = f"Research on '{task}' could not be completed — no sources found."


        eval_result = score_output(task, report, self.rubric)
        if verbose:
            print(f"\n{format_score_report(eval_result, self.rubric)}")

        return {
            "task": task,
            "report": report,
            "citations": citations.all(),
            "claims": list(set(claims))[:20],
            "eval": eval_result,
        }

    def _extract_topic(self, task: str) -> str:
        client = OpenAI()
        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=30,
            messages=[{
                "role": "user",
                "content": f"Extract the core research topic from this task in 6 words or fewer:\n{task}"
            }],
        )
        return resp.choices[0].message.content.strip()

    def _generate_queries(self, task: str, topic: str, n: int = 3) -> list[str]:
        """Generate diverse search queries for a research task."""
        client = OpenAI()
        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=200,
            messages=[
                {
                    "role": "system",
                    "content": "You generate search queries. Return one query per line, no numbering, no bullets.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Task: {task}\nTopic: {topic}\n\n"
                        f"Generate {n} different search queries that together would give comprehensive coverage. "
                        "Vary the angle: current state, recent developments, key challenges, expert opinions."
                    ),
                },
            ],
        )
        lines = resp.choices[0].message.content.strip().splitlines()
        return [l.strip() for l in lines if l.strip()][:n]

    def _verify_synthesis(self, synthesis: str, task: str) -> str:
        """Ask the LLM to check the synthesis for gaps or unsupported claims."""
        client = OpenAI()
        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=800,
            messages=[
                {
                    "role": "system",
                    "content": "You are a research editor. Improve accuracy and flag unsupported claims.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Original task: {task}\n\n"
                        f"Synthesis to verify:\n{synthesis}\n\n"
                        "Improve this synthesis: remove unsupported claims, add caveats where needed, "
                        "ensure it directly addresses the task. Return the improved version only."
                    ),
                },
            ],
        )
        return resp.choices[0].message.content.strip()
