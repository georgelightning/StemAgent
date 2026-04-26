"""
core.py

The StemAgent — metamorphosis modeled as an explicit Finite State Machine.

States:
  DORMANT        → agent exists but has not started growing
  INTROSPECTING  → discovering workflow, tools, and rubric via LLM
  EXECUTING      → running a trial on a sample task
  EVALUATING     → scoring the trial output against the rubric
  PATCHING       → diagnosing weaknesses and updating workflow/tools
  CRYSTALLIZED   → agent has grown enough, state saved to snapshot

Transitions:
  DORMANT       → INTROSPECTING   (always, on start)
  INTROSPECTING → EXECUTING       (when workflow + tools + rubric are ready)
  EXECUTING     → EVALUATING      (when trial output is produced)
  EVALUATING    → CRYSTALLIZED    (when score >= threshold OR max iterations hit)
  EVALUATING    → PATCHING        (when score < threshold AND iterations remain)
  PATCHING      → EXECUTING       (after patches applied, run trial again)
"""

import json
from enum import Enum
from stem import introspect, snapshot
from stem.evaluate import score_output, format_score_report, PASSING_THRESHOLD

MAX_ITERATIONS = 4


class MetamorphosisState(Enum):
    DORMANT       = "dormant"
    INTROSPECTING = "introspecting"
    EXECUTING     = "executing"
    EVALUATING    = "evaluating"
    PATCHING      = "patching"
    CRYSTALLIZED  = "crystallized"


class StemAgent:
    def __init__(self, task_class: str):
        self.task_class = task_class
        self.workflow: list[dict] = []
        self.tools: list[dict] = []
        self.rubric: list[dict] = []
        self.iteration_log: list[dict] = []

        # FSM state
        self.state = MetamorphosisState.DORMANT
        self._iteration = 0
        self._sample_task = ""
        self._trial_output = ""
        self._eval_result: dict = {}

    def metamorphose(self, force: bool = False) -> dict:
        """
        Run the metamorphosis FSM until CRYSTALLIZED.
        If a snapshot exists and force=False, load and return it immediately.
        """
        if not force:
            existing = snapshot.load_latest(label=self._snapshot_label())
            if existing:
                print(f"\n Found existing snapshot. Skipping metamorphosis.")
                print(f"   Workflow steps: {len(existing['workflow'])}")
                print(f"   Tools: {[t['name'] for t in existing['tools']]}")
                self._load_state(existing)
                self.state = MetamorphosisState.CRYSTALLIZED
                return existing

        print(f"\n STEM AGENT — Metamorphosis for: '{self.task_class}'")
        print("=" * 60)
        print(f"   Initial state: {self.state.value.upper()}")


        while self.state != MetamorphosisState.CRYSTALLIZED:
            self.state = self._transition(self.state)

        return self._crystallize()

    def _transition(self, state: MetamorphosisState) -> MetamorphosisState:

        if state == MetamorphosisState.DORMANT:
            return self._from_dormant()
        elif state == MetamorphosisState.INTROSPECTING:
            return self._from_introspecting()
        elif state == MetamorphosisState.EXECUTING:
            return self._from_executing()
        elif state == MetamorphosisState.EVALUATING:
            return self._from_evaluating()
        elif state == MetamorphosisState.PATCHING:
            return self._from_patching()
        else:
            raise ValueError(f"Unexpected state: {state}")

    def _from_dormant(self) -> MetamorphosisState:
        """DORMANT → INTROSPECTING: always transitions, generates sample task."""
        print(f"\n[{MetamorphosisState.DORMANT.value.upper()}] Waking up...")
        self._sample_task = introspect.generate_sample_task(self.task_class)
        print(f"   Sample task: {self._sample_task[:100]}...")
        print(f"   → Transitioning to: INTROSPECTING")
        return MetamorphosisState.INTROSPECTING

    def _from_introspecting(self) -> MetamorphosisState:
        """INTROSPECTING → EXECUTING: discover workflow, tools, rubric."""
        print(f"\n[{MetamorphosisState.INTROSPECTING.value.upper()}]")

        print("   Discovering workflow...")
        self.workflow = introspect.discover_workflow(self.task_class)
        print(f"   → {len(self.workflow)} steps: {[s['name'] for s in self.workflow]}")

        print("   Discovering tools...")
        self.tools = introspect.discover_tools(self.task_class, self.workflow)
        print(f"   → {len(self.tools)} tools: {[t['name'] for t in self.tools]}")

        print("   Generating rubric...")
        self.rubric = introspect.discover_rubric(self.task_class)
        print(f"   → {len(self.rubric)} criteria: {[r['criterion'] for r in self.rubric]}")

        print(f"   → Transitioning to: EXECUTING")
        return MetamorphosisState.EXECUTING

    def _from_executing(self) -> MetamorphosisState:
        """EXECUTING → EVALUATING: run trial on sample task."""
        self._iteration += 1
        print(f"\n[{MetamorphosisState.EXECUTING.value.upper()}] Iteration {self._iteration}/{MAX_ITERATIONS}")

        self._trial_output = self._run_trial(self._sample_task)
        print(f"   Trial complete ({len(self._trial_output)} chars produced)")
        print(f"   → Transitioning to: EVALUATING")
        return MetamorphosisState.EVALUATING

    def _from_evaluating(self) -> MetamorphosisState:
        """
        EVALUATING → CRYSTALLIZED  if score >= threshold OR max iterations hit
        EVALUATING → PATCHING      if score < threshold AND iterations remain
        """
        print(f"\n[{MetamorphosisState.EVALUATING.value.upper()}]")

        self._eval_result = score_output(self._sample_task, self._trial_output, self.rubric)
        print(format_score_report(self._eval_result, self.rubric))

        self.iteration_log.append({
            "iteration": self._iteration,
            "score": self._eval_result["weighted_total"],
            "passed": self._eval_result["passed"],
            "scores": self._eval_result["scores"],
            "state": MetamorphosisState.EVALUATING.value,
        })

        if self._eval_result["passed"]:
            print(f"    Score {self._eval_result['weighted_total']} >= threshold {PASSING_THRESHOLD}")
            print(f"   → Transitioning to: CRYSTALLIZED")
            return MetamorphosisState.CRYSTALLIZED

        if self._iteration >= MAX_ITERATIONS:
            print(f"   Max iterations ({MAX_ITERATIONS}) reached without passing.")
            print(f"   → Transitioning to: CRYSTALLIZED")
            return MetamorphosisState.CRYSTALLIZED

        print(f"   Score {self._eval_result['weighted_total']} < threshold {PASSING_THRESHOLD}")
        print(f"   → Transitioning to: PATCHING")
        return MetamorphosisState.PATCHING

    def _from_patching(self) -> MetamorphosisState:
        """PATCHING → EXECUTING: diagnose weaknesses, apply patches, retry."""
        print(f"\n[{MetamorphosisState.PATCHING.value.upper()}]")

        patch = introspect.diagnose_weakness(
            self.task_class,
            self.workflow,
            self.rubric,
            self._eval_result["scores"],
            self._trial_output,
        )
        print(f"   Weakness: {patch['weakness_summary']}")
        self._apply_patches(patch)

        print(f"   → Transitioning to: EXECUTING")
        return MetamorphosisState.EXECUTING


    def _run_trial(self, task: str) -> str:

        from stem.tools import web_search, summarize, synthesize, format_report, CitationTracker
        from openai import OpenAI

        llm = OpenAI()
        citations = CitationTracker()
        summaries = []
        synthesis = ""

        topic_resp = llm.chat.completions.create(
            model="gpt-4o",
            max_tokens=50,
            messages=[{
                "role": "user",
                "content": f"Extract the core research topic from this in 5 words or fewer: {task}"
            }],
        )
        topic = topic_resp.choices[0].message.content.strip()

        for step in self.workflow:
            step_name = step["name"].lower()

            if any(k in step_name for k in ["search", "query", "gather", "find", "collect", "literature", "review"]):
                results = web_search(topic, max_results=3)
                citations.add_from_results(results)
                for r in results:
                    summary = summarize(r["content"], context=topic)
                    summaries.append(summary)

            elif any(k in step_name for k in ["synthesize", "analyze", "integrate", "combine", "interpret"]):
                if summaries:
                    synthesis = synthesize(summaries, topic)

            elif any(k in step_name for k in ["report", "write", "format", "present", "disseminate"]):
                if summaries:
                    return format_report(
                        synthesis if synthesis else "\n".join(summaries),
                        topic,
                        citations.all(),
                    )

        if summaries:
            return synthesize(summaries, topic)
        return f"Could not complete research on: {task}"

    def _apply_patches(self, patch: dict):
        for p in patch.get("workflow_patches", []):
            step_name = p.get("step_name", "")
            change = p.get("change_description", "")
            for step in self.workflow:
                if step["name"].lower() == step_name.lower():
                    step["description"] += f" [PATCHED: {change}]"
                    print(f"   Patched step '{step_name}': {change[:80]}")
                    break

        for nt in patch.get("tool_additions", []):
            if not any(t["name"] == nt["name"] for t in self.tools):
                self.tools.append(nt)
                print(f"   Added tool: {nt['name']}")


    def _crystallize(self) -> dict:
        state = {
            "task_class": self.task_class,
            "workflow": self.workflow,
            "tools": self.tools,
            "rubric": self.rubric,
            "iteration_log": self.iteration_log,
            "final_score": self.iteration_log[-1]["score"] if self.iteration_log else None,
            "final_state": MetamorphosisState.CRYSTALLIZED.value,
        }
        filepath = snapshot.save(state, label=self._snapshot_label())
        print(f"\nCrystallized! Agent saved to: {filepath}")
        return state

    def _load_state(self, state: dict):
        self.workflow = state.get("workflow", [])
        self.tools = state.get("tools", [])
        self.rubric = state.get("rubric", [])
        self.iteration_log = state.get("iteration_log", [])

    def _snapshot_label(self) -> str:
        return self.task_class.lower().replace(" ", "_")