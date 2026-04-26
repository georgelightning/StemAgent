"""
main.py — Stem Agent entry point

Usage:
  python main.py metamorphose          # Run metamorphosis, grow the agent
  python main.py research "your task"  # Run the grown agent on a task
  python main.py benchmark             # Run full before/after benchmark
  python main.py demo                  # Metamorphose + run one demo task
"""

import sys
from stem.core import StemAgent
from specialized.agent import ResearchAgent
from dotenv import load_dotenv

load_dotenv()

TASK_CLASS = "Deep Research"
SNAPSHOT_LABEL = "deep_research"


def cmd_metamorphose(force: bool = False):
    """Grow the stem agent into a specialized research agent."""
    stem = StemAgent(TASK_CLASS)
    state = stem.metamorphose(force=force)
    agent = ResearchAgent.from_state(state)
    print(f"\n Agent ready. Final score: {state.get('final_score', 'N/A')}")
    print(f"   Workflow: {[s['name'] for s in agent.workflow]}")
    print(f"   Tools: {[t['name'] for t in agent.tools]}")
    return agent


def cmd_research(task: str):
    """Run the grown agent on a specific research task."""
    agent = ResearchAgent.from_snapshot(label=SNAPSHOT_LABEL)
    result = agent.research(task, verbose=True)
    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)
    print(result["report"])
    print(f"\nCitations ({len(result['citations'])}):")
    for i, c in enumerate(result["citations"]):
        print(f"  [{i+1}] {c['title']} — {c['url']}")
    return result


def cmd_benchmark():
    """Run the full before/after benchmark."""
    from benchmarks.score import run_benchmark
    agent = ResearchAgent.from_snapshot(label=SNAPSHOT_LABEL)
    run_benchmark(agent)


def cmd_demo():
    """Run metamorphosis then demonstrate on one task."""
    state = StemAgent(TASK_CLASS).metamorphose()
    agent = ResearchAgent.from_state(state)
    demo_task = (
        "What are the current limitations of large language models "
        "and what research directions are most promising for overcoming them?"
    )
    print(f"\n Demo task: {demo_task}")
    result = agent.research(demo_task, verbose=True)
    print("\n" + "=" * 70)
    print(result["report"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "metamorphose":
        force = "--force" in sys.argv
        cmd_metamorphose(force=force)

    elif command == "research":
        if len(sys.argv) < 3:
            print("Usage: python main.py research \"your research task here\"")
            sys.exit(1)
        task = " ".join(sys.argv[2:])
        cmd_research(task)

    elif command == "benchmark":
        cmd_benchmark()

    elif command == "demo":
        cmd_demo()
    elif command == "gpqa":
        from benchmarks.gpqa_eval import run_gpqa_eval

        agent = ResearchAgent.from_snapshot(label=SNAPSHOT_LABEL)
        run_gpqa_eval(agent)

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)
