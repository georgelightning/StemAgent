"""
benchmarks/score.py

Run the full before/after benchmark:
  - Baseline (single-prompt GPT-4o) vs ResearchAgent (stem-grown)
  - Score both using LLM-as-judge rubric
  - Compute objective metrics (citations, word count, domain diversity, specificity)
  - Print and save a comparison report
"""

import json
import re
from benchmarks.tasks import BENCHMARK_TASKS
from baseline import research_baseline
from specialized.agent import ResearchAgent
from stem.evaluate import score_output


def compute_objective_metrics(report: str, citations: list[dict]) -> dict:
    """
    Compute objective metrics from a report without any LLM judge.
    """
    words = len(report.split())

    unique_domains = set()
    for c in citations:
        url = c.get("url", "")
        try:
            domain = url.split("/")[2]
            unique_domains.add(domain)
        except IndexError:
            pass

    # Count specific numbers, percentages, years in report
    specificity = len(re.findall(r'\b\d+\.?\d*%?\b', report))

    return {
        "citation_count": len(citations),
        "word_count": words,
        "unique_domains": len(unique_domains),
        "specificity_score": specificity,
    }


def run_benchmark(
    agent: ResearchAgent,
    tasks: list[dict] = None,
    output_file: str = "benchmark_results.json",
) -> dict:
    """
    Run baseline and stem agent on all benchmark tasks.
    Returns a results dict with both LLM-judge scores and objective metrics.
    """
    if tasks is None:
        tasks = BENCHMARK_TASKS

    rubric = agent.rubric
    results = []

    print("\n" + "=" * 70)
    print("BENCHMARK: Baseline vs. Stem-Grown ResearchAgent")
    print("=" * 70)

    for t in tasks:
        task_id = t["id"]
        task_text = t["task"]
        difficulty = t.get("difficulty", "?")

        print(f"\n[{task_id}] ({difficulty}) {task_text[:70]}...")
        print("  Running baseline...")
        baseline_result = research_baseline(task_text)
        baseline_eval = score_output(task_text, baseline_result["report"], rubric)
        baseline_metrics = compute_objective_metrics(
            baseline_result["report"],
            baseline_result["citations"],
        )

        # Stem Agent
        print("  Running ResearchAgent...")
        agent_result = agent.research(task_text, verbose=False)
        agent_eval = agent_result["eval"]
        agent_metrics = compute_objective_metrics(
            agent_result["report"],
            agent_result["citations"],
        )

        row = {
            "task_id": task_id,
            "task": task_text,
            "difficulty": difficulty,
            # LLM-as-judge scores
            "baseline_llm_score": baseline_eval["weighted_total"],
            "agent_llm_score": agent_eval["weighted_total"],
            "llm_score_delta": round(agent_eval["weighted_total"] - baseline_eval["weighted_total"], 2),
            # Objective metrics
            "baseline_metrics": baseline_metrics,
            "agent_metrics": agent_metrics,
            # Per-criterion scores
            "baseline_scores": baseline_eval["scores"],
            "agent_scores": agent_eval["scores"],
        }
        results.append(row)

        print(f"  LLM Judge  — Baseline: {baseline_eval['weighted_total']:.2f}/5 | "
              f"Agent: {agent_eval['weighted_total']:.2f}/5 | "
              f"Δ {row['llm_score_delta']:+.2f}")
        print(f"  Citations  — Baseline: {baseline_metrics['citation_count']} | "
              f"Agent: {agent_metrics['citation_count']}")
        print(f"  Words      — Baseline: {baseline_metrics['word_count']} | "
              f"Agent: {agent_metrics['word_count']}")
        print(f"  Domains    — Baseline: {baseline_metrics['unique_domains']} | "
              f"Agent: {agent_metrics['unique_domains']}")


    def avg(key, source):
        return round(sum(r[source][key] for r in results) / len(results), 1)

    summary = {
        "llm_judge": {
            "avg_baseline_score": round(sum(r["baseline_llm_score"] for r in results) / len(results), 2),
            "avg_agent_score": round(sum(r["agent_llm_score"] for r in results) / len(results), 2),
            "avg_delta": round(sum(r["llm_score_delta"] for r in results) / len(results), 2),
            "note": "LLM-as-judge scores. Known limitation: self-leniency bias and rubric may not reward citation grounding."
        },
        "objective_metrics": {
            "avg_baseline_citations": avg("citation_count", "baseline_metrics"),
            "avg_agent_citations": avg("citation_count", "agent_metrics"),
            "avg_baseline_words": avg("word_count", "baseline_metrics"),
            "avg_agent_words": avg("word_count", "agent_metrics"),
            "avg_baseline_domains": avg("unique_domains", "baseline_metrics"),
            "avg_agent_domains": avg("unique_domains", "agent_metrics"),
            "avg_baseline_specificity": avg("specificity_score", "baseline_metrics"),
            "avg_agent_specificity": avg("specificity_score", "agent_metrics"),
        },
        "total_tasks": len(results),
    }

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("\n  LLM-as-Judge (subjective):")
    print(f"    Baseline avg: {summary['llm_judge']['avg_baseline_score']:.2f}/5")
    print(f"    Agent avg:    {summary['llm_judge']['avg_agent_score']:.2f}/5")
    print(f"    Delta:        {summary['llm_judge']['avg_delta']:+.2f}")
    print("\n  Objective Metrics (no judge):")
    om = summary["objective_metrics"]
    print(f"    {'Metric':<25} {'Baseline':>10} {'Agent':>10}")
    print(f"    {'-'*45}")
    print(f"    {'Avg Citations':<25} {om['avg_baseline_citations']:>10.1f} {om['avg_agent_citations']:>10.1f}")
    print(f"    {'Avg Word Count':<25} {om['avg_baseline_words']:>10.1f} {om['avg_agent_words']:>10.1f}")
    print(f"    {'Avg Unique Domains':<25} {om['avg_baseline_domains']:>10.1f} {om['avg_agent_domains']:>10.1f}")
    print(f"    {'Avg Specificity':<25} {om['avg_baseline_specificity']:>10.1f} {om['avg_agent_specificity']:>10.1f}")
    print("=" * 70)

    output = {"summary": summary, "results": results}
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {output_file}")

    return output