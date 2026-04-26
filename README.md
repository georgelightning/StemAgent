# Stem Agent — Deep Research

A self-specializing AI agent that grows into a Deep Research agent through its own metamorphosis process, modeled as an explicit Finite State Machine.

## Concept

Instead of hand-building a research agent, the stem agent starts with only the knowledge of its task class ("Deep Research") and figures out everything else on its own — what workflow an expert researcher follows, what tools it needs, what "good research" looks like, and where its own output falls short.

This process runs once. The result is a crystallized specialized agent saved to disk, ready to handle any research question.

## Architecture

### Metamorphosis FSM

```
DORMANT → INTROSPECTING → EXECUTING → EVALUATING → PATCHING → EXECUTING → ... → CRYSTALLIZED
```

| State | What happens |
|---|---|
| DORMANT | Initializes, generates a sample task |
| INTROSPECTING | Discovers workflow, tools, and rubric via LLM |
| EXECUTING | Runs a trial on the sample task |
| EVALUATING | Scores output against self-generated rubric |
| PATCHING | Diagnoses weaknesses, patches workflow, adds tools |
| CRYSTALLIZED | Saves grown state to JSON snapshot |

Transitions: EVALUATING → CRYSTALLIZED if score >= threshold or max iterations hit. EVALUATING → PATCHING otherwise. PATCHING always returns to EXECUTING.

### Project Structure

```
stem-agent/
├── stem/
│   ├── core.py          # StemAgent FSM
│   ├── introspect.py    # LLM calls to discover workflow, tools, rubric
│   ├── tools.py         # Tool implementations (web search, summarize, etc.)
│   ├── evaluate.py      # LLM-as-judge scoring
│   └── snapshot.py      # Save/load crystallized agent state
├── specialized/
│   └── agent.py         # ResearchAgent — execution after metamorphosis
├── benchmarks/
│   ├── tasks.py         # Fixed benchmark questions
│   ├── score.py         # Before/after comparison (LLM judge + objective metrics)
│   └── gpqa_eval.py     # Optional: GPQA Diamond evaluation (see below)
├── baseline.py          # Naive single-prompt baseline
└── main.py              # CLI entry point
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_openai_key_here
TAVILY_API_KEY=your_tavily_key_here   # optional — uses DuckDuckGo if not set
```

Web search uses DuckDuckGo by default (no API key required). If `TAVILY_API_KEY` is set, Tavily is used instead for higher quality results.

## Usage

```bash
# Grow the agent (run once)
python main.py metamorphose

# Force re-run metamorphosis from scratch
python main.py metamorphose --force

# Research a specific question
python main.py research "What are the main challenges in quantum computing today?"

# Run before/after benchmark
python main.py benchmark

# Quick end-to-end demo
python main.py demo
```

## Evaluation

The benchmark compares two approaches on 5 fixed research questions using both LLM-as-judge scores and objective metrics (citation count, word count, unique domains, specificity).

### Optional: GPQA Diamond Evaluation

`benchmarks/gpqa_eval.py` evaluates the agent on GPQA Diamond — an industry-standard benchmark of 198 graduate-level science questions used to evaluate frontier models. This requires:

1. A HuggingFace account and token — sign up at [huggingface.co](https://huggingface.co)
2. Accept dataset terms at [huggingface.co/datasets/Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa)
3. Add to `.env`: `HF_TOKEN=your_token`
4. Install: `pip install datasets`

```bash
python main.py gpqa
```

Note: This evaluation was found to be partially misaligned with the agent's actual capabilities — GPQA tests precise factual recall while the stem agent specializes in open-ended synthesis. The attempt and findings are documented in the write-up.

**Known limitations** documented in the write-up:
- Patches are symbolic — they update workflow descriptions but not execution code
- LLM-as-judge has self-leniency bias — the same model produces and evaluates outputs
- Tool name mismatch — discovered tool names do not map directly to implemented tools

## Extending to Other Task Classes

```python
from stem.core import StemAgent
stem = StemAgent("Quality Assurance")
state = stem.metamorphose()
```

Each task class grows independently and saves its own snapshot.
