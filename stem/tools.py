"""
tools.py

Tool registry for the stem agent.
Tools are implemented here; the stem agent discovers *which* ones it needs
via introspect.py, then pulls them from this registry by name.

Available tools:
  - web_search       : search the web via DuckDuckGo (no API key required)
                       falls back to Tavily if TAVILY_API_KEY is set
  - web_scrape       : fetch and clean a webpage's text
  - summarize        : LLM-based summarization of long text
  - extract_claims   : pull key factual claims from text
  - synthesize       : combine multiple summaries into a coherent narrative
  - format_report    : structure findings into a final report
  - citation_tracker : track sources used during research
"""

import os
import requests
from openai import OpenAI

MODEL = "gpt-4o"

def web_search(query: str, max_results: int = 5) -> list[dict]:
    """
    Search the web. Uses DuckDuckGo by default (no API key required).
    If TAVILY_API_KEY is set in environment, uses Tavily instead.
    Returns list of {title, url, content} dicts.
    """
    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        return _search_tavily(query, max_results, tavily_key)
    return _search_duckduckgo(query, max_results)


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    """Search using DuckDuckGo — free, no API key required."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "content": r.get("body", ""),
            }
            for r in results
        ]
    except Exception as e:
        print(f"  [web_search] DuckDuckGo error: {e}")
        return []


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict]:
    """Search using Tavily API."""
    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "advanced",
                "include_raw_content": False,
            },
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", ""),
            }
            for r in data.get("results", [])
        ]
    except Exception as e:
        print(f"  [web_search] Tavily error: {e}, falling back to DuckDuckGo")
        return _search_duckduckgo(query, max_results)


def web_scrape(url: str, max_chars: int = 4000) -> str:
    """Fetch a URL and return clean text (strips HTML tags)."""
    try:
        import re
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception as e:
        return f"[scrape error: {e}]"


def _llm(system: str, user: str, max_tokens: int = 1000) -> str:
    client = OpenAI()
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content.strip()


def summarize(text: str, context: str = "") -> str:
    """Summarize a block of text, optionally with research context."""
    ctx = f"Research context: {context}\n\n" if context else ""
    return _llm(
        "You are a precise research summarizer. Extract key facts, data, and insights.",
        f"{ctx}Summarize the following text concisely:\n\n{text[:3000]}",
        max_tokens=500,
    )


def extract_claims(text: str) -> list[str]:
    """Extract key factual claims from text as a list."""
    raw = _llm(
        "You extract factual claims. Return one claim per line, no bullets, no numbering.",
        f"Extract the key factual claims from this text:\n\n{text[:3000]}",
        max_tokens=400,
    )
    return [line.strip() for line in raw.splitlines() if line.strip()]


def synthesize(summaries: list[str], topic: str) -> str:
    """Combine multiple summaries into a coherent narrative."""
    joined = "\n\n---\n\n".join(summaries)
    return _llm(
        "You are a research synthesizer. Combine sources into a coherent, well-structured analysis.",
        f"Topic: {topic}\n\nSources to synthesize:\n\n{joined[:4000]}",
        max_tokens=800,
    )


def format_report(synthesis: str, topic: str, citations: list[dict]) -> str:
    """Format the final research report with citations."""
    cites = "\n".join(
        f"[{i+1}] {c['title']} — {c['url']}" for i, c in enumerate(citations)
    )
    return _llm(
        "You are a professional research report writer. "
        "Produce clear, structured reports with sections and inline citation numbers like [1].",
        f"Topic: {topic}\n\n"
        f"Research synthesis:\n{synthesis}\n\n"
        f"Available citations:\n{cites}\n\n"
        "Write a well-structured research report with: Executive Summary, Key Findings, "
        "Analysis, and References sections. Use inline citation numbers.",
        max_tokens=1200,
    )


# ---------------------------------------------------------------------------
# Citation tracker
# ---------------------------------------------------------------------------

class CitationTracker:
    def __init__(self):
        self.sources: list[dict] = []

    def add(self, title: str, url: str):
        if not any(s["url"] == url for s in self.sources):
            self.sources.append({"title": title, "url": url})

    def add_from_results(self, results: list[dict]):
        for r in results:
            self.add(r.get("title", "Untitled"), r.get("url", ""))

    def all(self) -> list[dict]:
        return self.sources


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "web_search": web_search,
    "web_scrape": web_scrape,
    "summarize": summarize,
    "extract_claims": extract_claims,
    "synthesize": synthesize,
    "format_report": format_report,
}


def get_tool(name: str):
    """Retrieve a tool by name. Returns None if not found."""
    return TOOL_REGISTRY.get(name)


def available_tools() -> list[str]:
    return list(TOOL_REGISTRY.keys())