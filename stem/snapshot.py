"""
snapshot.py

Persist and restore the grown agent's state.
The "crystallized" agent is saved as a JSON snapshot after metamorphosis.
This lets us:
  - Resume without re-running metamorphosis
  - Show a clear before/after artifact
  - Inspect exactly what the agent grew into
"""

import json
import os
from datetime import datetime

SNAPSHOT_DIR = "snapshots"


def save(state: dict, label: str = "agent") -> str:
    """
    Save agent state to a JSON file.
    Returns the filepath.
    """
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{SNAPSHOT_DIR}/{label}_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(state, f, indent=2)
    print(f"  [snapshot] Saved to {filename}")
    return filename


def load(filepath: str) -> dict:
    """Load agent state from a JSON snapshot file."""
    with open(filepath) as f:
        return json.load(f)


def load_latest(label: str = "agent") -> dict | None:
    """Load the most recent snapshot matching a label prefix."""
    if not os.path.exists(SNAPSHOT_DIR):
        return None
    files = sorted(
        [f for f in os.listdir(SNAPSHOT_DIR) if f.startswith(label) and f.endswith(".json")],
        reverse=True,
    )
    if not files:
        return None
    filepath = os.path.join(SNAPSHOT_DIR, files[0])
    print(f"  [snapshot] Loading {filepath}")
    return load(filepath)
