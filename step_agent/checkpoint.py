"""Pinned service checkpoint for the 14,735-step pipeline."""
import json
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1] / 'models' / 'adapter'

def adapter_path():
    return ADAPTER

def service_checkpoint():
    state = json.loads((ADAPTER.parent / "state.json").read_text())
    if state["step"] != 14735:
        raise ValueError("Expected the round 8 checkpoint at step 14735")
    return ADAPTER, state["step"]

if __name__ == "__main__":
    print(adapter_path())
