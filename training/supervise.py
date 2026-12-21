"""Use the launching process environment for local vLLM credentials."""
import os

def api_env():
    return os.environ.copy()
