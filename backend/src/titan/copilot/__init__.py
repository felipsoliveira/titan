"""The copilot: a language model that acts on the open structure through typed tools.

See `agent.py` for the loop and `tools.py` for what it can do. The scientific
backend does not depend on any provider; `llm.py` is the whole of that seam.
"""

from titan.copilot.agent import Copilot, TurnResult
from titan.copilot.llm import LLMError, make_provider
from titan.copilot.memory import Memory
from titan.copilot.tools import Context, TrajectorySource

__all__ = ["Context", "Copilot", "LLMError", "Memory", "TrajectorySource", "TurnResult", "make_provider"]
