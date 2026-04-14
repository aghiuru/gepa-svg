"""
lm_setup.py — Configure DSPy language models for each role.
"""

import os
from dotenv import load_dotenv
import dspy

load_dotenv()

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gpt-4o")
REFLECTION_MODEL = os.getenv("REFLECTION_MODEL", "o3")
SCORING_MODEL = os.getenv("SCORING_MODEL", "gpt-4o")


def configure() -> tuple[dspy.LM, dspy.LM, dspy.LM]:
    """Return (generation_lm, scoring_lm, reflection_lm)."""
    generation_lm = dspy.LM(model=GENERATION_MODEL)
    scoring_lm = dspy.LM(model=SCORING_MODEL)
    reflection_lm = dspy.LM(model=REFLECTION_MODEL, temperature=1.0, max_tokens=16000)
    dspy.configure(lm=generation_lm)
    return generation_lm, scoring_lm, reflection_lm
