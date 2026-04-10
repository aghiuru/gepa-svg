"""
svg_generator.py — Generate SVG by calling the LLM directly (no JSON parsing).
"""

import re
import dspy


SYSTEM_PROMPT = (
    "You are an SVG artist. When given a description, reply with ONLY a valid SVG file "
    "(no markdown fences, no explanation, no extra text). "
    "The root <svg> element must have viewBox=\"0 0 512 512\". "
    "The SVG must be self-contained (no external references)."
)


class SVGGenerator(dspy.Module):
    def __init__(self, lm: dspy.LM):
        self.lm = lm

    def forward(self, description: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": description},
        ]
        response = self.lm(messages=messages)
        # dspy LM returns a list of completion strings
        svg = response[0] if isinstance(response, list) else response
        svg = svg.strip()
        svg = re.sub(r"^```[a-zA-Z]*\n?", "", svg)
        svg = re.sub(r"\n?```$", "", svg)
        return svg
