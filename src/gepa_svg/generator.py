"""svg_generator.py — Generate SVG via a dspy.Predict with an evolvable Signature."""

import re
import dspy


class GenerateSVG(dspy.Signature):
    """You are an SVG artist. When given a description, reply with ONLY a valid SVG file \
(no markdown fences, no explanation, no extra text). \
The root <svg> element must have viewBox="0 0 512 512". \
The SVG must be self-contained (no external references)."""

    description: str = dspy.InputField(desc="What to draw")
    svg: str = dspy.OutputField(desc="A complete, valid SVG file starting with <svg")


class SVGGenerator(dspy.Module):
    def __init__(self):
        self.predict = dspy.Predict(GenerateSVG)

    def forward(self, description: str) -> str:
        result = self.predict(description=description)
        svg = result.svg.strip()
        svg = re.sub(r"^```[a-zA-Z]*\n?", "", svg)
        svg = re.sub(r"\n?```$", "", svg)
        return svg
