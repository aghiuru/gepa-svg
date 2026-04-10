"""svg_scorer.py — DSPy module that scores a PNG image against a description."""

import dspy


class ScoreImage(dspy.Signature):
    """Score how well the image matches the given description.

    Criteria:
    - All elements described are clearly present and recognisable
    - Correct composition and relationships between elements
    - Visual quality and clarity

    Return an integer score from 0 to 10 and a one-sentence reason.
    """

    description: str = dspy.InputField(desc="What the image should depict")
    image: dspy.Image = dspy.InputField(desc="The rendered SVG as a PNG image")
    score: int = dspy.OutputField(desc="Integer score 0–10")
    reason: str = dspy.OutputField(desc="One sentence explaining the score")


class SVGScorer(dspy.Module):
    def __init__(self, lm: dspy.LM):
        self.lm = lm
        self.predict = dspy.Predict(ScoreImage)

    def forward(self, description: str, png_path) -> tuple[int, str]:
        image = dspy.Image.from_file(str(png_path))
        with dspy.context(lm=self.lm):
            result = self.predict(description=description, image=image)
        return int(result.score), result.reason
