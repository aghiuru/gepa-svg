# gepa-svg

Optimises SVG-generation prompts using [GEPA](https://github.com/gepa-ai/gepa) and [DSPy](https://dspy.ai).

Given a description, it evolves a text prompt that makes an LLM draw the best possible SVG, scored by a vision model.

## Setup

```bash
poetry install
echo "OPENAI_API_KEY=sk-..." > .env  # add your OPENAI_API_KEY
```

## Run

```bash
poetry run python run.py "a cat juggling fish"
poetry run python run.py "a pelican riding a bicycle" --max-calls 50
# or
poetry run optimise "a cat juggling fish"
# or
poetry run python -m gepa_svg "a cat juggling fish"
```

Each run creates `output/<timestamp>/` containing:
- `<id>.svg` — generated SVG
- `<id>.png` — rasterised image
- `<id>.json` — prompt, score, reason
- `summary.md` — full run report

## Config

| Env var | Default | Description |
|---------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key |
| `GENERATION_MODEL` | `gpt-4o` | Model used to generate SVG |
| `SCORING_MODEL` | `gpt-4o` | Vision model used to score each image |
| `REFLECTION_MODEL` | `o3` | Model used to reflect and improve the prompt |

GEPA parameters (`max_metric_calls`, `n_evals_per_candidate`, etc.) are in `OptimiseConfig` in `src/gepa_svg/prompts.py`.
