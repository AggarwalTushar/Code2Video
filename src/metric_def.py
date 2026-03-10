import json
import re
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gpt_request import request_gemini_with_video
from utils import extract_answer_from_response


METRIC_DISCOVERY_PROMPT = """You are an expert evaluator of animated educational and explanatory videos.

You are given an animated video. Carefully watch it in full before responding.

Your task is:

**Step 1 — Identify the video.**
Determine:
- The genre/type of animated video (e.g., mathematical proof visualization, algorithm step-by-step walkthrough, data-structure animation, conceptual explanation, code execution trace, scientific simulation, etc.)
- The subject domain (e.g., machine learning, data structures, calculus, physics, computer science)
- The apparent target audience and pedagogical goal

**Step 2 — Define evaluation criteria.**
Based on what you observed, define a comprehensive, video-type-specific set of evaluation criteria. These must reflect the actual content, visual style, and pedagogical intent of *this specific video* — not a generic rubric.

For each criterion, consider:
- Is it measurable from the video alone (no external knowledge required)?
- Is it particularly relevant to animated educational videos of this type?
- Does it capture a distinct aspect that other criteria do not?

Typical categories to consider (adapt, add, or remove based on the video):
- Visual clarity and readability (labels, colors, contrast, font legibility)
- Animation pacing and timing (too fast / too slow, transitions, pauses)
- Logical flow and narrative structure (does the video tell a coherent story?)
- Accuracy and correctness of the content shown
- Pedagogical effectiveness (does it build understanding progressively?)
- Element layout and spatial organization (crowding, whitespace, alignment)
- Engagement and attractiveness (visual interest, aesthetic quality)
- Consistency (style, color palette, notation across the video)
- Use of highlights / emphasis (does it guide attention to key moments?)
- Completeness (does it cover the topic thoroughly for its stated scope?)

**Step 3 — Output.**
Respond with a single, valid JSON object following this exact schema:

{
  "video_type": "<concise type label, e.g. 'Algorithm Step-by-Step Animation'>",
  "domain": "<subject domain, e.g. 'Data Structures / CS'>",
  "target_audience": "<e.g. 'undergraduate students'>",
  "pedagogical_goal": "<one sentence describing what the video aims to teach>",
  "evaluation_criteria": [
    {
      "name": "<snake_case_identifier>",
      "title": "<Human-Readable Title>",
      "description": "<Precise definition of what this criterion measures in this video>",
      "why_relevant": "<Why this criterion matters specifically for this type of animated video>",
      "what_to_look_for": "<Concrete observational cues a reviewer should check>",
      "score_range": <max integer score for this criterion, e.g. 20>
    }
  ],
  "max_total_score": <sum of all score_range values>,
  "evaluation_notes": "<Any special instructions or caveats a human or automated evaluator should know when scoring this video>"
}

Include between 5 and 10 criteria. Every criterion must be directly grounded in what you observed in the video.
Do NOT include placeholder or generic criteria that were not motivated by the actual video content.
"""


def discover_metrics(video_path: str, log_id: str = None) -> dict:
    """
    Send a video to the VLM and retrieve a set of evaluation criteria tailored
    to the type of animated video observed.

    Args:
        video_path: Path to the video file (MP4 recommended).
        log_id:     Optional tracking ID passed through to the API.

    Returns:
        dict: Parsed JSON containing video type identification and evaluation criteria.
    """
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    response = request_gemini_with_video(
        prompt=METRIC_DISCOVERY_PROMPT,
        video_path=video_path,
        log_id=log_id,
        max_tokens=8000,
        max_retries=3,
    )

    return _parse_response(response)


def _parse_response(response) -> dict:
    """Extract and parse the JSON object from the VLM response."""
    try:
        content = extract_answer_from_response(response)
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        # Fallback: return raw text wrapped in a dict
        return {"raw_response": content, "parse_error": "No JSON object found in response"}
    except Exception as e:
        return {"parse_error": str(e), "raw_response": str(response)}


def print_metrics_report(metrics: dict) -> None:
    """Pretty-print the discovered metrics to stdout."""
    if "parse_error" in metrics:
        print(f"[ERROR] {metrics['parse_error']}")
        print("Raw response:\n", metrics.get("raw_response", ""))
        return

    sep = "=" * 64
    thin = "-" * 64

    print(f"\n{sep}")
    print(f"  VIDEO TYPE   : {metrics.get('video_type', 'N/A')}")
    print(f"  DOMAIN       : {metrics.get('domain', 'N/A')}")
    print(f"  AUDIENCE     : {metrics.get('target_audience', 'N/A')}")
    print(f"  GOAL         : {metrics.get('pedagogical_goal', 'N/A')}")
    print(f"  MAX SCORE    : {metrics.get('max_total_score', 'N/A')}")
    print(f"{sep}\n")

    criteria = metrics.get("evaluation_criteria", [])
    print(f"EVALUATION CRITERIA  ({len(criteria)} dimensions)")
    print(thin)

    for i, c in enumerate(criteria, 1):
        print(f"\n  [{i}] {c.get('title', c.get('name', '?'))}  (max {c.get('score_range', '?')} pts)")
        print(f"      ID          : {c.get('name', '')}")
        print(f"      Description : {c.get('description', '')}")
        print(f"      Why relevant: {c.get('why_relevant', '')}")
        print(f"      Look for    : {c.get('what_to_look_for', '')}")

    notes = metrics.get("evaluation_notes", "")
    if notes:
        print(f"\n{thin}")
        print(f"  NOTES: {notes}")

    print(f"\n{sep}\n")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze an animated video with a VLM and discover the evaluation "
            "criteria most appropriate for that type of video."
        )
    )
    parser.add_argument(
        "--video_path",
        help="Path to the video file to analyze (MP4 recommended).",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Optional path to save the discovered metrics as a JSON file.",
    )
    parser.add_argument(
        "--log-id",
        default=None,
        help="Optional log ID for API call tracking.",
    )
    args = parser.parse_args()

    print(f"Analyzing: {args.video_path}")
    print("Sending video to VLM for metric discovery...\n")

    metrics = discover_metrics(video_path=args.video_path, log_id=args.log_id)
    print_metrics_report(metrics)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrics saved to: {out_path}")

    return metrics


if __name__ == "__main__":
    main()
