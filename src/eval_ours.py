import json
import re
import sys
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))

from gpt_request import request_gemini_with_video
from utils import extract_answer_from_response


# ---------------------------------------------------------------------------
# Hardcoded criteria metadata
# Used only for parsing and reporting — the prompt is fully self-contained.
# ---------------------------------------------------------------------------

CRITERIA = [
    {"name": "conceptual_scaffolding",              "title": "Conceptual Scaffolding and Narrative Flow",  "max_score": 20},
    {"name": "visual_data_representation",          "title": "Visual Representation of Abstract Data",     "max_score": 20},
    {"name": "animation_pacing_and_synchronization","title": "Animation Pacing and Synchronization",       "max_score": 15},
    {"name": "effective_use_of_visual_emphasis",    "title": "Effective Use of Visual Emphasis",           "max_score": 15},
    {"name": "abstraction_without_oversimplification","title": "Accuracy of Abstractions",                 "max_score": 15},
    {"name": "engagement_and_aesthetic_quality",    "title": "Engagement and Aesthetic Quality",           "max_score": 15},
]

MAX_TOTAL_SCORE = sum(c["max_score"] for c in CRITERIA)


# ---------------------------------------------------------------------------
# Single self-contained evaluation prompt
# ---------------------------------------------------------------------------

EVALUATION_PROMPT = """You are an expert evaluator of animated educational and explanatory videos.

You are given an animated video. Watch it carefully and completely before you begin scoring.

Score the video on each of the six criteria below. For every criterion:
- Read the definition and the "what to look for" guidance carefully.
- Assign an integer score within the stated range.
- Write 2-3 sentences of feedback that cite specific, concrete observations from the video
  (e.g., a particular visual, a transition, a moment where something worked or failed).
- Do NOT default to maximum scores. Reserve the top of each range for genuinely exceptional execution.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CRITERION 1 — Conceptual Scaffolding and Narrative Flow  (0 – 20 points)

Definition:
  Assesses how effectively the video breaks down its topic into a logical sequence of smaller,
  digestible concepts. Measures the progressive build-up of knowledge from simple analogies or
  motivating examples toward more formal or detailed representations.

What to look for:
  - Does the video open with a high-level "why should I care?" framing before diving into details?
  - Are concepts introduced in a dependency-respecting order (simpler ideas first, complex ones after)?
  - Does the video use explicit roadmaps, previews, or recaps to orient the viewer?
  - Are transitions between sub-topics smooth and well-motivated?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CRITERION 2 — Visual Representation of Abstract Data  (0 – 20 points)

Definition:
  Evaluates the clarity, legibility, and intuitiveness of visual metaphors used for abstract
  mathematical or computational concepts — vectors, matrices, probability distributions, graphs,
  neural network layers, etc. Includes layout, color-coding, and use of space.

What to look for:
  - Are abstract quantities (e.g., high-dimensional vectors, weight matrices) depicted in a way
    that preserves their essential structure without misleading the viewer?
  - Is color-coding applied consistently and meaningfully throughout the video?
  - Are fonts, numbers, and labels legible even in dense or complex diagrams?
  - Is the mapping between visual elements and the concepts they represent made explicit?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CRITERION 3 — Animation Pacing and Synchronization  (0 – 15 points)

Definition:
  Measures how well the timing of animations is synchronized with the narration or text on screen.
  Covers the rate at which elements are introduced, pause durations after complex diagrams, and
  the overall tempo of the video.

What to look for:
  - Do visual elements appear on screen at precisely the moment the narration mentions them?
  - Are there sufficient pauses after complex or information-dense diagrams before the video
    moves on to the next idea?
  - Is the overall pace comfortable — neither so slow it loses attention nor so fast the viewer
    cannot follow?
  - Are animated processes (e.g., iterative algorithms, data flowing through layers) paced to
    remain comprehensible without being tedious?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CRITERION 4 — Effective Use of Visual Emphasis  (0 – 15 points)

Definition:
  Assesses the use of animation techniques — highlights, outlines, color pops, arrows, motion,
  zoom — to guide the viewer's attention to the most important element on screen at any given
  moment, especially within complex diagrams.

What to look for:
  - When a specific token, cell, node, or value is being discussed, is it visually highlighted
    so the viewer's eye is naturally drawn to it?
  - Are arrows or animated paths used to show data flow or causal relationships?
  - Is emphasis applied selectively (i.e., not everything is highlighted at once)?
  - Does the emphasis technique change or escalate at key moments to signal importance?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CRITERION 5 — Accuracy of Abstractions  (0 – 15 points)

Definition:
  Evaluates the balance between simplifying complex topics for intuitive understanding and
  maintaining the conceptual integrity of the underlying subject matter. Includes whether the
  video acknowledges where simplifications are being made.

What to look for:
  - Does the video avoid introducing misconceptions through its analogies or visual shortcuts?
  - When a low-dimensional stand-in is used for a high-dimensional concept, does the video
    acknowledge the simplification explicitly?
  - Are the core mathematical or logical relationships between concepts preserved in the
    visual abstractions?
  - Do stated examples or demonstrations correctly illustrate the principle being taught?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CRITERION 6 — Engagement and Aesthetic Quality  (0 – 15 points)

Definition:
  Measures the overall aesthetic appeal of the video and its ability to sustain viewer interest
  through visual polish, narrative tone, and use of engaging devices (humor, recurring characters,
  clear and expressive narration, etc.).

What to look for:
  - Is the visual style clean, consistent, and purposeful rather than cluttered or distracting?
  - Does the narration (if present) feel engaging, approachable, and well-paced?
  - Are there storytelling devices (recurring motifs, characters, callbacks) that add charm
    without detracting from the content?
  - Would a viewer who is not already an expert in the topic want to keep watching?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OUTPUT FORMAT — respond with ONLY the JSON object below, nothing else:

{
  "criteria_scores": {
    "conceptual_scaffolding": {
      "score": <integer 0–20>,
      "feedback": "<2-3 sentences citing specific observations>"
    },
    "visual_data_representation": {
      "score": <integer 0–20>,
      "feedback": "<2-3 sentences citing specific observations>"
    },
    "animation_pacing_and_synchronization": {
      "score": <integer 0–15>,
      "feedback": "<2-3 sentences citing specific observations>"
    },
    "effective_use_of_visual_emphasis": {
      "score": <integer 0–15>,
      "feedback": "<2-3 sentences citing specific observations>"
    },
    "abstraction_without_oversimplification": {
      "score": <integer 0–15>,
      "feedback": "<2-3 sentences citing specific observations>"
    },
    "engagement_and_aesthetic_quality": {
      "score": <integer 0–15>,
      "feedback": "<2-3 sentences citing specific observations>"
    }
  },
  "total_score": <integer — sum of the six scores above, max 100>,
  "overall_summary": "<3-5 sentence holistic assessment of the video's effectiveness>",
  "strengths": ["<specific strength 1>", "<specific strength 2>"],
  "improvements": ["<actionable improvement 1>", "<actionable improvement 2>"]
}
"""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CriterionScore:
    name: str
    title: str
    score: float
    max_score: float
    feedback: str

    @property
    def normalized(self) -> float:
        return (self.score / self.max_score * 100) if self.max_score else 0.0


@dataclass
class EvaluationResult:
    criterion_scores: List[CriterionScore]
    total_score: float
    overall_summary: str
    strengths: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    error: str = ""

    @property
    def score_pct(self) -> float:
        return (self.total_score / MAX_TOTAL_SCORE * 100) if MAX_TOTAL_SCORE else 0.0


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class VideoEvaluator:
    def __init__(self, request_gemini_function):
        self._request = request_gemini_function

    def evaluate_video(self, video_path: str, log_id: str = None) -> EvaluationResult:
        try:
            response = self._request(
                prompt=EVALUATION_PROMPT,
                video_path=video_path,
                log_id=log_id,
                max_tokens=8000,
                max_retries=3,
            )
            return self._parse_response(response)
        except Exception as e:
            print(f"[eval_ours] Error: {e}")
            return self._error_result(str(e))

    @staticmethod
    def _repair_json(text: str) -> str:
        """Escape literal newlines/carriage-returns inside JSON string values.

        Models occasionally emit unescaped newlines within string fields, which
        makes the output invalid JSON even though it is visually correct.
        """
        result = []
        in_string = False
        escape_next = False
        for ch in text:
            if escape_next:
                result.append(ch)
                escape_next = False
            elif ch == "\\":
                result.append(ch)
                escape_next = True
            elif ch == '"':
                result.append(ch)
                in_string = not in_string
            elif in_string and ch == "\n":
                result.append("\\n")
            elif in_string and ch == "\r":
                pass  # drop bare carriage returns
            else:
                result.append(ch)
        return "".join(result)

    def _parse_response(self, response) -> EvaluationResult:
        try:
            content = extract_answer_from_response(response)
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if not json_match:
                return self._error_result("No JSON object found in VLM response.")
            json_str = json_match.group(0)
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                data = json.loads(self._repair_json(json_str))
            return self._build_result(data)
        except Exception as e:
            print(f"[eval_ours] Parse error: {e}")
            return self._error_result(str(e))

    def _build_result(self, data: Dict) -> EvaluationResult:
        raw_scores: Dict = data.get("criteria_scores", {})
        criterion_scores = []

        for c in CRITERIA:
            raw = raw_scores.get(c["name"], {})
            score = float(raw.get("score", 0))
            score = max(0.0, min(score, float(c["max_score"])))
            criterion_scores.append(
                CriterionScore(
                    name=c["name"],
                    title=c["title"],
                    score=score,
                    max_score=float(c["max_score"]),
                    feedback=raw.get("feedback", "No feedback provided."),
                )
            )

        total = float(data.get("total_score", sum(cs.score for cs in criterion_scores)))

        return EvaluationResult(
            criterion_scores=criterion_scores,
            total_score=round(total, 2),
            overall_summary=data.get("overall_summary", ""),
            strengths=data.get("strengths", []),
            improvements=data.get("improvements", []),
        )

    def _error_result(self, msg: str) -> EvaluationResult:
        return EvaluationResult(
            criterion_scores=[
                CriterionScore(name=c["name"], title=c["title"], score=0.0,
                               max_score=float(c["max_score"]), feedback="Evaluation failed.")
                for c in CRITERIA
            ],
            total_score=0.0,
            overall_summary="",
            error=msg,
        )

    def generate_report(self, result: EvaluationResult, output_path: str = None) -> str:
        sep  = "=" * 64
        thin = "-" * 64
        lines = [
            sep,
            "  EVALUATION REPORT",
            f"  Score : {result.total_score:.1f} / {MAX_TOTAL_SCORE}  ({result.score_pct:.1f}%)",
            sep,
            "",
            "CRITERION BREAKDOWN",
            thin,
        ]

        for cs in result.criterion_scores:
            filled = int(cs.normalized / 5)
            bar = "█" * filled + "░" * (20 - filled)
            lines.append(f"\n  {cs.title}")
            lines.append(f"  {bar}  {cs.score:.0f} / {cs.max_score:.0f}  ({cs.normalized:.1f}%)")
            lines.append(f"  {cs.feedback}")

        lines += ["", thin]

        if result.overall_summary:
            lines += ["", "OVERALL SUMMARY", thin, result.overall_summary]

        if result.strengths:
            lines += ["", "STRENGTHS"]
            lines += [f"  • {s}" for s in result.strengths]

        if result.improvements:
            lines += ["", "AREAS FOR IMPROVEMENT"]
            lines += [f"  • {i}" for i in result.improvements]

        if result.error:
            lines += ["", f"[ERROR] {result.error}"]

        lines.append(sep)
        report = "\n".join(lines)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
            print(f"Report saved to: {output_path}")

        return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an animated video against six hardcoded quality criteria."
    )
    parser.add_argument("--video_path", required=True,
                        help="Path to the video file to evaluate (MP4 recommended).")
    parser.add_argument("--output", "-o", default="results_code2video.txt",
                        help="Optional path to save the text report.")
    parser.add_argument("--output_json", default="results.json",
                        help="Optional path to save the evaluation result as JSON.")
    parser.add_argument("--log-id", default="1",
                        help="Optional log ID for API call tracking.")
    args = parser.parse_args()

    evaluator = VideoEvaluator(request_gemini_with_video)

    print(f"Evaluating : {args.video_path}")
    print(f"Criteria   : {len(CRITERIA)}  |  Max score: {MAX_TOTAL_SCORE}\n")

    result = evaluator.evaluate_video(video_path=args.video_path, log_id=args.log_id)
    report = evaluator.generate_report(result, output_path=args.output)
    print(report)

    if args.output_json:
        out = {
            "total_score": result.total_score,
            "max_possible_score": MAX_TOTAL_SCORE,
            "score_pct": round(result.score_pct, 2),
            "overall_summary": result.overall_summary,
            "strengths": result.strengths,
            "improvements": result.improvements,
            "criterion_scores": [
                {
                    "name": cs.name,
                    "title": cs.title,
                    "score": cs.score,
                    "max_score": cs.max_score,
                    "normalized_pct": round(cs.normalized, 2),
                    "feedback": cs.feedback,
                }
                for cs in result.criterion_scores
            ],
        }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"JSON result saved to: {out_path}")


if __name__ == "__main__":
    main()
