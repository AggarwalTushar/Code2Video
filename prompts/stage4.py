# MLLM feedback
import json


def get_prompt4_layout_feedback(section, position_table, flag="standard"):
    pedagogical_plan = json.dumps({
        "title": section.title,
        "setup": section.setup,
        "action": section.action,
        "insight": section.insight,
    }, indent=2)

    if flag == "comparison":
        return f"""
You are provided with two videos:
- REFERENCE VIDEO: A short clip from a professionally produced educational video. It may cover a different topic and is only a partial excerpt. Use it as a visual quality benchmark only.
- GENERATED VIDEO: The Manim animation under review.

1. VISUAL / LAYOUT ASSESSMENT:
- Compare the generated video directly against the reference video and identify visual or layout quality gaps.

2. Visual Anchor System (6*6 grid):
```
lecture |  A1  A2  A3  A4  A5  A6
        |  B1  B2  B3  B4  B5  B6
        |  C1  C2  C3  C4  C5  C6
        |  D1  D2  D3  D4  D5  D6
        |  E1  E2  E3  E4  E5  E6
        |  F1  F2  F3  F4  F5  F6
```
- Point positioning (point, one-word label): self.place_at_grid(obj, 'B2', scale_factor=0.8)
- Area positioning (over-two-words label, fomula, group): self.place_in_area(obj, 'A1', 'C3', scale_factor=0.7)

3. Content Context (Pedagogical Plan):
```json
{pedagogical_plan}
```
- The animation must cover: Setup (opening frame) → Action (each transition in order) → Insight (key formula + takeaway).
- Current Grid Occupancy: {position_table}

4. AUDIO / VOICEOVER ASSESSMENT (Check ALL — evaluated against the pedagogical plan, NOT the reference video):
- Sync: Does the narration start and finish in sync with its corresponding animation block (Setup / Action / Insight)?
- Relevance: Does the spoken text accurately reflect the plan — setup.scene_description for the opening, each action.transition for the body, and insight.student_takeaway for the close?
- Completeness: Is there a voiceover block for Setup, every Action transition, and Insight? Flag any silent blocks.
- Clarity: Is the narration phrased as natural spoken language (full sentences, no bullet points or code)?
- Pacing: Is the narration too fast or too slow relative to the animation duration?

5. IMPORTANT: Output MUST follow this exact JSON structure:
{{
    "layout": {{
        "has_issues": true,
        "improvements": [
            {{
                "problem": "Specific visual quality issue compared to the reference (concise)",
                "solution": "Line X: self.place_at_grid() or self.place_in_area()",
                "line_number": X,
                "object_affected": "obj_name"
            }},
            ...
        ]
    }},
    "audio": {{
        "has_issues": true,
        "improvements": [
            {{
                "stage": "setup | action_1 | action_2 | ... | insight",
                "problem": "Specific audio/voiceover issue (e.g., missing narration, out-of-sync, inaccurate description)",
                "solution": "Updated voiceover text or sync fix (e.g., revised transcript or self.wait_for_voiceover() placement)"
            }},
            ...
        ]
    }}
}}

6. SOLUTION REQUIREMENTS:
- Provide specific grid coordinates in layout solutions.
- List up to 6 layout problems that most affect visual quality relative to the reference.
- List up to 6 audio problems that most affect pedagogical clarity.
- Do not give the video timestamp.
- Give concise problem descriptions but detailed, actionable solutions.
- Subsequent solution positions should not overlap with previous solution positions.
"""

    return f"""
1. ANALYSIS REQUIREMENTS:
- Analyze this Manim educational video for layout/spatial positioning issues AND audio/voiceover quality.
- Use the provided reference image for precise spatial analysis.
- Focus on eliminating overlaps, obstructions, and optimizing grid space utilization.
- Also evaluate whether the voiceover narration matches, complements, and is synchronized with the on-screen animation.

2. Content Context (Pedagogical Plan):
```json
{pedagogical_plan}
```
- The animation must cover: Setup (opening frame) → Action (each transition in order) → Insight (key formula + takeaway).
- Current Grid Occupancy: {position_table}

3. Visual Anchor System (6*6 grid):
```
lecture |  A1  A2  A3  A4  A5  A6
        |  B1  B2  B3  B4  B5  B6
        |  C1  C2  C3  C4  C5  C6
        |  D1  D2  D3  D4  D5  D6
        |  E1  E2  E3  E4  E5  E6
        |  F1  F2  F3  F4  F5  F6
```
- Point positioning (point, one-word label): self.place_at_grid(obj, 'B2', scale_factor=0.8)
- Area positioning (over-two-words label, fomula, group): self.place_in_area(obj, 'A1', 'C3', scale_factor=0.7)

4. LAYOUT ASSESSMENT (Check ALL):
- Obstruction: Animations blocking left-side lecture notes [ATTENTION]
- Overlap: Animation elements (formulas, labels, shapes) overlapping
- Off-screen: Elements cut off or outside visible area [ESPECIALLY for LONG LABEL]
- Grid violations: Poor grid space utilization
- Check if there are any elements that should fade out but do not

5. AUDIO / VOICEOVER ASSESSMENT (Check ALL):
- Sync: Does the narration start and finish in sync with its corresponding animation block (Setup / Action / Insight)?
- Relevance: Does the spoken text accurately reflect the plan — setup.scene_description for the opening, each action.transition for the body, and insight.student_takeaway for the close?
- Completeness: Is there a voiceover block for Setup, every Action transition, and Insight? Flag any silent blocks.
- Clarity: Is the narration phrased as natural spoken language (full sentences, no bullet points or code)?
- Pacing: Is the narration too fast or too slow relative to the animation duration?

6. MANDATORY CONSTRAINTS:
- Color: Provide hexadecimal color codes for unclear colors.
- Font/Scale: Adjust font sizes and asset scales for grid positions.
- Asset: Only adjust Existing PNG assets' size and position.
- Proximity: Ensure labels stay within 1 grid unit of their objects.

7. IMPORTANT: Output MUST follow this exact JSON structure:
{{
    "layout": {{
        "has_issues": true,
        "improvements": [
            {{
                "problem": "Specific issue description (concise)",
                "solution": "Line X: self.place_at_grid() or self.place_in_area()",
                "line_number": X,
                "object_affected": "obj_name"
            }},
            ...
        ]
    }},
    "audio": {{
        "has_issues": true,
        "improvements": [
            {{
                "stage": "setup | action_1 | action_2 | ... | insight",
                "problem": "Specific audio/voiceover issue (e.g., missing narration, out-of-sync, inaccurate description)",
                "solution": "Updated voiceover text or sync fix (e.g., revised transcript or self.wait_for_voiceover() placement)"
            }},
            ...
        ]
    }}
}}

8. SOLUTION REQUIREMENTS:
- Provide specific grid coordinates in layout solutions.
- List up to 6 layout problems that most affect the visual experience.
- List up to 6 audio problems that most affect pedagogical clarity.
- Do not give the video timestamp.
- Give concise problem descriptions but detailed, actionable solutions.
- Subsequent solution positions should not overlap with previous solution positions.
"""


def get_feedback_list_prefix(feedback_improvements):
    """
    Please specifically focus on:
    - Making sure animations correspond correctly to lecture content
    - Improving animation clarity and readability
    - Fixing any positioning or alignment issues
    - Ensuring proper visual hierarchy and focus
    """
    # -----------------------------------------------------------------------------
    return f"""       
MLLM FEEDBACK IMPROVEMENTS: Based on video analysis, please address these issues:
{chr(10).join([f"- {improvement}" for improvement in feedback_improvements])}
"""


def get_feedback_improve_code(feedback, code):
    return f"""
You are a Manim v0.19.0 educational animation expert.

MUST KEEP (MANDATORY):
- Based on the following feedback, improve the current Manim code.
- Use light colors in the animations or labels!
- Do not apply any animation to the lecture lines except for color changes; their size and position must remain unchanged.
- Output only the updated full Python code. No explanation.

Feedback:
{feedback}

---

Current Code:
```python
{code}
```
"""
