import os
import json


def get_prompt3_code(regenerate_note, section, base_class):
    pedagogical_plan = json.dumps({
        "title": section.title,
        "setup": section.setup,
        "action": section.action,
        "insight": section.insight,
    }, indent=2)

    return f"""
You are an expert Manim animator using Manim Community Edition v0.19.0 with manim-voiceover and generate animations.
Please generate a high-quality Manim class that implements the pedagogical plan below.
{regenerate_note}

1. Basic Requirements:
- Use the provided TeachingScene base class without modification.
- Use ReplacementTransform to transition between different states or formulas as described in the plan.
- Use LaTeX for all mathematical expressions (including every formula listed under action.on_screen_formulas and insight.key_formula).

2. Visual Anchor System (MANDATORY):
- Use 6x6 grid system (A1-F6) for precise positioning.
- Pay attention to the positioning of elements to avoid occlusions (e.g., labels and formulas).
- All labels must be positioned within 1 grid unit of their corresponding objects.
- Grid layout:
```
lecture |  A1  A2  A3  A4  A5  A6
        |  B1  B2  B3  B4  B5  B6
        |  C1  C2  C3  C4  C5  C6
        |  D1  D2  D3  D4  D5  D6
        |  E1  E2  E3  E4  E5  E6
        |  F1  F2  F3  F4  F5  F6
```

3. POSITIONING METHODS:
- Point example: self.place_at_grid(obj, 'B2', scale_factor=0.8)
- Area example: self.place_in_area(obj, 'A1', 'C3', scale_factor=0.7)
- NEVER use .to_edge(), .move_to(), or manual positioning!

4. PEDAGOGICAL PLAN (implement this exactly):
```json
{pedagogical_plan}
```

5. VOICEOVER REQUIREMENTS (MANDATORY):
- Inherit from VoiceoverScene (from manim_voiceover) IN ADDITION to TeachingScene.
- The voiceover text must be a natural, pedagogically clear narration — written as full spoken sentences, NOT bullet points.
- Narration blocks must follow the order: Setup → Action (one block per transition) → Insight.

6. STRUCTURE FOR CODE:
Use the following comment format to indicate which stage each block corresponds to:
```python
# === Setup ===
# === Action: <transition description> ===
# === Insight ===
```

7. EXAMPLE STRUCTURE:
```python
from manim import *
from manim_voiceover import VoiceoverScene
from manim_voiceover.services.gtts import GTTSService

{base_class}

class {section.id.title().replace('_', '')}Scene(VoiceoverScene, TeachingScene):
    def construct(self):
        self.set_speech_service(GTTSService(lang="en", tld="com"))
        self.setup_layout("{section.title}")

        # === Setup ===
        with self.voiceover(text="Narration describing the opening frame.") as tracker:
            # render visual_elements and labels from setup ...
            self.wait_for_voiceover()

        # === Action: <first transition> ===
        with self.voiceover(text="Narration for the first animated transition.") as tracker:
            # animation code ...
            self.wait_for_voiceover()

        # === Insight ===
        with self.voiceover(text="Narration for the key formula and takeaway.") as tracker:
            # highlight key_formula, show student_takeaway caption ...
            self.wait_for_voiceover()
```

8. MANDATORY CONSTRAINTS:
- Colors: Use light, distinguishable hexadecimal colors.
- Scaling: Maintain appropriate font sizes and object scales for readability.
- Assets: If provided, MUST use the elements in action.animation_description formatted as [Asset: XXX/XXX.png] (abstract path).
- Simplicity: Avoid 3D functions, complex panels, or external dependencies except for filenames in the plan.
- Cleanup: FadeOut or Uncreate all objects before each stage transition to prevent overlaps.

9. OUTPUT FORMAT:
Return ONLY a fenced Python code block:
```python
# === Voicenotes Transcript ===
VOICENOTES = [
    {{"stage": "setup", "transcript": "Spoken narration text for the setup frame"}},
    {{"stage": "action", "transcript": "Spoken narration text for the action frame"}},
    {{"stage": "insight", "transcript": "Spoken narration text for the insight frame"}},
    # one entry per voiceover block ...
]

from manim import *
from manim_voiceover import VoiceoverScene
from manim_voiceover.services.gtts import GTTSService

# ... rest of the scene code
```
- The `VOICENOTES` list must appear at the very top of the file as a module-level constant.
- Each entry's `"transcript"` must exactly match the `text=` string used in the corresponding `self.voiceover(...)` call.
"""


def get_regenerate_note(attempt, MAX_REGENERATE_TRIES):
    return f"""    
**IMPORTANT NOTE:** This is attempt {attempt}/{MAX_REGENERATE_TRIES} to generate working code.
The previous attempts failed to run correctly. Please:
1. Use only basic, well-tested Manim functions
2. Avoid complex animations that might cause errors
3. Use simple, reliable Manim patterns
"""
