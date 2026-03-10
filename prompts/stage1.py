def get_prompt1_outline(knowledge_point, duration=5, reference_image_path=None):
    base_prompt = f"""
    You are a Senior Instructional Designer specializing in Deep Learning and visual education. \
Your goal is to produce a 3-stage Animation Plan — a storyboard-level outline — for the concept below \
so that a student can deeply understand it through animated visuals rather than static text.

    Knowledge Point: {knowledge_point}
    """

    # Add reference image guidance
    if reference_image_path:
        base_prompt += f"""

    ## Reference Image Available
    A reference image has been provided that relates to this knowledge point.

    ### How to Use the Reference Image for Storyboard Design:
    - Examine the key concepts, diagrams, and visual elements shown in the image
    - Identify which aspects of the knowledge point are emphasized or highlighted in the image
    - Ground the Setup stage in the architecture or structure visible in the image
    - Use specific visual elements from the image to drive the Action and Insight stages
    """

    base_prompt += f"""

    ## Your Task
    Produce a 3-stage Animation Plan:

    - **Stage 1 — Setup**: What architecture, structure, or scene are we looking at?
      Describe the initial visual frame: components, layout, labels, and any starting values.

    - **Stage 2 — Action**: What is the dynamic movement or transformation?
      Describe concrete animated transitions (e.g., "show the hidden state vector fading from bright
      to grey as timestep advances from t=0 to t=10", "draw an arrow sweeping across the attention
      matrix as each query attends to keys"). Include the mathematical expressions or variables
      that should appear on screen during the animation.

    - **Stage 3 — Insight**: What mathematical intuition should the student take away?
      State the single most important conceptual or mathematical lesson the animation conveys,
      and the formula or inequality that crystallizes it.

    ## Output Format
    Output a JSON object with the following outline structure:

    {{
        "id": "section",
        "title": "Section Title",
        "setup": {{
            "scene_description": "Describe the static opening frame in detail",
            "visual_elements": ["element 1", "element 2", "..."],
            "labels": ["label 1", "label 2", "..."]
        }},
        "action": {{
            "animation_description": "Step-by-step description of every visual transition",
            "transitions": ["transition 1", "transition 2", "..."],
            "on_screen_formulas": ["formula or expression 1", "formula or expression 2", "..."]
        }},
        "insight": {{
            "intuition": "Plain-language explanation of the core insight",
            "key_formula": "The single most important formula or expression",
            "student_takeaway": "One sentence a student should remember after watching"
        }},
        "example": "A concrete real-world or relatable example that grounds this section"
    }}

    ## Requirements
    1. The total animation should target around {duration} minutes.
    2. The section must follow a progressive, dependency-respecting order (introduce prerequisites before using them).
    3. Stage 2 animation must include at least one explicit time-ordered or step-ordered transition description.
    4. Stage 3 insight must include at least one LaTeX-style mathematical formula.
    5. Prefer visual metaphors that make abstract math tangible (e.g., vectors as arrows, probabilities as bar heights).
    6. In introductory or motivating sections, examples may use relatable objects (animals, everyday devices, games).
    """

    return base_prompt
