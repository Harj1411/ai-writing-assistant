"""Prompt template definitions for blog, email, code explanation, and social media."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class TemplateField:
    """Describes a single user-configurable input for a prompt template."""

    name: str
    label: str
    kind: str = "text"  # "text", "textarea", "select", "number", "checkbox"
    required: bool = False
    default: Any = ""
    placeholder: str = ""
    help_text: str = ""
    options: Tuple[str, ...] = ()
    min_value: Optional[int] = None
    max_value: Optional[int] = None


@dataclass(frozen=True)
class PromptTemplate:
    """A reusable writing task template with system guidance and user prompt rendering."""

    key: str
    name: str
    icon: str
    description: str
    recommended_temperature: float
    default_format: str
    system_prompt: str
    fields: Tuple[TemplateField, ...] = field(default_factory=tuple)

    def normalize_values(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        """Apply defaults and validate required fields before rendering."""
        normalized: Dict[str, Any] = {}
        missing: List[str] = []

        for fld in self.fields:
            raw = values.get(fld.name, fld.default)
            if fld.kind == "checkbox":
                val: Any = bool(raw)
            elif fld.kind == "number":
                if raw in ("", None):
                    val = fld.default
                else:
                    val = int(raw)
                    if fld.min_value is not None and val < fld.min_value:
                        raise ValueError(f"{fld.label} must be at least {fld.min_value}.")
                    if fld.max_value is not None and val > fld.max_value:
                        raise ValueError(f"{fld.label} must be at most {fld.max_value}.")
            else:
                val = str(raw if raw is not None else "").strip()
                if fld.kind == "select" and fld.options and val and val not in fld.options:
                    raise ValueError(f"Invalid option {val!r} for {fld.label}. Choose from: {', '.join(fld.options)}.")

            if fld.required and (val == "" or val is None):
                missing.append(fld.label)
            normalized[fld.name] = val

        if missing:
            raise ValueError(f"Missing required field(s) for {self.name}: {', '.join(missing)}.")
        return normalized

    def build_prompt(self, values: Mapping[str, Any]) -> Tuple[str, str]:
        """Return (system_prompt, user_prompt) for the supplied field values."""
        data = self.normalize_values(values)
        builder = _PROMPT_BUILDERS[self.key]
        return self.system_prompt, builder(data)


def _render_blog_prompt(data: Dict[str, Any]) -> str:
    sections = [
        f"Write a blog post on the following topic:\n- **Topic / Working Title:** {data['topic']}",
        f"- **Target Audience:** {data['audience']}",
        f"- **Tone:** {data['tone']}",
        f"- **Approximate Length:** {data['word_count']} words",
    ]
    if data["key_points"]:
        sections.append(f"- **Key Points to Cover:**\n{data['key_points']}")
    if data["seo_keywords"]:
        sections.append(f"- **SEO Keywords to Integrate Naturally:** {data['seo_keywords']}")
    if data["include_meta"]:
        sections.append(
            "- **SEO Extras:** Include a compelling meta description (<=160 chars) and 3 suggested headline variants at the top."
        )
    sections.append(
        "\nStructure the post with an engaging hook, clear scannable subheadings, concrete examples or takeaways, and a memorable conclusion with a call to action."
    )
    return "\n".join(sections)


def _render_email_prompt(data: Dict[str, Any]) -> str:
    sections = [
        f"Draft an email with these details:\n- **Email Type / Goal:** {data['goal']}",
        f"- **Recipient:** {data['recipient']}",
        f"- **Tone:** {data['tone']}",
        f"- **Length:** {data['length']}",
    ]
    if data["sender"]:
        sections.append(f"- **Sender Name / Role:** {data['sender']}")
    if data["key_points"]:
        sections.append(f"- **Key Details / Context:**\n{data['key_points']}")
    if data["cta"]:
        sections.append(f"- **Desired Call to Action:** {data['cta']}")
    sections.append(
        "\nProvide a clear Subject line, an appropriate greeting, a crisp body tailored to the recipient, and a polite sign-off. Avoid filler clichés."
    )
    return "\n".join(sections)


def _render_code_prompt(data: Dict[str, Any]) -> str:
    language = data["language"]
    sections = [
        f"Explain the following {language} code snippet:\n"
        f"- **Reader Experience Level:** {data['skill_level']}\n"
        f"- **Explanation Style:** {data['style']}\n"
        f"- **Include Complexity Analysis:** {'Yes' if data['include_complexity'] else 'No'}\n"
        f"- **Highlight Potential Bugs or Improvements:** {'Yes' if data['include_improvements'] else 'No'}",
    ]
    if data["question"]:
        sections.append(f"- **Specific Question:** {data['question']}")
    sections.append(f"\nCode:\n```{language.lower()}\n{data['code']}\n```")
    sections.append(
        "\nStart with a one-sentence high-level summary, then walk through how the code works clearly with concrete examples where helpful."
    )
    return "\n".join(sections)


def _render_social_prompt(data: Dict[str, Any]) -> str:
    sections = [
        f"Create {data['variations']} social media post variation(s) for **{data['platform']}**:\n"
        f"- **Topic / Message:** {data['topic']}\n"
        f"- **Tone:** {data['tone']}\n"
        f"- **Target Audience:** {data['audience']}",
    ]
    if data["cta"]:
        sections.append(f"- **Call to Action:** {data['cta']}")
    sections.append(f"- **Include Hashtags:** {'Yes (relevant, restrained)' if data['include_hashtags'] else 'No'}")
    sections.append(f"- **Include Emojis:** {'Yes (tasteful)' if data['include_emojis'] else 'No'}")
    sections.append(
        "\nRespect the platform's conventions, length limits, and rhythm. Open with a scroll-stopping hook and number each variation clearly."
    )
    return "\n".join(sections)


_PROMPT_BUILDERS = {
    "blog": _render_blog_prompt,
    "email": _render_email_prompt,
    "code": _render_code_prompt,
    "social": _render_social_prompt,
}


TEMPLATES: Dict[str, PromptTemplate] = {
    "blog": PromptTemplate(
        key="blog",
        name="Blog Writing",
        icon="📝",
        description="Draft structured, engaging articles with optional SEO headlines and meta descriptions.",
        recommended_temperature=0.8,
        default_format="markdown",
        system_prompt=(
            "You are an experienced editorial writer and content strategist. "
            "Write clear, engaging, original blog posts tailored to the target audience. "
            "Favor concrete insights over fluff, smooth transitions, and strong scannability."
        ),
        fields=(
            TemplateField(
                name="topic",
                label="Topic / Working Title",
                kind="text",
                required=True,
                placeholder="e.g., How Async Python Speeds Up I/O-Bound APIs",
            ),
            TemplateField(
                name="audience",
                label="Target Audience",
                kind="text",
                default="General tech-savvy readers",
                placeholder="e.g., Backend engineers, startup founders, beginners",
            ),
            TemplateField(
                name="tone",
                label="Tone",
                kind="select",
                default="Informative & Friendly",
                options=(
                    "Informative & Friendly",
                    "Professional & Authoritative",
                    "Conversational & Witty",
                    "Persuasive & Thought-Leadership",
                    "Tutorial & Step-by-Step",
                ),
            ),
            TemplateField(
                name="word_count",
                label="Target Word Count",
                kind="number",
                default=800,
                min_value=150,
                max_value=4000,
            ),
            TemplateField(
                name="key_points",
                label="Key Points to Cover",
                kind="textarea",
                placeholder="One point per line (optional)",
            ),
            TemplateField(
                name="seo_keywords",
                label="SEO Keywords",
                kind="text",
                placeholder="e.g., python asyncio, concurrency, api latency",
            ),
            TemplateField(
                name="include_meta",
                label="Include SEO meta description & headline variants",
                kind="checkbox",
                default=True,
            ),
        ),
    ),
    "email": PromptTemplate(
        key="email",
        name="Email Drafting",
        icon="✉️",
        description="Write crisp, audience-appropriate emails with clear subject lines and calls to action.",
        recommended_temperature=0.5,
        default_format="plain",
        system_prompt=(
            "You are a sharp executive communication assistant. "
            "Draft clear, respectful, action-oriented emails that sound natural and human. "
            "Match the requested tone and keep every sentence purposeful."
        ),
        fields=(
            TemplateField(
                name="goal",
                label="Email Goal / Context",
                kind="text",
                required=True,
                placeholder="e.g., Follow up after a product demo and propose next steps",
            ),
            TemplateField(
                name="recipient",
                label="Recipient",
                kind="text",
                default="Colleague",
                placeholder="e.g., Hiring manager, enterprise client, engineering team",
            ),
            TemplateField(
                name="tone",
                label="Tone",
                kind="select",
                default="Professional & Warm",
                options=(
                    "Professional & Warm",
                    "Formal & Respectful",
                    "Casual & Friendly",
                    "Direct & Concise",
                    "Apologetic & Empathetic",
                    "Persuasive & Confident",
                ),
            ),
            TemplateField(
                name="length",
                label="Length",
                kind="select",
                default="Concise (100-180 words)",
                options=(
                    "Short (50-90 words)",
                    "Concise (100-180 words)",
                    "Detailed (200-350 words)",
                ),
            ),
            TemplateField(
                name="key_points",
                label="Key Details to Include",
                kind="textarea",
                placeholder="Dates, links, attachments, decisions, etc.",
            ),
            TemplateField(
                name="cta",
                label="Call to Action",
                kind="text",
                placeholder="e.g., Confirm a 20-minute call on Tuesday or Wednesday",
            ),
            TemplateField(
                name="sender",
                label="Sender Name / Role",
                kind="text",
                placeholder="e.g., Alex Rivera, Product Lead",
            ),
        ),
    ),
    "code": PromptTemplate(
        key="code",
        name="Code Explanation",
        icon="💻",
        description="Break down source code with walkthroughs, complexity notes, and improvement hints.",
        recommended_temperature=0.2,
        default_format="markdown",
        system_prompt=(
            "You are a senior software engineer and patient mentor. "
            "Explain code accurately and clearly without inventing behavior that isn't present. "
            "Adapt terminology to the reader's experience level and highlight edge cases concisely."
        ),
        fields=(
            TemplateField(
                name="language",
                label="Programming Language",
                kind="select",
                default="Python",
                options=(
                    "Python",
                    "JavaScript",
                    "TypeScript",
                    "Java",
                    "C++",
                    "C#",
                    "Go",
                    "Rust",
                    "SQL",
                    "Bash",
                    "Other",
                ),
            ),
            TemplateField(
                name="skill_level",
                label="Reader Level",
                kind="select",
                default="Intermediate Developer",
                options=(
                    "Complete Beginner",
                    "Intermediate Developer",
                    "Senior Engineer",
                    "Non-Technical Stakeholder",
                ),
            ),
            TemplateField(
                name="style",
                label="Explanation Style",
                kind="select",
                default="High-level summary + walkthrough",
                options=(
                    "High-level summary + walkthrough",
                    "Line-by-line breakdown",
                    "Executive overview (no jargon)",
                    "Debugging & edge-case review",
                ),
            ),
            TemplateField(
                name="code",
                label="Code Snippet",
                kind="textarea",
                required=True,
                placeholder="Paste the code you want explained here...",
            ),
            TemplateField(
                name="question",
                label="Specific Question (optional)",
                kind="text",
                placeholder="e.g., Why does this mutate the input list?",
            ),
            TemplateField(
                name="include_complexity",
                label="Include time & space complexity",
                kind="checkbox",
                default=True,
            ),
            TemplateField(
                name="include_improvements",
                label="Suggest bugs, edge cases, or refactors",
                kind="checkbox",
                default=True,
            ),
        ),
    ),
    "social": PromptTemplate(
        key="social",
        name="Social Media Posts",
        icon="📣",
        description="Craft platform-ready posts with strong hooks, tailored tone, and optional hashtags.",
        recommended_temperature=0.95,
        default_format="plain",
        system_prompt=(
            "You are a creative social media strategist who understands platform culture, "
            "pacing, and audience psychology. Write crisp, high-engagement posts without sounding robotic or spammy."
        ),
        fields=(
            TemplateField(
                name="platform",
                label="Platform",
                kind="select",
                default="LinkedIn",
                options=("LinkedIn", "X / Twitter", "Instagram", "Threads", "YouTube Community"),
            ),
            TemplateField(
                name="topic",
                label="Topic / Announcement",
                kind="textarea",
                required=True,
                placeholder="What do you want to share or promote?",
            ),
            TemplateField(
                name="audience",
                label="Target Audience",
                kind="text",
                default="Builders, developers, and curious professionals",
            ),
            TemplateField(
                name="tone",
                label="Tone",
                kind="select",
                default="Engaging & Insightful",
                options=(
                    "Engaging & Insightful",
                    "Bold & Punchy",
                    "Casual & Relatable",
                    "Educational & Actionable",
                    "Inspirational & Story-Driven",
                    "Humorous & Playful",
                ),
            ),
            TemplateField(
                name="variations",
                label="Number of Variations",
                kind="number",
                default=3,
                min_value=1,
                max_value=5,
            ),
            TemplateField(
                name="cta",
                label="Call to Action",
                kind="text",
                placeholder="e.g., Share your favorite tip in the replies",
            ),
            TemplateField(
                name="include_hashtags",
                label="Include hashtags",
                kind="checkbox",
                default=True,
            ),
            TemplateField(
                name="include_emojis",
                label="Include emojis",
                kind="checkbox",
                default=False,
            ),
        ),
    ),
}


def get_template(key: str) -> PromptTemplate:
    """Look up a prompt template by key."""
    normalized = key.strip().lower()
    if normalized not in TEMPLATES:
        available = ", ".join(TEMPLATES.keys())
        raise ValueError(f"Unknown template {key!r}. Available templates: {available}.")
    return TEMPLATES[normalized]


def list_templates() -> List[PromptTemplate]:
    """Return all available prompt templates in display order."""
    return list(TEMPLATES.values())
