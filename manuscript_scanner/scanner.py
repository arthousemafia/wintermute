"""Core manuscript image scanning logic using the Claude vision API."""

import base64
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Callable

import anthropic


SYSTEM_PROMPT = """\
You are an expert paleographer and manuscript scholar with deep knowledge of:
- Historical scripts from all eras and cultures (Latin, Arabic, Hebrew, Chinese, Sanskrit, Greek, etc.)
- Dating techniques based on script style, materials, ink, parchment, and content
- Multiple languages in their historical and archaic forms
- Manuscript condition assessment and codicology

Provide rigorous, scholarly analysis. When text is illegible, use [...] to indicate the gap.
When uncertain, say so explicitly rather than guessing silently.
"""

ANALYSIS_PROMPT = """\
Analyze this manuscript image and provide a complete scholarly report with the following sections:

**Transcription**
Transcribe all visible text exactly as written, preserving original spelling, punctuation, and line breaks.
Mark illegible passages with [...]. Note any abbreviations or special characters.

**Language**
Identify the language(s) present and any dialectal features.

**Script Type**
Identify the writing system and specific script variant (e.g., Carolingian minuscule, Naskh, Uncial, \
Secretary hand, Devanagari, etc.) including any notable individual scribal features.

**Date Estimate**
Provide an estimated date or date range based on paleographic and codicological evidence.
Explain the key indicators that support this dating.

**Physical Condition**
Describe the physical state of the manuscript — damage, staining, fading, tears, marginalia, \
binding evidence, ink type, writing support (parchment/vellum/paper), etc.

**Notable Features**
Describe any remarkable observations: illuminations, marginalia, corrections, multiple hands, \
seals, stamps, provenance marks, or unusual content.

**Confidence**
Rate your overall confidence (High / Medium / Low) and explain any significant uncertainties \
or ambiguities in this analysis.
"""


@dataclass
class ManuscriptAnalysis:
    """Structured result of a manuscript image analysis."""

    image_source: str
    raw_analysis: str
    transcription: str = ""
    language: str = ""
    script_type: str = ""
    date_estimate: str = ""
    physical_condition: str = ""
    notable_features: str = ""
    confidence: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _extract_section(text: str, heading: str) -> str:
    """Extract content under a markdown bold heading from the analysis text."""
    lines = text.splitlines()
    collecting = False
    parts: list[str] = []
    heading_lower = heading.lower()

    for line in lines:
        stripped = line.strip()
        # Detect section header (bold markdown or plain "Heading:" pattern)
        is_header = (
            stripped.lower().startswith(f"**{heading_lower}**")
            or stripped.lower().startswith(f"**{heading_lower}:")
        )
        if is_header:
            collecting = True
            # Capture any inline content after the header (e.g. "**Language**: French")
            if "**" in stripped[2:]:
                after = stripped.split("**", 2)[-1].lstrip(":").strip()
                if after:
                    parts.append(after)
            continue

        if collecting:
            # Stop at the next bold section heading
            if stripped.startswith("**") and stripped.count("**") >= 2:
                break
            if stripped:
                parts.append(stripped)

    return " ".join(parts).strip()


class ManuscriptScanner:
    """Scans manuscript images using Claude's vision capabilities."""

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        kwargs = {"api_key": api_key} if api_key else {}
        self.client = anthropic.Anthropic(**kwargs)

    # ------------------------------------------------------------------
    # Image loading helpers
    # ------------------------------------------------------------------

    def _load_local_image(self, path: Path) -> tuple[str, str]:
        """Return (base64_data, media_type) for a local image file."""
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".tif": "image/tiff",
            ".tiff": "image/tiff",
        }
        media_type = media_types.get(path.suffix.lower(), "image/jpeg")
        data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        return data, media_type

    def _build_image_block(self, image_source: str) -> dict:
        """Build the image content block for the Claude API."""
        path = Path(image_source)
        if path.exists():
            b64, media_type = self._load_local_image(path)
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64,
                },
            }
        if image_source.startswith(("http://", "https://")):
            return {
                "type": "image",
                "source": {"type": "url", "url": image_source},
            }
        raise FileNotFoundError(
            f"Image not found and not a valid URL: {image_source!r}"
        )

    # ------------------------------------------------------------------
    # API calls
    # ------------------------------------------------------------------

    def _call_api(
        self,
        messages: list,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Call the Claude API, optionally streaming tokens to on_token callback."""
        if on_token is not None:
            chunks: list[str] = []
            with self.client.messages.stream(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                thinking={"type": "adaptive"},
                messages=messages,
            ) as stream:
                for token in stream.text_stream:
                    on_token(token)
                    chunks.append(token)
            return "".join(chunks)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            messages=messages,
        )
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        image_source: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> ManuscriptAnalysis:
        """
        Analyse a manuscript image.

        Args:
            image_source: Local file path or HTTPS URL to the image.
            on_token: Optional callback called with each streamed text token.
                      When provided the API is called in streaming mode.

        Returns:
            ManuscriptAnalysis dataclass with all extracted fields.
        """
        try:
            image_block = self._build_image_block(image_source)
        except Exception as exc:
            return ManuscriptAnalysis(
                image_source=image_source,
                raw_analysis="",
                error=str(exc),
            )

        messages = [
            {
                "role": "user",
                "content": [
                    image_block,
                    {"type": "text", "text": ANALYSIS_PROMPT},
                ],
            }
        ]

        try:
            raw = self._call_api(messages, on_token=on_token)
        except anthropic.APIError as exc:
            return ManuscriptAnalysis(
                image_source=image_source,
                raw_analysis="",
                error=f"API error: {exc}",
            )

        return ManuscriptAnalysis(
            image_source=image_source,
            raw_analysis=raw,
            transcription=_extract_section(raw, "Transcription"),
            language=_extract_section(raw, "Language"),
            script_type=_extract_section(raw, "Script Type"),
            date_estimate=_extract_section(raw, "Date Estimate"),
            physical_condition=_extract_section(raw, "Physical Condition"),
            notable_features=_extract_section(raw, "Notable Features"),
            confidence=_extract_section(raw, "Confidence"),
        )
