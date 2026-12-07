"""Handbook parser and structure-aware chunker for the HR policy assistant."""
from __future__ import annotations

import re
from dataclasses import dataclass

_CHAPTER_RE = re.compile(r"^##\s+(?:(\d+)\.\s+(.+)|(.+))\s*$")
_SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
_SUPERSEDED_RE = re.compile(r"superseded by\s+(\d+\.\d+)", re.IGNORECASE)
_ABBREV_RE = re.compile(r"^-\s+([A-Z&]+):\s+(.+?)(?:\s*\([^)]*\))?\.?\s*$")


@dataclass(frozen=True)
class Section:
    """One handbook section with chapter metadata and policy status."""

    section_id: str
    title: str
    chapter_num: str
    chapter_title: str
    chapter_intro: str
    body: str
    is_superseded: bool = False
    is_appendix: bool = False
    superseded_by: str | None = None

    @property
    def label(self) -> str:
        """Return the canonical section label, e.g. '4.2 Earned leave'."""
        return f"{self.section_id} {self.title}"

    @property
    def search_text(self) -> str:
        """Combined text used for indexing and retrieval."""
        return f"{self.chapter_title}\n{self.label}\n{self.body}"


@dataclass(frozen=True)
class ParsedHandbook:
    """Structured representation of the loaded markdown handbook."""

    sections: list[Section]
    active_sections: list[Section]
    abbreviations: dict[str, str]
    superseded_map: dict[str, str]


def _extract_abbreviations(sections: list[Section]) -> dict[str, str]:
    """Extract abbreviations from Appendix B dynamically."""
    abbrevs: dict[str, str] = {}
    for sec in sections:
        if not sec.section_id.startswith("B."):
            continue
        for line in sec.body.splitlines():
            match = _ABBREV_RE.match(line.strip())
            if match:
                short = match.group(1).strip().lower()
                meaning = match.group(2).strip().rstrip(".").lower()
                abbrevs[short] = meaning
    return abbrevs


def parse_handbook(markdown_text: str) -> ParsedHandbook:
    """Parse markdown into structured sections, flagging superseded Appendix A."""
    sections: list[Section] = []
    superseded_map: dict[str, str] = {}

    chapter_num = ""
    chapter_title = ""
    chapter_intro_lines: list[str] = []
    current_sid: str | None = None
    current_title = ""
    body_lines: list[str] = []
    in_contents = False

    def flush_section() -> None:
        if current_sid is None:
            return
        body = "\n".join(body_lines).strip()
        is_sup = current_sid.startswith("A.") or "superseded" in current_title.lower()
        is_app = current_sid[0].isalpha()
        sup_match = _SUPERSEDED_RE.search(current_title)
        sup_target = sup_match.group(1) if sup_match else None
        if sup_target:
            superseded_map[current_sid] = sup_target
        sections.append(
            Section(
                section_id=current_sid,
                title=current_title,
                chapter_num=chapter_num,
                chapter_title=chapter_title,
                chapter_intro="\n".join(chapter_intro_lines).strip(),
                body=body,
                is_superseded=is_sup,
                is_appendix=is_app,
                superseded_by=sup_target,
            )
        )

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        chap_m = _CHAPTER_RE.match(line)
        if chap_m:
            flush_section()
            current_sid = None
            body_lines = []
            chapter_intro_lines = []
            if chap_m.group(1):
                chapter_num = chap_m.group(1)
                chapter_title = chap_m.group(2).strip()
                in_contents = False
            else:
                heading = chap_m.group(3).strip()
                in_contents = heading.lower() == "contents"
                chapter_num = "A" if heading.startswith("Appendix A") else (
                    "B" if heading.startswith("Appendix B") else ""
                )
                chapter_title = heading
            continue

        if in_contents:
            continue

        sec_m = _SECTION_RE.match(line)
        if sec_m:
            flush_section()
            current_sid = sec_m.group(1).strip()
            current_title = sec_m.group(2).strip()
            body_lines = []
            continue

        if current_sid is not None:
            body_lines.append(line)
        elif chapter_title:
            chapter_intro_lines.append(line)

    flush_section()
    abbreviations = _extract_abbreviations(sections)
    active_sections = [s for s in sections if not s.is_superseded and not s.is_appendix]
    return ParsedHandbook(
        sections=sections,
        active_sections=active_sections,
        abbreviations=abbreviations,
        superseded_map=superseded_map,
    )
