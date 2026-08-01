"""Parser for OKF (Open Knowledge Format) markdown bundles.

Parses defensively: every frontmatter field is optional and unknown fields are
ignored, so a v0.1-only file and a future-version file both parse cleanly.
"""

import datetime
import json
import re

import yaml

# v0.1 base fields
BASE_FIELDS = ("type", "title", "description", "resource", "tags", "timestamp")
# v0.2 additions — all optional
EXTENDED_FIELDS = ("sources", "generated", "verified", "stale_after", "status")

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+\.md)\)")


def split_frontmatter(content: str) -> tuple[dict, str]:
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {}, content

    raw, body = match.group(1), match.group(2)
    try:
        parsed = yaml.safe_load(raw)
    except yaml.YAMLError:
        return {}, content

    return (parsed if isinstance(parsed, dict) else {}), body


def extract_links(body: str) -> list[dict]:
    return [
        {"label": label, "target": target}
        for label, target in _MD_LINK_RE.findall(body)
    ]


def parse_okf_file(filename: str, content: str) -> dict:
    """Returns {filename, body, fields, links} — never raises on bad frontmatter."""
    frontmatter, body = split_frontmatter(content)

    fields = {
        key: frontmatter[key]
        for key in BASE_FIELDS + EXTENDED_FIELDS
        if key in frontmatter and frontmatter[key] is not None
    }

    return {
        "filename": filename,
        "body": body,
        "fields": fields,
        "links": extract_links(body),
    }


def _scalarize(value):
    # YAML turns unquoted dates into date/datetime objects — store them as ISO
    # strings so stale_after/timestamp stay comparable and Chroma-safe.
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, default=str)


def build_chunk_metadata(parsed: dict) -> dict:
    """Flatten parsed OKF fields into Chroma-safe metadata (scalars only)."""
    metadata: dict = {"source_format": "okf"}

    for key, value in parsed["fields"].items():
        metadata[f"okf_{key}"] = _scalarize(value)

    if parsed["links"]:
        metadata["okf_links"] = json.dumps(parsed["links"])

    return metadata
