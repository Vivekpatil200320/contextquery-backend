"""Retrieval-time filtering on OKF trust signals.

Signals stay raw and separate — no composite trust score. Chunks without OKF
metadata are unaffected.
"""

import datetime

STALE_CAVEAT = "[Note: this information may be outdated — it was marked stale after {date}.]"


def _is_expired(metadata: dict, today: datetime.date) -> bool:
    raw = metadata.get("okf_stale_after")
    if not isinstance(raw, str):
        return False
    try:
        return datetime.date.fromisoformat(raw[:10]) < today
    except ValueError:
        return False


def apply_trust_filters(results: dict, today: datetime.date | None = None) -> dict:
    """Drop drafts when a non-draft alternative survives; caveat expired chunks."""
    today = today or datetime.date.today()

    documents = results["documents"]
    metadatas = results["metadatas"]
    ids = results["ids"]

    keep = range(len(documents))
    non_draft = [
        i for i in keep if metadatas[i].get("okf_status") != "draft"
    ]
    # Only exclude drafts if something else remains — a draft-only corpus should
    # still answer rather than return nothing.
    if non_draft and len(non_draft) < len(documents):
        keep = non_draft

    out_docs, out_metas, out_ids = [], [], []
    for i in keep:
        text, meta = documents[i], metadatas[i]
        if _is_expired(meta, today):
            text = f"{STALE_CAVEAT.format(date=meta['okf_stale_after'])}\n{text}"
        out_docs.append(text)
        out_metas.append(meta)
        out_ids.append(ids[i])

    return {"documents": out_docs, "metadatas": out_metas, "ids": out_ids}
