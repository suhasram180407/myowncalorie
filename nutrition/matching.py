"""Food-to-catalogue matching with regional aliases and explicit ambiguity alternatives."""
from __future__ import annotations

import re
from typing import Any

REGIONAL_ALIASES: dict[str, str] = {
    "idly": "idli",
    "idlis": "idli",
    "idlies": "idli",
    "steamed rice cake": "idli",
    "dosai": "plain dosa",
    "sada dosa": "plain dosa",
    "dosa": "plain dosa",
    "masala dosai": "masala dosa",
    "sambhar": "sambar",
    "tiffin sambar": "sambar",
    "uzhunnu vada": "medu vada",
    "medu vadai": "medu vada",
    "ulundu vadai": "medu vada",
    "vada": "medu vada",
    "vadai": "medu vada",
    "carrot porial": "carrot poriyal",
    "white rice": "plain white rice",
    "steamed rice": "plain white rice",
    "cooked rice": "plain white rice",
    "egg": "boiled egg",
    "hard boiled egg": "boiled egg",
    "milk": "whole milk",
}


def _norm(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _tokens(text: str) -> set[str]:
    return {t for t in _norm(text).split() if len(t) > 1}


def match_food_candidates(
    query: str,
    catalog: list[dict[str, Any]],
    *,
    top_k: int = 3,
    min_score: float = 0.45,
) -> dict[str, Any]:
    """Match a recognized dish name to verified catalog entries without forced guesses."""
    norm_q = _norm(query)
    if not norm_q:
        return {"query": query, "matched": None, "alternatives": [], "supported": False}

    canonical_q = REGIONAL_ALIASES.get(norm_q, norm_q)
    q_tokens = _tokens(canonical_q)

    scored: list[tuple[float, dict[str, Any]]] = []
    for item in catalog:
        name = str(item.get("name", ""))
        norm_name = _norm(name)
        if canonical_q == norm_name or norm_q == norm_name:
            scored.append((1.0, item))
            continue
        if canonical_q in norm_name:
            scored.append((0.90, item))
            continue
        item_tokens = _tokens(name)
        if not q_tokens or not item_tokens:
            continue
        jaccard = len(q_tokens & item_tokens) / len(q_tokens | item_tokens)
        if jaccard >= min_score:
            scored.append((round(jaccard, 4), item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        return {"query": query, "matched": None, "alternatives": [], "supported": False}

    best_score, best_item = scored[0]
    alts = [
        {"food_id": it["id"], "name": it["name"], "match_score": sc}
        for sc, it in scored[1:top_k]
    ]
    return {
        "query": query,
        "matched": {"food_id": best_item["id"], "name": best_item["name"], "match_score": best_score},
        "alternatives": alts,
        "supported": True,
    }
