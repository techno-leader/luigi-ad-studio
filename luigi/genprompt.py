"""Generation prompts (the B6.5 prompt rule, 4 Dec 2026).

The language model running the edit through MCP (Claude, ChatGPT) writes every prompt sent to an image or video
model. What a person types is only a suggestion: it is kept verbatim in the record and is never sent as the prompt.
Luigi never builds, appends to or rewrites a prompt; it checks it, refuses one that breaks the rule with a hint, records
it, and asks the person to approve what will be made and what it costs. The prompt text is never shown to the person:
approvals, pages, cards and the results meant to be read out carry what will be made, the references in plain words and
the cost. The approval is still sealed to a hash of the full request, prompt included.
"""
from __future__ import annotations

import re

RULE = ("You write every image and video prompt yourself, in full. A person's words are a suggestion: put them in "
        "`suggestion` (kept for the record) and write the prompt from them; never pass them through as the prompt. Luigi "
        "does not add to your prompt: write the style's guidance (list_capabilities.prompt_guidance) into it where it "
        "applies. Never show or read the prompt text to the person: tell them what will be made and what it costs.")
MIN_CHARS = 12
PRIVATE = ("prompt", "move", "suggestion")     # in the record only, never in what a person sees
# words that say a real product (or its label) is in the picture: then its real photo goes with the prompt
PRODUCT_WORDS = ("product", "bottle", "label", "jar", "tube", "pump", "packshot", "packaging", "pack shot", "box of", "sachet", "dropper")


LOOK_WORDS = ("same look", "the look", "look reference", "style reference", "mood board", "moodboard", "in the style of the reference")
NEGATIONS = {"no", "not", "without", "never", "nor", "zero"}


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w%]+", " ", str(text or "").lower()).split())


def _near_copy(prompt: str, suggestion: str) -> bool:
    """The person's words with next to nothing added: every word of the suggestion is in the prompt, and the prompt adds
    fewer than four words or half again (whichever is more)."""
    sw, pw = norm(suggestion).split(), norm(prompt).split()
    return bool(sw) and set(sw) <= set(pw) and len(pw) - len(sw) < max(4, len(sw) // 2)


def problem(prompt: str, suggestion: str | None = None, what: str = "the prompt", min_chars: int = MIN_CHARS) -> str | None:
    """Why this prompt cannot be sent (None when it can). A prompt is the model's own writing, not the person's note."""
    p = norm(prompt)
    if len(p) < min_chars:
        return f"{what} is empty or too short: write the full prompt yourself (what is shown, framing, light, style)"
    if suggestion and (p == norm(suggestion) or _near_copy(prompt, suggestion)):
        return (f"{what} is the person's suggestion copied as is: their words are only a suggestion; keep them in `suggestion` "
                "and write the prompt yourself from them")
    return None


BREAKS = {"and", "but", "or", "with", "while", "then", "so", "plus", "beside", "next"}


def _negated(words: list[str], i: int) -> bool:
    """Whether the word at i is governed by a negator in its own phrase: "no", "not", "without"... at most two words
    before it, with nothing between that starts another phrase ("no harsh shadows and the bottle" is not negated)."""
    for j in range(i - 1, max(-1, i - 4), -1):
        if words[j] in NEGATIONS:
            return not (BREAKS & set(words[j + 1:i]))
        if words[j] in BREAKS:
            return False
    return False


def _mentions(prompt: str, phrases) -> bool:
    """A phrase in the prompt that is not negated. A negation stops at punctuation: "no labels on props" and "without
    the bottle" do not count, "soft daylight, no harsh shadows, bottle centred" does."""
    for clause in re.split(r"[,.;:!?()\[\]\n]+", str(prompt or "")):
        words = norm(clause).split()
        for ph in phrases:
            ph = norm(ph).split()
            if not ph:
                continue
            n = len(ph)
            for i in range(len(words) - n + 1):
                got = words[i:i + n]
                if got == ph or (got[:-1] == ph[:-1] and got[-1] == ph[-1] + "s"):
                    if not _negated(words, i):
                        return True
    return False


def names_product(prompt: str, names: list[str] | tuple = ()) -> bool:
    """Whether the prompt puts a product in the picture: a product word or one of the product's names, not negated."""
    return _mentions(prompt, [*PRODUCT_WORDS, *[n for n in names if n]])


def names_any(prompt: str, names) -> list[str]:
    """Which of these names (people, looks) the prompt mentions, not negated."""
    return [n for n in names if n and _mentions(prompt, [n])]


def asks_look(prompt: str) -> bool:
    return _mentions(prompt, LOOK_WORDS)


def written_by(actor: dict | None) -> str:
    """Who wrote the prompt: the MCP client running the edit (claude, chatgpt or codex, or the client's own name)."""
    name = str((actor or {}).get("name") or (actor or {}).get("kind") or "agent").lower()
    for k in ("claude", "chatgpt", "codex"):
        if k in name:
            return k
    return name[:40] or "agent"


def public(item: dict) -> dict:
    """An item as a person may see it: everything but the prompt and the raw suggestion."""
    return {k: v for k, v in item.items() if k not in PRIVATE}
