"""Tiny optional LLM wrapper. Without ANTHROPIC_API_KEY every call returns None and callers use rule-based fallbacks."""
from __future__ import annotations
import json, os, re


def ask_llm(prompt: str, system: str = "", max_tokens: int = 700):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(model=os.getenv("LLM_MODEL", "claude-haiku-5-5"), max_tokens=max_tokens,
                                                    system=system, messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    except Exception as e:
        print("[llm] call failed, using fallback:", str(e)[:120])
        return None


def ask_llm_json(prompt: str, system: str = "", max_tokens: int = 900):
    txt = ask_llm(prompt + "\n\nReturn ONLY valid JSON, no prose, no code fences.", system, max_tokens)
    if not txt:
        return None
    m = re.search(r"(\{.*\}|\[.*\])", txt, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except Exception:
        return None
