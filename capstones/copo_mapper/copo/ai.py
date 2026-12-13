"""AI help for question papers: MCQs with answers, and better-worded questions.

Works with any OpenAI-compatible chat API (Groq by default). The key comes from, in order:
a key the teacher types in the app, the environment variable AI_API_KEY, or the shared masked key
in ai_config.py (filled from a GitHub secret when the web app is built).

Nothing here is required: if there is no key, the service is busy, or the reply is unusable, the
offline questions in papers.py stay as they are and the caller shows a plain message.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from dataclasses import dataclass, replace

from agentcore.parsing import extract_json

from . import ai_config
from .keymask import unmask
from .papers import Paper, Question, mcq_blueprint
from .syllabus import Syllabus

IN_BROWSER = sys.platform == "emscripten"


class AIError(RuntimeError):
    """A failure explained in words a teacher understands."""


@dataclass
class AIConfig:
    key: str
    base_url: str
    model: str
    source: str  # "yours" | "environment" | "shared"


def get_config(own_key: str = "") -> AIConfig | None:
    base = (os.environ.get("AI_BASE_URL") or ai_config.BASE_URL).rstrip("/")
    model = os.environ.get("AI_MODEL") or ai_config.MODEL
    if own_key.strip():
        return AIConfig(unmask(own_key), base, model, "yours")
    if os.environ.get("AI_API_KEY"):
        return AIConfig(os.environ["AI_API_KEY"].strip(), base, model, "environment")
    if ai_config.MASKED_KEY.strip():
        try:
            return AIConfig(unmask(ai_config.MASKED_KEY), base, model, "shared")
        except Exception:  # noqa: BLE001 - a damaged masked key behaves like no key
            return None
    return None


# --------------------------------------------------------------------------- transport


def _post(url: str, payload: dict, key: str, timeout: int = 60) -> tuple[int, str]:
    body = json.dumps(payload)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if IN_BROWSER:  # Python runs in a web worker, where a synchronous request is allowed
        from js import XMLHttpRequest  # type: ignore[import-not-found]

        xhr = XMLHttpRequest.new()
        xhr.open("POST", url, False)
        for k, v in headers.items():
            xhr.setRequestHeader(k, v)
        try:
            xhr.send(body)
        except Exception as e:  # noqa: BLE001 - network error or the service refusing browser calls
            raise AIError("The AI service could not be reached from the browser. Offline questions are shown.") from e
        return int(xhr.status), str(xhr.responseText or "")
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=body.encode(), headers={**headers, "User-Agent": "copo-mapper"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AIError("The AI service could not be reached. Check the internet connection.") from e


def chat(cfg: AIConfig, system: str, user: str, max_tokens: int = 3000, temperature: float = 0.4) -> str:
    payload = {"model": cfg.model, "temperature": temperature, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "response_format": {"type": "json_object"}}
    status, text = _post(f"{cfg.base_url}/chat/completions", payload, cfg.key)
    if status == 400 and "response_format" in text:  # a service without JSON mode
        payload.pop("response_format")
        status, text = _post(f"{cfg.base_url}/chat/completions", payload, cfg.key)
    if status == 429:
        raise AIError("The shared AI key has reached its limit for now. Try again in a few minutes, or add your "
                      "own free key in Settings." if cfg.source == "shared" else
                      "Your AI key has reached its limit for now. Try again in a few minutes.")
    if status in (401, 403):
        raise AIError("The AI key was refused. " + ("Please tell the app's maintainer." if cfg.source == "shared"
                                                    else "Check the key in Settings."))
    if status == 0:
        raise AIError("The AI service could not be reached from the browser. Offline questions are shown.")
    if status >= 400:
        raise AIError(f"The AI service answered with an error ({status}). Offline questions are shown.")
    try:
        return json.loads(text)["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise AIError("The AI service sent an unexpected reply. Offline questions are shown.") from e


# --------------------------------------------------------------------------- prompts

SYSTEM = ("You are an experienced university examiner in India writing question papers for an NBA-accredited "
          "engineering course. You write clear, exam-ready questions in plain English. You answer with JSON only.")


def _course(s: Syllabus) -> str:
    lines = [f"Course: {s.code} {s.title}".strip()]
    for u in s.units:
        lines.append(f"Unit {u.number}: {u.title}. Topics: {'; '.join(u.topics)[:600]}")
    return "\n".join(lines)


_VERB_HINT = {1: "Remember (define, list, state)", 2: "Understand (explain, describe)", 3: "Apply (solve, apply, "
              "implement, compute)", 4: "Analyze (analyze, compare, differentiate)", 5: "Evaluate (evaluate, "
              "justify, assess)", 6: "Create (design, develop, propose)"}


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def make_mcqs(cfg: AIConfig, s: Syllabus, blueprint: list[Question]) -> list[Question]:
    """Fill the MCQ blueprint (unit, topic, CO, level) with questions, four options and the answer."""
    items = [{"id": q.number, "unit": q.unit, "topic": q.topic, "bloom_level": q.bloom} for q in blueprint]
    user = (f"{_course(s)}\n\nWrite one multiple-choice question for each item below. Rules:\n"
            "- Each question tests the given topic at the given Bloom's level (1 recall, 2 understanding, "
            "3 application such as a small calculation or code output).\n"
            "- Exactly four options, one clearly correct, three plausible but wrong; no 'all of the above'.\n"
            "- Keep questions under 40 words and options under 15 words, no option letters inside options.\n"
            "- Put the correct answer in a random position.\n"
            'Answer as {"mcqs": [{"id": "...", "question": "...", "options": ["...", "...", "...", "..."], '
            '"answer": "A|B|C|D"}]}\n\nItems:\n' + json.dumps(items))
    data = extract_json(chat(cfg, SYSTEM, user))
    got = {str(m.get("id")): m for m in (data.get("mcqs", []) if isinstance(data, dict) else data or [])
           if isinstance(m, dict)}
    out: list[Question] = []
    for q in blueprint:
        m = got.get(q.number)
        if not m:
            continue
        opts = [re.sub(r"^\(?[A-Da-d][).:]\s+", "", _clean(o)) for o in (m.get("options") or [])]
        ans = _clean(m.get("answer")).upper()[:1]
        if len(opts) != 4 or len(set(o.lower() for o in opts)) != 4 or ans not in "ABCD" or not ans:
            continue
        text = _clean(m.get("question"))
        if len(text.split()) < 4:
            continue
        out.append(replace(q, text=text, options=opts, answer=ans, source="ai"))
    if not out:
        raise AIError("The AI reply had no usable MCQs. Please try again.")
    for i, q in enumerate(out, 1):
        q.number = f"MCQ{i}"
    return out


def reword(cfg: AIConfig, s: Syllabus, papers: list[Paper]) -> tuple[list[Paper], int]:
    """Ask for better wording of every question, keeping its unit, topic, level, marks and type.

    Returns the papers (each question replaced only when the model's version looks right) and how many
    questions were reworded."""
    items = []
    for p in papers:
        for q in p.questions:
            items.append({"id": f"{p.key}:{q.number}", "unit": q.unit, "topic": q.topic, "bloom_level": q.bloom,
                          "verbs": _VERB_HINT.get(q.bloom, ""), "marks": q.marks, "type": q.kind,
                          "draft": q.text})
    user = (f"{_course(s)}\n\nRewrite each draft question below as a good university exam question. Rules:\n"
            "- Keep the same topic, unit and Bloom's level; start with a verb from the given verbs.\n"
            "- Fit the marks (a 5-7 mark question needs a few minutes of writing).\n"
            "- type Numerical: give a complete numerical problem with concrete values (keep the draft's data "
            "if it has any). type Theory: no numerical values.\n"
            "- One or two sentences, under 60 words. No marks or labels in the text.\n"
            'Answer as {"questions": [{"id": "...", "text": "..."}]}\n\nDrafts:\n' + json.dumps(items))
    data = extract_json(chat(cfg, SYSTEM, user, max_tokens=6000))
    got = {str(m.get("id")): _clean(m.get("text")) for m in
           (data.get("questions", []) if isinstance(data, dict) else data or []) if isinstance(m, dict)}
    n = 0
    out = []
    for p in papers:
        qs = []
        for q in p.questions:
            t = got.get(f"{p.key}:{q.number}", "")
            ok = 5 <= len(t.split()) <= 90 and not re.search(r"\b(as an ai|i cannot|draft)\b", t, re.I)
            if ok and q.kind == "Numerical":
                ok = bool(re.search(r"\d", t))
            if ok:
                n += 1
                qs.append(replace(q, text=t, source="ai"))
            else:
                qs.append(q)
        out.append(replace(p, questions=qs))
    if n == 0:
        raise AIError("The AI reply could not be used. The offline questions are kept.")
    return out, n


def mcq_paper(mcqs: list[Question]) -> Paper:
    return Paper("mcq", "Multiple-choice questions", "Choose the correct option. Each question carries 1 mark.",
                 mcqs, len(mcqs))


def shuffle_answers(mcqs: list[Question], seed: int = 0) -> list[Question]:
    """Spread the correct answers over A-D (models tend to favour A or B)."""
    rng = random.Random(f"ans-{seed}")
    out = []
    for q in mcqs:
        right = q.options["ABCD".index(q.answer)]
        opts = q.options[:]
        rng.shuffle(opts)
        out.append(replace(q, options=opts, answer="ABCD"[opts.index(right)]))
    return out


def blueprint(s: Syllabus, cos, seed: int = 0) -> list[Question]:
    return mcq_blueprint(s, cos, seed)
