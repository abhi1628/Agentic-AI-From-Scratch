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
import time
from dataclasses import dataclass, replace

from agentcore.parsing import extract_json

from . import ai_config
from .keymask import unmask
from .papers import Paper, Question, mcq_blueprint
from .syllabus import Syllabus

IN_BROWSER = sys.platform == "emscripten"
GROQ_URL = "https://api.groq.com/openai/v1"
# Groq retires models from time to time (llama-3.3-70b-versatile and llama-3.1-8b-instant were shut down
# on 16 August 2026). A retired name is swapped for its replacement, and if the service still says the
# model does not exist, the next model in FALLBACK_MODELS is tried.
RETIRED = {"llama-3.3-70b-versatile": "openai/gpt-oss-120b", "llama-3.1-8b-instant": "openai/gpt-oss-20b",
           "qwen/qwen3-32b": "openai/gpt-oss-120b", "qwen/qwen3.6-27b": "openai/gpt-oss-120b"}
FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]


class AIError(RuntimeError):
    """A failure explained in words a teacher understands."""


@dataclass
class AIConfig:
    key: str
    base_url: str
    model: str
    source: str  # "yours" | "environment" | "shared"


def _config(key: str, source: str) -> AIConfig:
    base = (os.environ.get("AI_BASE_URL") or ai_config.BASE_URL or GROQ_URL).strip().rstrip("/")
    model = (os.environ.get("AI_MODEL") or ai_config.MODEL or FALLBACK_MODELS[0]).strip()
    if key.startswith("gsk_") and "groq.com" not in base and not os.environ.get("AI_BASE_URL"):
        # a Groq key goes to Groq, whatever base URL was left in ai_config.py
        base, model = GROQ_URL, FALLBACK_MODELS[0]
    base = re.sub(r"/chat/completions$", "", base)
    return AIConfig(key, base, RETIRED.get(model, model), source)


def get_config(own_key: str = "") -> AIConfig | None:
    if own_key.strip():
        return _config(unmask(own_key).strip(), "yours")
    if os.environ.get("AI_API_KEY"):
        return _config(os.environ["AI_API_KEY"].strip(), "environment")
    if ai_config.MASKED_KEY.strip():
        try:
            return _config(unmask(ai_config.MASKED_KEY).strip(), "shared")
        except Exception:  # noqa: BLE001 - a damaged masked key behaves like no key
            return None
    return None


# --------------------------------------------------------------------------- transport


def _post(url: str, payload: dict, key: str, timeout: int = 90) -> tuple[int, str]:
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


def _model_missing(status: int, text: str) -> bool:
    return status == 404 or (status == 400 and bool(re.search(r"model.{0,40}(not exist|not found|decommission|"
                                                              r"not supported|retired)", text, re.I)))


def chat(cfg: AIConfig, system: str, user: str, max_tokens: int = 4000, temperature: float = 0.4) -> str:
    payload = {"model": cfg.model, "temperature": temperature, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "response_format": {"type": "json_object"}}
    if "gpt-oss" in cfg.model:
        payload["reasoning_effort"] = "low"  # leaves the token budget for the answer
    url = f"{cfg.base_url}/chat/completions"
    status, text = _post(url, payload, cfg.key)
    tried = [cfg.model]
    while _model_missing(status, text):
        nxt = next((m for m in FALLBACK_MODELS if m not in tried), None) if "groq.com" in cfg.base_url else None
        if nxt is None:
            raise AIError(f"The AI model \"{cfg.model}\" is not available any more. Set another model in "
                          "copo/ai_config.py (MODEL) or the AI_MODEL repository variable.")
        tried.append(nxt)
        payload["model"] = nxt
        if "gpt-oss" not in nxt:
            payload.pop("reasoning_effort", None)
        status, text = _post(url, payload, cfg.key)
        if status < 400:
            cfg.model = nxt  # remember the one that works for the next call
    if status == 400 and ("response_format" in text or "reasoning_effort" in text):  # a service without them
        payload.pop("response_format", None)
        payload.pop("reasoning_effort", None)
        status, text = _post(url, payload, cfg.key)
    for _ in range(2):  # the free tier counts tokens per minute: wait a little and try again
        if status != 429:
            break
        m = re.search(r"try again in ([\d.]+)\s*(ms|s)", text)
        wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 10.0
        if wait > 40:
            break
        time.sleep(wait + 1)
        status, text = _post(url, payload, cfg.key)
    if status == 413:
        raise AIError("The request was too large for the AI service's free limit. Try again in a minute.")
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
        detail = ""
        try:
            detail = str(json.loads(text).get("error", {}).get("message", ""))[:160]
        except (ValueError, AttributeError):
            pass
        raise AIError(f"The AI service answered with an error ({status}){': ' + detail if detail else ''}. "
                      "Offline questions are shown.")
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


def make_mcqs_by_unit(cfg: AIConfig, s: Syllabus, blueprint: list[Question], progress=None
                      ) -> tuple[list[Question], list[int], list[tuple[int, int, int]]]:
    """One request per unit (keeps each inside the free tier's limits), topping up any unit that comes
    back short. Returns the MCQs, numbered MCQ1.., the units that failed, and (unit, got, wanted) for
    units still short; raises AIError only when no unit worked."""
    units = sorted({q.unit for q in blueprint})
    out: list[Question] = []
    failed: list[int] = []
    short: list[tuple[int, int, int]] = []
    error: AIError | None = None
    for i, u in enumerate(units):
        if progress:
            progress(i, len(units), u)
        want = [q for q in blueprint if q.unit == u]
        try:
            got = make_mcqs(cfg, s, want)
            out += got
            if len(got) < len(want):
                short.append((u, len(got), len(want)))
        except AIError as e:
            failed.append(u)
            error = error or e
            if "limit" in str(e) or "refused" in str(e) or "not available" in str(e):
                failed += [x for x in units[i + 1:]]
                break
    if progress:
        progress(len(units), len(units), None)
    if not out:
        raise error or AIError("The AI reply had no usable MCQs. Please try again.")
    for n, q in enumerate(out, 1):
        q.number = f"MCQ{n}"
    return out, failed, short


def _fill_mcqs(cfg: AIConfig, s: Syllabus, blueprint: list[Question], avoid: list[str] = ()) -> list[Question]:
    """One request: the blueprint items that came back usable, keeping the blueprint's numbers."""
    items = [{"id": q.number, "unit": q.unit, "topic": q.topic, "bloom_level": q.bloom} for q in blueprint]
    user = (f"{_course(s)}\n\nWrite one multiple-choice question for each item below. Rules:\n"
            "- Each question tests the given topic at the given Bloom's level (1 recall, 2 understanding, "
            "3 application such as a small calculation or code output).\n"
            "- Exactly four options, one clearly correct, three plausible but wrong; no 'all of the above'.\n"
            "- Keep questions under 40 words and options under 15 words, no option letters inside options.\n"
            "- Put the correct answer in a random position. The answer is the letter A, B, C or D.\n"
            "- Items on the same topic must ask about different facts; never repeat a question.\n"
            + ("- These questions already exist, so ask something different: " + json.dumps(list(avoid)[:40]) + "\n"
               if avoid else "")
            + 'Answer as {"mcqs": [{"id": "...", "question": "...", "options": ["...", "...", "...", "..."], '
            '"answer": "A|B|C|D"}]}\n\nItems:\n' + json.dumps(items))
    try:
        data = extract_json(chat(cfg, SYSTEM, user))
    except ValueError as e:
        raise AIError("The AI reply could not be read. Please try again.") from e
    got = {str(m.get("id")): m for m in (data.get("mcqs", []) if isinstance(data, dict) else data or [])
           if isinstance(m, dict)}
    seen = {t.lower() for t in avoid}
    out: list[Question] = []
    for q in blueprint:
        m = got.get(q.number)
        if not m:
            continue
        opts = [re.sub(r"^\(?[A-Da-d][).:]\s+", "", _clean(o)) for o in (m.get("options") or [])]
        raw = re.sub(r"^\(?([A-Da-d])[).:]?(\s.*)?$", r"\1", _clean(m.get("answer"))).strip()
        ans = raw.upper() if len(raw) == 1 else ""
        if not ans:  # the answer given as the option's text
            ans = next(("ABCD"[i] for i, o in enumerate(opts) if o.lower() == raw.lower()), "")
        if len(opts) != 4 or len(set(o.lower() for o in opts)) != 4 or ans not in ("A", "B", "C", "D"):
            continue
        text = _clean(m.get("question"))
        if len(text.split()) < 4 or text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(replace(q, text=text, options=opts, answer=ans, source="ai"))
    return out


def make_mcqs(cfg: AIConfig, s: Syllabus, blueprint: list[Question], tries: int = 3) -> list[Question]:
    """Fill the MCQ blueprint (unit, topic, CO, level) with questions, four options and the answer.
    Items that come back unusable are asked for again (up to ``tries`` requests in all)."""
    done: dict[str, Question] = {}
    error: AIError | None = None
    for _ in range(tries):
        missing = [q for q in blueprint if q.number not in done]
        if not missing:
            break
        try:
            for q in _fill_mcqs(cfg, s, missing, [q.text for q in done.values()]):
                done[q.number] = q
        except AIError as e:
            error = e
            if "limit" in str(e) or "refused" in str(e) or "not available" in str(e):
                break
    out = [done[q.number] for q in blueprint if q.number in done]
    if not out:
        raise error or AIError("The AI reply had no usable MCQs. Please try again.")
    for i, q in enumerate(out, 1):
        q.number = f"MCQ{i}"
    return out


def reword(cfg: AIConfig, s: Syllabus, papers: list[Paper]) -> tuple[list[Paper], int]:
    """Ask for better wording of every question, keeping its unit, topic, level, marks and type.

    Returns the papers (each question replaced only when the model's version looks right) and how many
    questions were reworded."""
    got: dict[str, str] = {}
    errors = []
    for p in papers:  # one request per paper keeps each one inside the free tier's per-minute limit
        items = [{"id": f"{p.key}:{q.number}", "unit": q.unit, "topic": q.topic, "bloom_level": q.bloom,
                  "verbs": _VERB_HINT.get(q.bloom, ""), "marks": q.marks, "type": q.kind, "draft": q.text}
                 for q in p.questions]
        try:
            got.update(_reword_items(cfg, s, items))
        except AIError as e:
            errors.append(e)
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
        raise errors[0] if errors else AIError("The AI reply could not be used. The offline questions are kept.")
    return out, n


def _reword_items(cfg: AIConfig, s: Syllabus, items: list[dict]) -> dict[str, str]:
    user = (f"{_course(s)}\n\nRewrite each draft question below as a good university exam question. Rules:\n"
            "- Keep the same topic, unit and Bloom's level; start with a verb from the given verbs.\n"
            "- Fit the marks (a 5-7 mark question needs a few minutes of writing).\n"
            "- type Numerical: give a complete numerical problem with concrete values (keep the draft's data "
            "if it has any). type Coding: ask for a program, name the language, and say what it must do "
            "(input and output). type Theory: no numerical values and no program.\n"
            "- One or two sentences, under 60 words. No marks or labels in the text.\n"
            'Answer as {"questions": [{"id": "...", "text": "..."}]}\n\nDrafts:\n' + json.dumps(items))
    try:
        data = extract_json(chat(cfg, SYSTEM, user, max_tokens=6000))
    except ValueError as e:
        raise AIError("The AI reply could not be read. The offline questions are kept.") from e
    return {str(m.get("id")): _clean(m.get("text")) for m in
            (data.get("questions", []) if isinstance(data, dict) else data or []) if isinstance(m, dict)}


def clean_ocr(cfg: AIConfig, text: str) -> str:
    """Correct the misread words of a syllabus read from a picture, keeping its layout and content.
    Returns the corrected text, or raises AIError (the caller keeps the text it had)."""
    from .ocr import readable

    user = ("The syllabus below was read from a photo by OCR and has misread words (for example 'spocks' for "
            "'species', 'Moduie' for 'Module', '9' for 'to'). Correct the misread words only. Keep every line, "
            "heading, unit or module number, list and punctuation as it is; do not add, remove, summarise or "
            "reorder anything. Drop lines that are pure noise (random letters). If the course code and title "
            "appear (even garbled, e.g. in a table at the top), put them on the first line as 'CODE Title'.\n"
            'Answer as {"text": "..."}\n\nOCR text:\n' + text[:12000])
    try:
        data = extract_json(chat(cfg, "You correct OCR mistakes in Indian university syllabi. You answer with JSON "
                                      "only.", user, max_tokens=8000, temperature=0.0))
    except ValueError as e:
        raise AIError("The AI reply could not be read.") from e
    fixed = str(data.get("text", "") if isinstance(data, dict) else "").strip()
    if not fixed or not 0.5 <= len(fixed) / max(1, len(text)) <= 1.6 or readable(fixed) < readable(text) - 0.03:
        raise AIError("The AI correction did not look right, so the text as read is used.")
    return fixed


def write_cos(cfg: AIConfig, s: Syllabus, cos: list) -> list:
    """Better wording for each CO, keeping its units and Bloom level (the verb must stay at that level).
    A CO whose new wording is unusable keeps its old wording."""
    from .bloom import VERBS, classify
    from .model import CourseOutcome

    items = [{"id": c.id, "units": c.units, "bloom_level": c.bloom_level,
              "verbs": VERBS.get(c.bloom_level, [])[:12], "draft": c.statement} for c in cos]
    user = (f"{_course(s)}\n\nWrite one Course Outcome (CO) for each item, for an NBA course file. Rules:\n"
            "- Start with ONE measurable action verb from the item's verbs (it sets the Bloom's level).\n"
            "- Cover the main topics of the item's units, in the syllabus's own terms; one sentence, 15 to 35 words.\n"
            "- No 'students will be able to', no 'understand', 'know' or 'learn'.\n"
            'Answer as {"cos": [{"id": "...", "text": "..."}]}\n\nItems:\n' + json.dumps(items))
    try:
        data = extract_json(chat(cfg, SYSTEM, user, temperature=0.3))
    except ValueError as e:
        raise AIError("The AI reply could not be read. The COs are unchanged.") from e
    got = {str(m.get("id")): _clean(m.get("text")) for m in
           (data.get("cos", []) if isinstance(data, dict) else data or []) if isinstance(m, dict)}
    out, n = [], 0
    for c in cos:
        t = got.get(c.id, "").rstrip(".") + "."
        lvl = classify(t).level
        if 8 <= len(t.split()) <= 45 and abs(lvl - c.bloom_level) <= 1 and lvl:
            out.append(CourseOutcome.make(c.id, t, list(c.units)))
            n += 1
        else:
            out.append(c)
    if n == 0:
        raise AIError("The AI's COs could not be used. The COs are unchanged.")
    return out


def lecture_titles(cfg: AIConfig, s: Syllabus, counts: dict[int, int], progress=None) -> dict[int, list[str]]:
    """Exactly counts[unit] lecture titles for each unit, in teaching order, one request per unit.
    Units the AI could not do are left out of the result (the caller keeps its own plan for them)."""
    out: dict[int, list[str]] = {}
    units = [u for u in s.units if counts.get(u.number)]
    for i, u in enumerate(units):
        if progress:
            progress(i, len(units), u.number)
        k = counts[u.number]
        user = (f"Course: {s.code} {s.title}\nUnit {u.number}: {u.title}\nTopics: {(u.body or '; '.join(u.topics))[:1500]}\n\n"
                f"Make a lecture plan for this unit with exactly {k} lectures of about one hour, in teaching order. "
                "Cover every topic of the unit; split big topics over several lectures, and give each lecture a "
                "specific title (3 to 14 words) saying what is taught, e.g. 'Dijkstra's algorithm: working and a "
                "solved example' or 'Soil pollution: causes, effects and control'; never a bare word such as "
                "'Wind' or 'Water'. Use the last lecture for revision only if there is room. No numbering.\n"
                'Answer as {"lectures": ["...", "..."]}')
        try:
            data = extract_json(chat(cfg, SYSTEM, user, max_tokens=3000, temperature=0.3))
            titles = [_clean(t) for t in (data.get("lectures", []) if isinstance(data, dict) else data or [])]
            titles = [re.sub(r"^(lecture\s*)?\d+\s*[.:)-]\s*", "", t, flags=re.I) for t in titles if t]
            titles = [t for t in titles if 2 <= len(t.split()) <= 25]
            if len(titles) >= k:
                out[u.number] = titles[:k]
            elif len(titles) >= max(1, k - 2):
                out[u.number] = titles + [f"Unit {u.number} revision, problem solving and doubt clearing"] * (k - len(titles))
        except (AIError, ValueError) as e:
            if "limit" in str(e) or "refused" in str(e) or "not available" in str(e):
                break
    if progress:
        progress(len(units), len(units), None)
    if not out:
        raise AIError("The AI could not make the lecture plan this time. The plan is unchanged.")
    return out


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
