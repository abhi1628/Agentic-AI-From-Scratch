"""Read a syllabus from a photo or a scanned PDF, inside the teacher's browser.

Text recognition runs with Tesseract.js (and pdf.js for scanned PDFs) in the browser tab. The page
downloads the libraries and the English model once (about 6 MB, then cached); the image itself is
never sent anywhere. The recognised text goes through the same syllabus reader as a pasted syllabus,
and the teacher can correct the units table afterwards.

This module only builds the job and the Streamlit component; it has no effect outside the app.
"""

from __future__ import annotations

import base64
import hashlib
import re

# Where the browser fetches the OCR libraries from (public npm packages served by jsDelivr).
CDN = "https://cdn.jsdelivr.net/npm"
LIBS = {
    "tesseract": f"{CDN}/tesseract.js@7.0.0/dist/tesseract.min.js",
    "worker": f"{CDN}/tesseract.js@7.0.0/dist/worker.min.js",
    "core": f"{CDN}/tesseract.js-core@7.0.0",
    "lang": f"{CDN}/@tesseract.js-data/eng@1.0.0/4.0.0_best_int",
    "pdfjs": f"{CDN}/pdfjs-dist@6.5.438",
}
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp"]
MAX_PDF_PAGES = 12
MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "bmp": "image/bmp",
        "pdf": "application/pdf"}


def needs_ocr(name: str, extracted_text: str = "") -> bool:
    """Photos always; PDFs only when they hold (almost) no text, i.e. they are scans."""
    ext = name.rsplit(".", 1)[-1].lower()
    if ext in IMAGE_TYPES:
        return True
    return ext == "pdf" and len(extracted_text.split()) < 25


def make_job(files: list[tuple[str, bytes]], libs: dict[str, str] | None = None) -> dict:
    """An OCR job for one scanned PDF or one or more photos (pages in the order given)."""
    first = files[0][0].rsplit(".", 1)[-1].lower()
    digest = hashlib.sha1(b"".join(d for _, d in files)).hexdigest()[:16]
    return {
        "id": digest,
        "names": [n for n, _ in files],
        "kind": "pdf" if first == "pdf" else "image",
        "images": [{"mime": MIME.get(n.rsplit(".", 1)[-1].lower(), "image/png"), "b64": base64.b64encode(d).decode("ascii")}
                   for n, d in files],
        "maxPages": MAX_PDF_PAGES,
        "libs": libs or LIBS,
    }


_WORD = re.compile(r"[A-Za-z]+")
_VOWEL = re.compile(r"[aeiouyAEIOUY]")


def readable(text: str) -> float:
    """Share of words that look like real words (0..1). OCR of a blurred or tiny picture gives short
    vowel-less fragments and random capitals ("os ma Clete 8 ey YS sow Sr oR"); syllabus text is
    mostly longer words. 0.6 or more reads as text."""
    words = _WORD.findall(text)
    if not words:
        return 0.0
    good = sum(1 for w in words if (len(w) >= 4 and _VOWEL.search(w) and (w.islower() or w.istitle() or w.isupper()))
               or w.lower() in _SHORT)
    return good / len(words)


_SHORT = set("a an and are as at be by for in is it of on or the to its use ai io ip os db oop sql c".split())


def tidy(text: str) -> str:
    """Undo typical OCR artefacts before the syllabus reader sees the text."""
    text = text.replace("—", "-").replace("|", "I" if False else "|")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words hyphenated across lines
    text = re.sub(r"^\s*[•●▪*=«»+~·■□➢►✓-]+\s+", "", text, flags=re.M)  # bullets (and what OCR makes of them)
    text = re.sub(r"^\s*[•●▪«»■□➢►✓]\s*", "", text, flags=re.M)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


CSS = """
.ocr { font-family: inherit; padding: 0.7rem 0.9rem; border: 1px solid #d6dde8; border-radius: 8px;
       background: #f7f9fc; color: #1c2430; }
.ocr .msg { margin: 0 0 0.45rem 0; font-size: 0.95rem; }
.ocr .track { height: 8px; background: #e2e8f0; border-radius: 4px; overflow: hidden; }
.ocr .fill { height: 100%; width: 0%; background: #1f3a5f; border-radius: 4px; transition: width .4s; }
.ocr .note { margin: 0.45rem 0 0 0; font-size: 0.8rem; color: #6b7480; }
"""

HTML = """
<div class="ocr">
  <p class="msg">Preparing to read the text...</p>
  <div class="track"><div class="fill"></div></div>
  <p class="note">The picture is read inside this browser and is not uploaded anywhere.</p>
</div>
"""

JS = r"""
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const box = parentElement.querySelector(".ocr");
  if (!data || !data.id) { if (box) box.style.display = "none"; return; }
  const all = (window.__copoOcr = window.__copoOcr || {});
  let job = all[data.id];
  const show = (msg, pct) => {
    const b = job.box;
    if (!b) return;
    b.querySelector(".msg").textContent = msg;
    b.querySelector(".fill").style.width = Math.max(3, Math.min(100, pct)) + "%";
  };
  if (job) { job.box = box; show(job.msg, job.pct); return; }
  job = all[data.id] = { box, msg: "Preparing to read the text...", pct: 3 };
  const say = (msg, pct) => { job.msg = msg; job.pct = pct; show(msg, pct); };
  const libs = data.libs;
  const loadScript = (src) => new Promise((ok, bad) => {
    if (window.Tesseract) return ok();
    const s = document.createElement("script");
    s.src = src; s.onload = ok; s.onerror = () => bad(new Error("could not load the text reader (check the internet connection)"));
    document.head.appendChild(s);
  });
  const bytes = () => Uint8Array.from(atob(data.images[0].b64), (c) => c.charCodeAt(0));

  (async () => {
    try {
      say("Getting the text reader ready (only slow the first time)...", 5);
      await loadScript(libs.tesseract);
      let pages = [];
      if (data.kind === "pdf") {
        say("Opening the scanned PDF...", 10);
        const pdfjs = await import(libs.pdfjs + "/build/pdf.min.mjs");
        pdfjs.GlobalWorkerOptions.workerSrc = libs.pdfjs + "/build/pdf.worker.min.mjs";
        const doc = await pdfjs.getDocument({ data: bytes() }).promise;
        const n = Math.min(doc.numPages, data.maxPages || 12);
        for (let i = 1; i <= n; i++) {
          const page = await doc.getPage(i);
          const view = page.getViewport({ scale: 2 });
          const canvas = document.createElement("canvas");
          canvas.width = view.width; canvas.height = view.height;
          await page.render({ canvasContext: canvas.getContext("2d"), viewport: view, canvas }).promise;
          pages.push(canvas);
        }
      } else {
        // Small pictures (screenshots, WhatsApp images) read badly: enlarge them so the letters are
        // about 30-40 pixels tall, the size the reader works best at.
        say("Preparing the picture...", 12);
        for (const im of data.images) {
          const img = new Image();
          await new Promise((ok, bad) => { img.onload = ok; img.onerror = () => bad(new Error("not a picture")); img.src = "data:" + im.mime + ";base64," + im.b64; });
          const k = Math.min(4, Math.max(1, 2400 / Math.max(1, img.naturalWidth)));
          const canvas = document.createElement("canvas");
          canvas.width = Math.round(img.naturalWidth * k); canvas.height = Math.round(img.naturalHeight * k);
          const ctx = canvas.getContext("2d");
          ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height);  // transparent PNGs
          ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
          pages.push(canvas);
        }
      }
      let current = 0;
      const worker = await Tesseract.createWorker("eng", 1, {
        workerPath: libs.worker, corePath: libs.core, langPath: libs.lang,
        logger: (m) => {
          if (m.status === "recognizing text") {
            const done = (current + m.progress) / pages.length;
            say(pages.length > 1 ? `Reading page ${current + 1} of ${pages.length}...` : "Reading the text...",
                15 + 83 * done);
          } else if (m.status && m.status.includes("load")) {
            say("Getting the text reader ready (only slow the first time)...", 8 + 6 * (m.progress || 0));
          }
        },
      });
      const parts = [];
      let conf = 0;
      for (current = 0; current < pages.length; current++) {
        const { data: out } = await worker.recognize(pages[current]);
        parts.push(out.text);
        conf += (out.confidence || 0) / pages.length;
      }
      await worker.terminate();
      say("Done. The text is being read into units.", 100);
      job.done = true;
      setTriggerValue("text", { id: data.id, text: parts.join("\n\n"), confidence: Math.round(conf) });
    } catch (err) {
      say("Could not read this file: " + (err && err.message ? err.message : err), 100);
      setTriggerValue("text", { id: data.id, error: String(err && err.message ? err.message : err) });
    }
  })();
}
"""

_component = None


def reader():
    """The Streamlit component (created once per session)."""
    global _component
    if _component is None:
        import streamlit as st

        _component = st.components.v2.component("copo_ocr", html=HTML, css=CSS, js=JS)
    return _component
