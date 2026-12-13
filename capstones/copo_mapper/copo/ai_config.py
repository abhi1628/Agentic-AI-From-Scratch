"""The shared AI key for MCQs and AI-worded questions, MASKED (see keymask.py).

Paste the masked key between the quotes of MASKED_KEY (it starts with "copo1:"). Make it with
``python -m copo mask-key`` or the web app's mask page; never paste the plain key here.
A GitHub Actions secret named AI_API_KEY, if set, takes the place of this value when the web app is built.

BASE_URL and MODEL work with any OpenAI-compatible service. The defaults are Groq's.
"""

MASKED_KEY = "copo1:o0FhcjFyfQx4VBVYanIFCycceO7U0LTk7_LY1ba3mJ6Q3YyHv15Bb0tDGABZVw1wHlFQZBpIOyQ"
BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "llama-3.3-70b-versatile"
