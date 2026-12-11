"""Chapter 1 demo: tokens, sampling, and one chat call through agentcore."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import demo_llm, heading  # noqa: E402
from bpe_tokenizer import decode, encode, train_bpe, vocab  # noqa: E402
from sampling import softmax  # noqa: E402

from agentcore import Message  # noqa: E402

heading("1. Tokens")
corpus = "the agent uses tools. the agents use tools to act. the agent observes and acts. " * 30
merges = train_bpe(corpus, 40)
ids = encode("the agents act", merges)
print("'the agents act' ->", [vocab(merges)[i].decode() for i in ids], f"({len(ids)} tokens)")
assert decode(ids, merges) == "the agents act"

heading("2. Temperature")
for t in (0.1, 1.0):
    print(f"T={t}:", [round(p, 2) for p in softmax([3.0, 2.0, 1.0], t)])

heading("3. A chat call")
llm = demo_llm(["An AI agent is a program that uses a model to decide which actions to take, takes them, and repeats until the goal is met."])
messages = [Message.system("You are a concise teaching assistant."), Message.user("In one sentence, what is an AI agent?")]
reply = llm.chat(messages)
print(reply.text)
print(f"tokens: {reply.usage.input_tokens} in, {reply.usage.output_tokens} out")
