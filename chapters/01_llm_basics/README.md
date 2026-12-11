# Chapter 1: LLM basics

An agent is only as good as your understanding of the model inside it. This chapter covers the four
ideas you need before writing any agent code: tokens, next-token prediction, sampling, and the chat
format that every provider uses.

```mermaid
flowchart LR
    A["Text: 'Design a stack'"] --> B[Tokenizer]
    B --> C["Token ids: 23, 905, 64, 9876"]
    C --> D[Transformer]
    D --> E["Scores (logits) for every token in the vocabulary"]
    E --> F["Softmax + temperature, top-k, top-p"]
    F --> G[Next token]
    G -->|append and repeat| C
```

## 1. Tokens

Models never see characters or words. They see token ids from a fixed vocabulary of roughly
32,000 to 200,000 entries. Almost all current models build that vocabulary with **byte-pair
encoding** (BPE): start with the 256 possible bytes, then repeatedly merge the most frequent
adjacent pair into a new token.

[`bpe_tokenizer.py`](bpe_tokenizer.py) implements it in about 70 lines. Run it:

```text
$ python bpe_tokenizer.py
'the agents design tools': 23 bytes -> 6 tokens: ['t', 'h', 'e', ' agents', ' design', ' tools']
'the designers redesign toolkits': 31 bytes -> 17 tokens: ['t', 'h', 'e', ' designer', 's', ' ', 'r', 'e', 'd', 'es', ...]
```

Words seen often in training become one token. New words split into many. Notice that `' the'`
with a leading space and `'the'` at the start of the text are different tokens. Three practical
consequences:

- **Cost and limits are counted in tokens.** English averages about 4 characters per token. Hindi,
  code, numbers and tables usually take more tokens per character.
- **Models are weak at character-level tasks** (counting letters, reversing strings), because they
  never see the characters. Give them a tool instead (chapter 4).
- **The context window** (for example 128k tokens) is the most the model can read at once: system
  prompt, conversation, tool results and its own reply together.

## 2. Next-token prediction

A language model is a function from a sequence of tokens to a score for every possible next token.
Generation is a loop: predict, pick a token, append it, predict again. Everything an LLM does,
including writing JSON or deciding to call a tool, is this loop. An agent is a second loop wrapped
around the first one.

## 3. Sampling

[`sampling.py`](sampling.py) turns scores into a choice:

```text
$ python sampling.py
T=0.2: Apply=0.91  Explain=0.07  Design=0.01  Analyze=0.00  banana=0.00
T=1.0: Apply=0.43  Explain=0.26  Design=0.17  Analyze=0.13  banana=0.01
T=2.0: Apply=0.32  Explain=0.25  Design=0.21  Analyze=0.18  banana=0.04
```

| Setting | What it does | Use it for |
|---|---|---|
| temperature 0 | always the top token (deterministic in practice) | agents, JSON, grading, mapping |
| temperature 0.7 to 1 | varied wording | brainstorming, drafting |
| top-k | keep only the k most likely tokens | limiting nonsense at high temperature |
| top-p (nucleus) | keep the smallest set with total probability p | the usual alternative to top-k |

Every agent in this repository uses temperature 0. Reproducibility matters more than creativity when
a model is choosing actions.

## 4. The chat format

Chat models are trained on conversations made of **messages with roles**:

- `system`: standing instructions (persona, rules, output format)
- `user`: the person's turn
- `assistant`: the model's turn, which may contain tool calls (chapter 2)
- `tool`: the result of a tool call, sent back to the model

[`raw_http_call.py`](raw_http_call.py) shows the raw HTTP request for Ollama, an OpenAI-compatible
server and Anthropic. They differ only in details: the URL, the auth header, and where the system
prompt goes. [`agentcore/llm.py`](../../agentcore/llm.py) hides those differences behind one method:

```python
from agentcore import get_llm, Message

llm = get_llm("ollama", "qwen3:8b")          # or "openai", "anthropic", "mock"
reply = llm.chat([Message.system("Be brief."), Message.user("What is an agent?")])
print(reply.text, reply.usage)
```

The model is **stateless**: it remembers nothing between calls. A "conversation" is you sending the
whole message list every time. Memory (chapter 5) is just deciding what to put in that list.

## Choosing a model

| Option | Cost | Good for | Setup |
|---|---|---|---|
| Ollama with `qwen3:8b` or `llama3.1:8b` | free, runs on a laptop with 8 to 16 GB RAM | learning, privacy, offline use | install from ollama.com, then `ollama pull qwen3:8b` |
| Ollama with `qwen3:4b` or `llama3.2:3b` | free, runs on modest hardware | quick experiments | `ollama pull qwen3:4b` |
| OpenAI-compatible API (OpenAI, Groq, OpenRouter, Gemini) | pay per token, some free tiers | stronger reasoning | set `OPENAI_BASE_URL`, `OPENAI_API_KEY` |
| Anthropic API | pay per token | strong tool use and long documents | set `ANTHROPIC_API_KEY` |

Model names change often; check the provider's model list for current names.

## Run it

```bash
python chapters/01_llm_basics/demo.py                                   # mock model, offline
AFS_PROVIDER=ollama AFS_MODEL=qwen3:8b python chapters/01_llm_basics/demo.py
```

## Exercises

1. Train the BPE tokenizer on a page of your own syllabus. Which words become single tokens after 200 merges?
2. Add a `max_tokens` limit to `raw_http_call.py` and observe the `stop_reason` / `done_reason` field.
3. Send the same question five times at temperature 1.0, then at 0. Compare the answers.
4. Estimate how many tokens a 40-page syllabus PDF needs. Does it fit in an 8k-context local model?
