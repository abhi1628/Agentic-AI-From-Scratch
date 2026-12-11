# Chapter 2: Structured output and function calling

Agents need models to produce data, not prose: a tool name and its arguments, a list of COs, a
mapping matrix. This chapter builds the two pieces that make that reliable.

```mermaid
sequenceDiagram
    participant App
    participant Model
    App->>Model: system prompt with tool schemas + user question
    Model-->>App: {"tool": "grade", "arguments": {"percentage": 72.5}}
    App->>App: extract JSON, validate against schema
    alt invalid
        App->>Model: "That output was invalid: missing 'percentage'. Try again."
        Model-->>App: corrected JSON
    end
    App->>App: run grade(percentage=72.5) -> "A"
```

## 1. Getting JSON out of a model

Even when you ask for "JSON only", small models wrap it in code fences, add a sentence before it,
leave trailing commas or use Python's single quotes. [`agentcore/parsing.py`](../../agentcore/parsing.py)
handles all of these with `extract_json`:

1. Strip a ```` ```json ```` fence if present.
2. Try `json.loads` on the whole text.
3. Otherwise find the first `{` or `[` and scan forward to its matching bracket (respecting strings).
4. If that fails, repair common mistakes (trailing commas, single quotes, `True`/`None`) and retry.

Provider "JSON mode" (`format: "json"` in Ollama, `response_format` in OpenAI) helps, but you still
need the parser: JSON mode guarantees syntax, not the shape you asked for.

## 2. Validate, then retry with the error

`ask_json(llm, prompt, schema=..., check=...)` adds the loop that makes structured output dependable:

- validate the parsed value against a small JSON schema (required keys, types, enums);
- run an optional `check` function for rules a schema cannot express;
- on failure, append the model's reply and the exact error to the conversation and ask again.

Models are good at fixing a specific error message. "Missing required argument 'bloom_level'" gets
a correct reply far more often than "try again". The CO-PO mapper uses `check` to require one entry
per outcome, levels in 0..3, and a real justification for every non-zero cell.

## 3. Function calling by hand

A tool is a **name**, a **description** and a **JSON schema** for its arguments. The `@tool`
decorator in [`agentcore/tools.py`](../../agentcore/tools.py) reads all three from an ordinary
function's name, docstring and type hints:

```python
@tool
def grade(percentage: float) -> str:
    """Return the letter grade for a percentage on a 10-point scale.

    percentage: score from 0 to 100
    """
```

becomes

```json
{"name": "grade",
 "description": "Return the letter grade for a percentage on a 10-point scale.",
 "parameters": {"type": "object",
                "properties": {"percentage": {"type": "number", "description": "score from 0 to 100"}},
                "required": ["percentage"]}}
```

[`function_calling_by_hand.py`](function_calling_by_hand.py) puts the schemas in the system prompt,
asks for `{"tool": ..., "arguments": ...}`, parses, validates and runs the call. That is all
"function calling" is.

**Native function calling** moves this into the provider: you pass `tools=[...]` and the reply comes
back with a structured `tool_calls` field instead of text. `LLM.chat(messages, tools=specs)` uses the
native form for Ollama, OpenAI-compatible servers and Anthropic, and converts each provider's format
into one `ToolCall(name, arguments, id)` type.

## Design rules for tools

- **Descriptions are prompts.** The model chooses tools by reading them. Say what the tool does,
  when to use it, and the units of each argument.
- **Errors are results.** `Tool.run` never raises; it returns `"ERROR: ..."` text so the model can
  read the problem and correct its call on the next step.
- **Coerce gently.** Small models send `"42"` for `42`. `coerce_args` converts numeric strings when
  the schema expects a number, before validation.
- **Few, distinct tools** beat many overlapping ones. Two tools with similar descriptions confuse models.

## Run it

```bash
python chapters/02_structured_output/demo.py
python chapters/02_structured_output/function_calling_by_hand.py
```

## Exercises

1. Write a `check` function that rejects a CO whose first word is "Understand", and use it with `ask_json`.
2. Add `Literal["theory", "lab", "project"]` to a tool argument and inspect the generated `enum`.
3. Ask a local model for JSON with and without `json_mode=True`. How often does each parse on the first try?
4. Extend `validate_args` to check `minimum` and `maximum` for numbers.
