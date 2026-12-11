"""Chapter 2 demo: JSON extraction, schema validation with retries, and hand-made function calling."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import demo_llm, heading, using_mock  # noqa: E402
from function_calling_by_hand import call_by_hand, convert_marks, grade  # noqa: E402

from agentcore import ask_json, extract_json  # noqa: E402

heading("1. Rescuing JSON from messy output")
for messy in ['```json\n{"co": "CO1", "level": 3}\n```', "Here it is: {'co': 'CO1', 'level': 3,}", 'The answer: {"co": "CO1", "level": 3} ok?']:
    print(f"{messy!r:58} -> {extract_json(messy)}")

heading("2. Validate and retry")
schema = {
    "type": "object",
    "properties": {"verb": {"type": "string"}, "bloom_level": {"type": "integer"}},
    "required": ["verb", "bloom_level"],
}
llm = demo_llm(['{"verb": "Design"}', '{"verb": "Design", "bloom_level": 6}'])
data = ask_json(llm, "What is the main verb and Bloom level (1-6) of: 'Design a hash table for a spell checker'?", schema=schema)
print("validated:", data, f"after {llm.calls} call(s)")
if using_mock():
    print("the first reply was missing bloom_level; the error was sent back and the model fixed it")

heading("3. Function calling by hand")
llm = demo_llm(['{"tool": "grade", "arguments": {"percentage": 72.5}}'])
print("result:", call_by_hand(llm, "What grade is 72.5%?", [convert_marks, grade]))
print("\nthe schema the model saw for grade():", grade.spec)
