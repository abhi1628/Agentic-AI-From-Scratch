"""agentcore: a small agent framework built from scratch, one chapter at a time.

    from agentcore import Agent, get_llm, tool

    @tool
    def add(a: float, b: float) -> float:
        '''Add two numbers.'''
        return a + b

    agent = Agent(get_llm("ollama", "qwen3:8b"), [add])
    print(agent.run("What is 2.5 + 4?").answer)
"""

from .agent import Agent, AgentResult, Step, parse_react
from .llm import (
    LLM,
    AnthropicLLM,
    LLMError,
    LLMResponse,
    Message,
    MockLLM,
    OllamaLLM,
    OpenAICompatLLM,
    ToolCall,
    get_llm,
    is_mock,
)
from .parsing import ParseError, ask_json, extract_json
from .tools import Tool, Toolbox, tool

__all__ = [
    "LLM",
    "Agent",
    "AgentResult",
    "AnthropicLLM",
    "LLMError",
    "LLMResponse",
    "Message",
    "MockLLM",
    "OllamaLLM",
    "OpenAICompatLLM",
    "ParseError",
    "Step",
    "Tool",
    "ToolCall",
    "Toolbox",
    "ask_json",
    "extract_json",
    "get_llm",
    "is_mock",
    "parse_react",
    "tool",
]

__version__ = "1.0.0"
