"""Operator command loop: one episode serves a sequence of human commands.

`wait_for_command` blocks until the operator submits the next line and returns it;
`reply` shows the agent's answer to the operator. An integration supplies the
`OperatorChannel` that connects these tools to its console. The tools do not move the
robot and never read hidden state.
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable

from uni_robot_agent.context.prompt import PromptContribution
from uni_robot_agent.execution.scheduler import ToolExecutionPolicy
from uni_robot_agent.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

NAMES = ("wait_for_command", "reply")
END_COMMAND = "/end"


class OperatorChannel:
    """Thread-safe queue of operator commands plus a reply callback."""

    def __init__(self, on_reply: Callable[[str], None] | None = None):
        self._commands: queue.Queue[str] = queue.Queue()
        self._on_reply = on_reply or (lambda text: print(f"\nagent> {text}\n", flush=True))
        self.waiting = threading.Event()

    def submit(self, text: str) -> None:
        self._commands.put(text)

    def next(self, timeout_s: float | None) -> str | None:
        self.waiting.set()
        try:
            return self._commands.get(timeout=timeout_s)
        except queue.Empty:
            return None
        finally:
            self.waiting.clear()

    def reply(self, text: str) -> None:
        self._on_reply(text)


def tool_policies():
    # Waiting is not a world action; it must not hold the robot's exclusive resource.
    return {"wait_for_command": ToolExecutionPolicy(resource_key="operator", concurrency="exclusive"),
            "reply": ToolExecutionPolicy(resource_key="operator", concurrency="exclusive")}


SPECS = [
    ToolSpec("wait_for_command",
             "Wait for the operator's next command and return its text. Call it when you have finished "
             "the previous command. If the text is '/end', call finish. If it times out, call it again.",
             schema({"timeout_s": {"type": "integer", "minimum": 10, "maximum": 600, "default": 300}}),
             readonly=True),
    ToolSpec("reply",
             "Show a short message to the operator: the result of a command, a refusal and its reason, "
             "or a clarifying question.",
             schema({"text": {"type": "string", "minLength": 1, "maxLength": 2000}}, ("text",)),
             readonly=True),
]


class OperatorTools(ToolProvider):
    provider_id = "operator"

    def __init__(self, channel: OperatorChannel):
        self.channel = channel

    @property
    def prompt_contributions(self):
        return (PromptContribution(system=(
            "You serve a human operator in a command loop: call wait_for_command, carry out that one "
            "command with the robot tools, report the result with reply, then call wait_for_command "
            f"again. Call finish only after the operator sends '{END_COMMAND}'. Never act without a command."
        ), source="tools/operator"),)

    def get_tools(self):
        return bind_tools(SPECS, provider_id=self.provider_id,
                          handlers={"wait_for_command": self.wait_for_command, "reply": self.reply})

    def wait_for_command(self, timeout_s=300):
        text = self.channel.next(timeout_s)
        if text is None:
            return ToolOutput(extra={"command": None, "timed_out": True})
        return ToolOutput(extra={"command": text, "end": text.strip() == END_COMMAND})

    def reply(self, text):
        self.channel.reply(text)
        return ToolOutput(extra={"shown": True})
