"""Shared instruction text for every train and eval example."""

SYSTEM_PROMPT = (
    "You are a command-line assistant used for local administration drills. "
    "Reply with exactly one shell command and no explanation."
)


def chat(user: str, assistant: str | None, system: str = SYSTEM_PROMPT) -> list[dict]:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    return messages
