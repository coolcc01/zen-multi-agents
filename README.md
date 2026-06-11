# zen-multi-agents

Current release: `v1.1`

`zen-multi-agents` is a small multi-agent coordination prototype for running local LLM workers and CLI-based coding agents behind one terminal interface.

The project is intentionally lightweight. It does not try to replace a full agent framework. Its current focus is:

- route a user message to one or more agents,
- keep a shared conversation history,
- let agent replies hand work to another agent through explicit `@agent` mentions,
- persist queued tasks and history across restarts,
- integrate local LLM endpoints and external CLI tools such as Codex, Gemini CLI, and Claude Code.

## Status

This is an early project. It is useful for local experimentation and controlled workflows, but it should not yet be treated as a hardened automation platform.

`v1.1` focuses on operational reliability for controlled local tests:

- persistent task queue and restart recovery,
- stricter handoff parsing to avoid accidental agent loops,
- bounded recent-context injection for follow-up routing,
- OpenAI-compatible router support for local GPT-OSS endpoints,
- Codex CLI `exec` / `exec resume` support,
- regression tests for routing, queueing, and handoff behavior.

Known areas that still need work:

- tool execution needs a stricter safety policy,
- the terminal UI is basic,
- there is no web dashboard yet,
- test coverage is still mostly smoke tests and manual scripts,
- long-running and remote agent workflows need more operational hardening.

## Architecture

The system has four main parts:

- `main.py`: terminal application and task queue runner.
- `core/router.py`: routes messages by explicit `@agent` mention first, then by local LLM routing when no mention exists.
- `core/state.py`: stores messages and task queue state in `data/history.json`.
- `agents/`: adapters for CLI agents and local LLM HTTP endpoints.

Message flow:

1. The user sends a message.
2. The router selects target agents.
3. The message is stored and queued as one task per target agent.
4. The queue runner invokes each agent.
5. If an agent reply contains explicit mentions such as `@gemma`, those targets are queued as the next handoff.

Only explicit mentions in agent replies create follow-up tasks. This avoids uncontrolled semantic routing loops.

## Configured Agents

The default `config.yaml` includes:

- `codex`: OpenAI Codex CLI, configured for non-interactive execution through `codex exec`.
- `claude`: Claude Code CLI.
- `gemini`: Gemini CLI.
- `qwen`: local Qwen endpoint.
- `gemma`: local Gemma 4 endpoint.
- `gpt-oss`: local GPT-OSS 20B endpoint, currently the preferred local worker for tool-calling tests.

Codex can be bound to an existing session with:

```yaml
agents:
  codex:
    resume_id: "<optional-codex-session-id>"
```

When `resume_id` is set, Codex calls are built as:

```bash
codex exec resume <session_id> "<prompt>"
```

Without `resume_id`, Codex calls are built as:

```bash
codex exec "<prompt>"
```

## Requirements

Python packages:

```bash
python -m pip install -r requirements.txt
```

Optional system packages are needed only for OCR and document workflows:

```bash
# macOS example
brew install tesseract tesseract-lang
```

CLI agents are optional but must be installed and authenticated if enabled in `config.yaml`:

```bash
codex --help
gemini --help
claude --help
```

Local LLM endpoints must be reachable from the host running this project.

## Running

Start the terminal app:

```bash
python main.py
```

Common commands:

```text
@codex review this file
@qwen summarize the latest discussion
@gpt-oss use tools to inspect the current directory
@all compare these options
/status
/history
/help
/quit
```

Messages without an explicit `@agent` mention are routed by the configured local router model.
The default router uses the local GPT-OSS endpoint because it is fast and reliable for short JSON routing decisions. Recent conversation context is included so follow-up messages such as "continue", "check that too", or "那剛才那個呢" can be routed to the agent that owns the current thread.

## Configuration

Edit `config.yaml` to add, remove, or change agents.

Local LLM example:

```yaml
local_agents:
  gpt-oss:
    display_name: "GPT-OSS 20B (Local)"
    base_url: "http://10.0.0.34:11439"
    model: "gpt-oss-20b-local"
    description: "Local GPT-OSS 20B worker with observed tool-calling support"
```

OpenAI-compatible local endpoints should expose:

```text
/v1/models
/v1/chat/completions
```

Ollama-compatible endpoints should expose:

```text
/api/tags
/api/chat
```

The local LLM adapter will try Ollama first, then OpenAI-compatible mode.

## Task Queue and Persistence

Runtime state is saved to:

```text
data/history.json
```

The file stores:

- conversation messages,
- queued/running/done/error task records,
- task reply IDs and timestamps.

If the app stops while a task is marked `running`, the next startup moves it back to `queued` so it can be retried manually by continuing queue processing.

## Tool Calling

Local LLM agents receive the tool schema from `core/tools.py`. Current tools include file reading, directory listing, grep search, Python execution, URL reading, PDF reading, OCR, SQLite SELECT queries, web search, shell command execution, and chat history lookup.

This is useful for local experiments, but it is not yet a secure production policy. Do not expose this app to untrusted users or untrusted prompts until the tool safety layer is tightened.

## Development Checks

Basic syntax check:

```bash
python -m compileall -q agents core main.py test_*.py tests
```

Run the automated queue and handoff regression tests:

```bash
pytest -q
```

The repository also contains older manual smoke-test scripts under `test_*.py`.

## Chinese Note

這是一個輕量的多 agent 協作原型，目標是讓使用者透過單一終端入口，把任務路由給本地 LLM 或 Codex/Gemini/Claude 等 CLI agent。現階段可用於受控環境測試，但工具安全層與 UI 仍需要後續完善。
