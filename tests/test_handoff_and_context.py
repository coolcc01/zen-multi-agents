import asyncio

from main import MultiAgentApp
from core.router import Router
from core.state import ConversationState


class FakeRouter:
    def __init__(self, agent_names, semantic_routes=None):
        self.agent_names = agent_names
        self.semantic_routes = semantic_routes or {}

    def regex_route(self, content):
        mentions = Router.MENTION_PATTERN.findall(content)
        if not mentions:
            return []
        if "all" in mentions:
            return list(self.agent_names)
        return [name for name in mentions if name in self.agent_names]

    async def route(self, message, context_messages=None):
        targets = self.regex_route(message.content)
        if targets:
            return targets
        for marker, routed_targets in self.semantic_routes.items():
            if marker in message.content:
                return routed_targets
        return []


class FakeAgent:
    def __init__(self, name, response):
        self.name = name
        self.display_name = name
        self.cli_command = "fake"
        self._available = True
        self.response = response
        self.seen_histories = []

    async def is_available(self):
        return True

    async def handle_message(self, message, history=None, global_state=None):
        self.seen_histories.append(list(history or []))
        return message.create_reply(sender=self.name, content=self.response)


def build_app(tmp_path, agents, semantic_routes=None, handoff_context_messages=8):
    app = MultiAgentApp.__new__(MultiAgentApp)
    app.config = {
        "system": {
            "queue_max_steps": 10,
            "handoff_context_messages": handoff_context_messages,
        }
    }
    app.queue_max_steps = 10
    app.handoff_context_messages = handoff_context_messages
    app.agents = agents
    app.router = FakeRouter(list(agents), semantic_routes=semantic_routes)
    app.state = ConversationState(save_file=tmp_path / "history.json")
    return app


def run(coro):
    return asyncio.run(coro)


def test_directive_mention_relay_runs_next_agent(tmp_path):
    app = build_app(
        tmp_path,
        {
            "qwen": FakeAgent("qwen", "我完成第一段，請 @gemma 補充並結束。"),
            "gemma": FakeAgent("gemma", "FINAL_DECISION"),
        },
    )

    run(app.process_user_input("@qwen 開始"))

    assert [task.target_agent for task in app.state.tasks] == ["qwen", "gemma"]
    assert [task.status.value for task in app.state.tasks] == ["done", "done"]
    assert len(app.state.get_queued_tasks()) == 0


def test_plain_or_negative_mentions_do_not_relay(tmp_path):
    cases = [
        "這裡只是說明 `@gemma` 是 agent 標記，不是要它回覆。",
        "不要 @gemma 接手，這句只是測試否定語句。",
        "> @gemma 請接手\n這是引用範例，不是實際接力。",
        "```text\n@gemma 請接手\n```\n這是程式碼範例。",
        "你好，我是 gemma。接續 @qwen 的分析，我補充技術面觀察。",
        "@gemma 的分析非常到位，這只是稱讚不是要求它回覆。",
        "這是一個好提議，@qwen。我準備好等待使用者下一步。",
    ]

    for idx, response in enumerate(cases):
        app = build_app(
            tmp_path / f"case_{idx}",
            {
                "qwen": FakeAgent("qwen", response),
                "gemma": FakeAgent("gemma", "should not run"),
            },
        )
        run(app.process_user_input("@qwen 開始"))

        assert [task.target_agent for task in app.state.tasks] == ["qwen"]
        assert not any(message.sender == "gemma" for message in app.state.messages)


def test_ab_discussion_does_not_trigger_c_until_user_requests_it(tmp_path):
    app = build_app(
        tmp_path,
        {
            "qwen": FakeAgent("qwen", "A side summary. No third agent needed."),
            "gemma": FakeAgent("gemma", "B side summary. No third agent needed."),
            "gpt-oss": FakeAgent("gpt-oss", "C joined."),
        },
        semantic_routes={"gpt-oss 加入": ["gpt-oss"]},
    )

    run(app.process_user_input("@qwen @gemma 只由你們兩位討論，不要找第三位。"))

    assert [task.target_agent for task in app.state.tasks] == ["qwen", "gemma"]
    assert not any(message.sender == "gpt-oss" for message in app.state.messages)

    run(app.process_user_input("現在請 gpt-oss 加入剛才 qwen 和 gemma 的討論。"))

    assert [task.target_agent for task in app.state.tasks] == ["qwen", "gemma", "gpt-oss"]
    c_history_senders = [message.sender for message in app.agents["gpt-oss"].seen_histories[-1]]
    assert "user" in c_history_senders
    assert "qwen" in c_history_senders
    assert "gemma" in c_history_senders


def test_unrelated_semantic_route_does_not_attach_recent_context(tmp_path):
    app = build_app(
        tmp_path,
        {
            "qwen": FakeAgent("qwen", "seed answer"),
            "gpt-oss": FakeAgent("gpt-oss", "inspected files"),
        },
        semantic_routes={"檢查目前專案": ["gpt-oss"]},
    )

    run(app.process_user_input("@qwen 先建立一段歷史。"))
    run(app.process_user_input("請檢查目前專案根目錄有哪些檔案。"))

    gpt_history = app.agents["gpt-oss"].seen_histories[-1]
    assert [message.sender for message in gpt_history] == ["user"]


def test_context_hint_with_explicit_target_attaches_prior_discussion(tmp_path):
    app = build_app(
        tmp_path,
        {
            "qwen": FakeAgent("qwen", "qwen prior answer"),
            "gemma": FakeAgent("gemma", "gemma response"),
            "gpt-oss": FakeAgent("gpt-oss", "reviewed prior context"),
        },
    )

    run(app.process_user_input("@qwen 建立前文。"))
    run(app.process_user_input("@gemma 接著建立第二段前文。"))
    run(app.process_user_input("@gpt-oss 根據剛才 qwen 和 gemma 的討論補充風險。"))

    gpt_history_senders = [message.sender for message in app.agents["gpt-oss"].seen_histories[-1]]
    assert "qwen" in gpt_history_senders
    assert "gemma" in gpt_history_senders
    assert gpt_history_senders[-1] == "user"


def test_self_mention_does_not_create_self_loop(tmp_path):
    app = build_app(
        tmp_path,
        {"qwen": FakeAgent("qwen", "@qwen 請自己再補充一次。")},
    )

    run(app.process_user_input("@qwen 開始"))

    assert [task.target_agent for task in app.state.tasks] == ["qwen"]
    assert len(app.state.get_queued_tasks()) == 0
