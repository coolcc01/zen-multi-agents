"""
main.py — Multi-Agent POC 入口點

終端機互動介面，支援：
  - @claude / @gemini / @codex → 指定 Agent
  - @all → 廣播給所有 Agent
  - 無標籤 → 管家 LLM 自動路由
  - /status → 查看 Agent 狀態
  - /history → 查看對話歷史
  - /quit → 離開
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import yaml

from agents.claude_agent import ClaudeAgent
from agents.codex_agent import CodexAgent
from agents.gemini_agent import GeminiAgent
from agents.local_llm_agent import LocalLLMAgent
from core.router import Router
from core.state import ConversationState, Message, MessageType

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()

# ------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# UI Helpers (Rich)
# ------------------------------------------------------------------
def get_agent_color(name: str) -> str:
    colors = {
        "claude": "magenta",
        "gemini": "blue",
        "codex": "green",
        "qwen": "yellow",
        "gemma": "cyan",
        "gpt-oss": "bright_green",
        "router": "yellow",
        "user": "cyan",
        "system": "dim",
    }
    return colors.get(name.lower(), "white")

def cprint(agent: str, text: str, dim: bool = False, is_markdown: bool = False) -> None:
    """Rich colorized print by agent name"""
    color = get_agent_color(agent)
    if dim:
        console.print(f"[{color} dim]\\[{agent}] {text}[/]")
    elif is_markdown:
        panel = Panel(
            Markdown(text),
            title=f"[bold {color}]{agent}[/]",
            title_align="left",
            border_style=color
        )
        console.print(panel)
    else:
        console.print(f"[{color}]\\[{agent}] {text}[/]")


# ------------------------------------------------------------------
# Application
# ------------------------------------------------------------------
class MultiAgentApp:
    """主應用程式：管理 Agent 註冊、路由與互動迴圈"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.state = ConversationState()
        self.agents: dict[str, ClaudeAgent | GeminiAgent | CodexAgent | LocalLLMAgent] = {}
        self.router: Router | None = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _load_config(self, path: str) -> dict:
        config_file = Path(path)
        if not config_file.exists():
            logger.warning(f"設定檔 {path} 不存在，使用預設值")
            return {}
        with open(config_file, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    async def setup(self) -> None:
        """初始化所有 Agent 與 Router"""
        workspace = os.path.expanduser(
            self.config.get("system", {}).get("workspace", "~/projects")
        )
        timeout = self.config.get("system", {}).get("cli_timeout", 120)

        # --- 建立 CLI Agents ---
        cprint("system", "📡 CLI Agents:", dim=True)
        agent_configs = self.config.get("agents", {})
        agent_classes = {
            "claude": ClaudeAgent,
            "gemini": GeminiAgent,
            "codex": CodexAgent,
        }

        for name, cls in agent_classes.items():
            if name in agent_configs:
                agent = cls(workspace=workspace, timeout=timeout)
                self.agents[name] = agent
                available = await agent.is_available()
                status = "✅ 就緒" if available else "⚠️ CLI 未安裝（將模擬回應）"
                cprint("system", f"  {agent.display_name}: {status}", dim=True)

        # --- 建立本地 LLM Agents ---
        local_configs = self.config.get("local_agents", {})
        if local_configs:
            cprint("system", "🖥️  本地 LLM Agents:", dim=True)
        for name, cfg in local_configs.items():
            agent = LocalLLMAgent(
                name=name,
                display_name=cfg.get("display_name", name),
                base_url=cfg["base_url"],
                model=cfg["model"],
                timeout=timeout,
            )
            self.agents[name] = agent
            available = await agent.is_available()
            status = "✅ 在線" if available else "❌ 離線"
            cprint("system", f"  {agent.display_name} ({cfg['model']}): {status}", dim=True)

        # --- 收集所有 Agent 描述（供 Router 使用）---
        all_descriptions = {}
        for name, cfg in agent_configs.items():
            all_descriptions[name] = cfg.get("description", "")
        for name, cfg in local_configs.items():
            all_descriptions[name] = cfg.get("description", "")

        # --- 建立 Router ---
        router_cfg = self.config.get("router", {})
        primary = router_cfg.get("primary", {})
        fallback = router_cfg.get("fallback", {})

        self.router = Router(
            agent_names=list(self.agents.keys()),
            agent_descriptions=all_descriptions,
            primary_base_url=primary.get("base_url", "http://10.0.0.16:11434"),
            primary_model=primary.get("model", "qwen3.6:27b"),
            fallback_base_url=fallback.get("base_url"),
            fallback_model=fallback.get("model"),
            temperature=router_cfg.get("temperature", 0.1),
        )

    # ------------------------------------------------------------------
    # Message Handling
    # ------------------------------------------------------------------

    async def process_user_input(self, user_input: str) -> None:
        """處理使用者輸入：建立 Message → 路由 → 執行 → 顯示結果"""
        # 建立使用者訊息
        msg = Message(
            sender="user",
            recipients=[],   # Router 會填入
            content=user_input,
            msg_type=MessageType.TASK,
        )

        # 路由
        targets = await self.router.route(msg)

        if not targets:
            cprint("router", "🤔 無法判斷該轉給誰。請用 @agent 指定，例如: @claude 你好")
            return

        msg.recipients = targets
        self.state.add_message(msg)

        target_names = ", ".join(targets)
        cprint("router", f"→ 轉發給 {target_names}")

        # 依序呼叫目標 Agent（未來可改為並行）
        for target_name in targets:
            agent = self.agents.get(target_name)
            if not agent:
                cprint("system", f"❌ Agent '{target_name}' 不存在", dim=True)
                continue

            # 取得該 Agent 專屬的對話歷史 (這會自動將這些訊息標記為已讀)
            history = self.state.get_messages_for(agent.name)
            cprint("system", f"  ↳ [狀態] 讀取了 {len(history)} 條歷史訊息", dim=True)

            if isinstance(agent, LocalLLMAgent):
                # 本地 LLM → 直接呼叫 API
                cprint(agent.name, f"({agent.model}) 思考中...", dim=True)
                reply = await agent.handle_message(msg, history=history, global_state=self.state)
            elif not await agent.is_available():
                # CLI 未安裝 → 模擬回應
                reply = msg.create_reply(
                    sender=agent.name,
                    content=f"[模擬回應] 我是 {agent.display_name}，收到你的訊息了。"
                           f"(CLI `{agent.cli_command}` 未安裝，無法實際執行)",
                )
            else:
                # CLI 已安裝 → 實際呼叫
                cprint(agent.name, "思考中...", dim=True)
                reply = await agent.handle_message(msg, history=history, global_state=self.state)

            self.state.add_message(reply)
            console.print()
            cprint(reply.sender, reply.content, is_markdown=True)
            console.print()

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def show_status(self) -> None:
        """顯示所有 Agent 的狀態"""
        console.print("\n[bold]📊 Agent 狀態[/]")
        console.print("─" * 50)
        for name, agent in self.agents.items():
            status = "✅" if agent._available else "⚠️"
            if isinstance(agent, LocalLLMAgent):
                console.print(f"  {status} {agent.display_name} ({agent.model} @ {agent.base_url})")
            else:
                console.print(f"  {status} {agent.display_name} ({agent.cli_command})")
        console.print(f"  🧠 Router: {self.router.primary_model} @ {self.router.primary_base_url}")
        if self.router.fallback_model:
            console.print(f"  🧠 Fallback: {self.router.fallback_model} @ {self.router.fallback_base_url}")
        console.print(f"  💬 對話歷史: {len(self.state.messages)} 則訊息")
        console.print("─" * 50)

    def show_history(self, n: int = 10) -> None:
        """顯示最近 n 則對話"""
        recent = self.state.get_recent(n)
        if not recent:
            cprint("system", "（尚無對話歷史）")
            return

        console.print(f"\n[bold]📜 最近 {len(recent)} 則對話[/]")
        console.print("─" * 40)
        for msg in recent:
            read_status = f" [dim][已讀: {', '.join(sorted(msg.read_by))}][/]" if msg.read_by else ""
            cprint(msg.sender, f"→ {', '.join(msg.recipients)}: {msg.content[:100]}{read_status}")
        console.print("─" * 40)

    def show_help(self) -> None:
        """顯示使用說明"""
        agent_lines = []
        for name, agent in self.agents.items():
            color = get_agent_color(name)
            agent_lines.append(f"  [{color}]@{name}[/] " + " " * max(0, 10 - len(name)) + f"{agent.display_name}")

        agents_str = "\n".join(agent_lines)
        console.print(f"""
[bold]🤖 Multi-Agent POC — 使用說明[/]
{"─" * 50}
  可用 Agent:
{agents_str}

  [cyan]@all[/]            廣播給所有 Agent
  [dim](不加標籤)[/]       管家 LLM 自動判斷路由

  [dim]/status[/]         查看 Agent 狀態
  [dim]/history[/]        查看對話歷史
  [dim]/help[/]           顯示此說明
  [dim]/quit[/]           離開
{"─" * 50}
""")

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """主互動迴圈"""
        console.print(Panel(
            "[bold cyan]🤖 Multi-Agent Collaboration POC[/]\n[cyan]多智能體協作系統 — 個人開發版[/]",
            border_style="cyan",
            expand=False
        ))

        cprint("system", "正在初始化 Agent...", dim=True)
        await self.setup()
        self.show_help()

        session = PromptSession()

        try:
            while True:
                try:
                    # 使用 prompt_toolkit 捕捉輸入，自動支援方向鍵與歷史
                    user_input = await session.prompt_async(HTML("\n<cyan><b>You:</b></cyan> "))
                    user_input = user_input.strip()
                except (EOFError, KeyboardInterrupt):
                    break

                if not user_input:
                    continue

                # 系統指令
                if user_input.startswith("/"):
                    cmd = user_input.lower().split()[0]
                    if cmd in ("/quit", "/exit", "/q"):
                        break
                    elif cmd == "/status":
                        self.show_status()
                    elif cmd == "/history":
                        self.show_history()
                    elif cmd == "/help":
                        self.show_help()
                    else:
                        cprint("system", f"未知指令: {cmd}。輸入 /help 查看可用指令。")
                    continue

                # 處理一般訊息
                await self.process_user_input(user_input)

        finally:
            if self.router:
                await self.router.close()
            cprint("system", "👋 再見！", dim=True)


# ------------------------------------------------------------------
# Entry Point
# ------------------------------------------------------------------
def main():
    app = MultiAgentApp()
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
