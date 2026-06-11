"""
claude_agent.py — Claude Code CLI Agent

透過 `claude -p` 執行非互動式任務。
支援透過 `/resume <session_id>` 動態切換與繼承雲端 Session。
"""

from typing import Optional, Any
from agents.base import BaseAgent
from core.state import Message


class ClaudeAgent(BaseAgent):
    """
    Anthropic Claude Code Agent。

    使用 `claude -p "prompt"` 進行非互動式呼叫。
    擅長：程式撰寫、除錯、架構設計、Code Review。
    """

    def __init__(self, workspace: str | None = None, timeout: int = 120):
        super().__init__(
            name="claude",
            display_name="Claude",
            cli_command="claude",
            cli_args=["-p"],
            timeout=timeout,
            workspace=workspace,
        )
        self.resume_id: Optional[str] = None

    async def handle_message(
        self, 
        message: "Message", 
        history: Optional[list["Message"]] = None, 
        global_state: Optional[Any] = None
    ) -> "Message":
        """覆寫預設處理邏輯，攔截 /resume 指令來切換雲端 Session"""
        content = message.content.strip()
        
        # 1. 攔截綁定指令
        if content.startswith("/resume "):
            parts = content.split(" ", 1)
            if len(parts) == 2:
                session_id = parts[1].strip()
                if session_id.lower() == "clear":
                    # 解除綁定
                    self.resume_id = None
                    self.cli_args = ["-p"]
                    return message.create_reply(
                        sender=self.name, 
                        content="✅ 已解除雲端 Session 綁定，回到全新對話狀態。"
                    )
                else:
                    # 綁定新的 Session
                    self.resume_id = session_id
                    # 更新 CLI 參數以攜帶 resume flag
                    self.cli_args = ["--resume", session_id, "-p"]
                    
                    return message.create_reply(
                        sender=self.name, 
                        content=f"✅ 已成功綁定雲端 Session ID: `{session_id}`。\n接下來所有的 `@claude` 請求都會自動在底層補上 `--resume {session_id}` 來承接該雲端進度！"
                    )

        # 2. 正常執行 CLI
        return await super().handle_message(message, history, global_state)
