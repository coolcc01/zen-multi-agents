"""
base.py — Agent 基礎類別

所有 Agent（Claude, Gemini, Codex 等）都繼承此類別，
確保介面統一、可替換。
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from abc import ABC, abstractmethod
from typing import Optional, Any

from core.state import Message, MessageType

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Agent 抽象基礎類別。

    所有工作 Agent 都必須實作 handle_message() 方法。
    此基礎類別提供了通用的 CLI 執行、超時控制等功能。
    """

    def __init__(
        self,
        name: str,
        display_name: str,
        cli_command: str,
        cli_args: Optional[list[str]] = None,
        timeout: int = 120,
        workspace: Optional[str] = None,
    ):
        self.name = name
        self.display_name = display_name
        self.cli_command = cli_command
        self.cli_args = cli_args or []
        self.timeout = timeout
        self.workspace = workspace
        self._available: Optional[bool] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def handle_message(self, message: "Message", history: Optional[list["Message"]] = None, global_state: Optional[Any] = None) -> "Message":
        """
        處理收到的訊息並回傳結果。

        預設流程：
        1. 將訊息內容傳給 CLI 工具
        2. 擷取 CLI 的 stdout 作為回應
        3. 封裝為 Message 回傳

        子類別可以覆寫此方法以自訂行為。
        """
        logger.info(f"[{self.display_name}] 處理訊息: {message.content[:60]}...")

        try:
            response_text = await self.execute_cli(message.content)
        except asyncio.TimeoutError:
            response_text = f"⏰ 執行超時（超過 {self.timeout} 秒）"
            return message.create_reply(
                sender=self.name,
                content=response_text,
                metadata={"error": "timeout"},
            )
        except FileNotFoundError:
            response_text = f"❌ 找不到指令 `{self.cli_command}`，請確認是否已安裝"
            return message.create_reply(
                sender=self.name,
                content=response_text,
                metadata={"error": "command_not_found"},
            )
        except Exception as e:
            response_text = f"❌ 執行錯誤: {e}"
            logger.error(f"[{self.display_name}] 執行失敗: {e}", exc_info=True)
            return message.create_reply(
                sender=self.name,
                content=response_text,
                metadata={"error": str(e)},
            )

        return message.create_reply(sender=self.name, content=response_text)

    async def is_available(self) -> bool:
        """檢查此 Agent 的 CLI 工具是否可用"""
        if self._available is not None:
            return self._available

        self._available = shutil.which(self.cli_command) is not None
        if not self._available:
            logger.warning(
                f"[{self.display_name}] CLI 工具 `{self.cli_command}` 未安裝或不在 PATH 中"
            )
        return self._available

    # ------------------------------------------------------------------
    # CLI Execution
    # ------------------------------------------------------------------

    def build_cli_command(self, prompt: str) -> list[str]:
        """組裝 CLI 命令。子類別可覆寫不同工具的參數格式。"""
        return [self.cli_command] + self.cli_args + [prompt]

    async def execute_cli(self, prompt: str) -> str:
        """
        透過 subprocess 呼叫 CLI 工具。

        構建指令: {cli_command} {cli_args} "{prompt}"
        擷取 stdout 作為回應。
        """
        cmd = self.build_cli_command(prompt)

        logger.debug(f"[{self.display_name}] 執行: {' '.join(cmd[:3])}...")

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.workspace,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()  # drain
            raise

        output = stdout.decode("utf-8", errors="replace").strip()
        errors = stderr.decode("utf-8", errors="replace").strip()

        if process.returncode != 0:
            logger.warning(
                f"[{self.display_name}] CLI 回傳非零 exit code: {process.returncode}"
            )
            if errors:
                logger.warning(f"[{self.display_name}] stderr: {errors[:500]}")
            # 即使有 error，如果 stdout 有內容就用 stdout
            if not output and errors:
                output = f"(stderr) {errors}"

        return output if output else "(無輸出)"

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} cli={self.cli_command}>"
