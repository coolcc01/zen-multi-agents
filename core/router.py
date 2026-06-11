"""
router.py — 管家路由模組（雙層路由）

第一層：Regex 快速比對 @agent 標籤
第二層：本地 Ollama LLM 語意判斷（僅在無標籤時啟用）
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

import httpx

from core.state import Message, MessageType

logger = logging.getLogger(__name__)


class Router:
    """
    雙層路由管家。

    1. regex_route(): 快速解析 @mention 標籤 → 零延遲、零成本
    2. llm_route():   呼叫本地 LLM 進行語意路由 → 有延遲但更聰明
    """

    # 匹配 @agent-name 或 @all 的 regex，限制僅 ASCII 以免連帶匹配中文字
    MENTION_PATTERN = re.compile(r"@([a-zA-Z0-9_-]+)")

    def __init__(
        self,
        agent_names: list[str],
        agent_descriptions: dict[str, str],
        primary_base_url: str = "http://10.0.0.16:11434",
        primary_model: str = "qwen3.6:27b",
        fallback_base_url: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.1,
    ):
        self.agent_names = agent_names
        self.agent_descriptions = agent_descriptions
        self.primary_base_url = primary_base_url.rstrip("/")
        self.primary_model = primary_model
        self.fallback_base_url = fallback_base_url.rstrip("/") if fallback_base_url else None
        self.fallback_model = fallback_model
        self.temperature = temperature
        self._http_client = httpx.AsyncClient(timeout=60.0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def route(self, message: Message) -> list[str]:
        """
        決定訊息應該轉發給哪些 Agent。

        Returns:
            list[str]: 目標 Agent 名稱清單 (e.g. ["claude"] 或 ["claude", "gemini"])
        """
        # 第一層：regex 快速路由
        targets = self.regex_route(message.content)
        if targets:
            logger.info(f"[Router] Regex 路由命中: {targets}")
            return targets

        # 第二層：LLM 語意路由
        logger.info("[Router] 無明確標籤，啟用 LLM 路由...")
        targets = await self.llm_route(message)
        if targets:
            logger.info(f"[Router] LLM 路由結果: {targets}")
            return targets

        # 兜底：找不到目標，回傳空清單（由上層決定怎麼處理）
        logger.warning("[Router] 無法判斷目標 Agent")
        return []

    # ------------------------------------------------------------------
    # Layer 1: Regex Route
    # ------------------------------------------------------------------

    def regex_route(self, content: str) -> list[str]:
        """
        解析訊息中的 @mention 標籤。

        支援格式：
            @claude        → ["claude"]
            @all           → 所有 Agent
            @claude @gemini → ["claude", "gemini"]
        """
        mentions = self.MENTION_PATTERN.findall(content)
        if not mentions:
            return []

        # 處理 @all → 廣播
        if "all" in mentions:
            return list(self.agent_names)

        # 過濾出有效的 Agent 名稱
        valid_targets = [m for m in mentions if m in self.agent_names]
        return valid_targets

    # ------------------------------------------------------------------
    # Layer 2: LLM Route
    # ------------------------------------------------------------------

    async def llm_route(
        self, message: Message, context_messages: Optional[list[Message]] = None
    ) -> list[str]:
        """
        呼叫本地 Ollama LLM 判斷訊息該轉給誰。

        LLM 會收到：
            1. 所有可用 Agent 的描述
            2. 最近的對話上下文
            3. 當前待路由的訊息

        LLM 需輸出 JSON: {"targets": ["agent-name"], "reason": "..."}
        """
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(message, context_messages)

        # 嘗試主模型
        result = await self._call_ollama(
            system_prompt, user_prompt, self.primary_model, self.primary_base_url
        )

        # 主模型失敗 → 嘗試備援模型（可能在不同伺服器）
        if result is None and self.fallback_model and self.fallback_base_url:
            logger.warning(
                f"[Router] 主模型 {self.primary_model} 失敗，"
                f"嘗試備援 {self.fallback_model} @ {self.fallback_base_url}"
            )
            result = await self._call_ollama(
                system_prompt, user_prompt, self.fallback_model, self.fallback_base_url
            )

        if result is None:
            return []

        return self._parse_llm_response(result)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        agent_list = "\n".join(
            f"  - {name}: {desc}" for name, desc in self.agent_descriptions.items()
        )
        return f"""You are a message router for a multi-agent system. Your ONLY job is to decide which agent(s) should handle the incoming message.

Available agents:
{agent_list}

Rules:
1. Analyze the user's message content and intent.
2. Match the task to the most suitable agent(s) based on their descriptions.
3. If the task involves multiple agents, list all of them.
4. If you're unsure, pick the single most likely agent.

You MUST respond with ONLY a valid JSON object in this exact format (no markdown, no extra text):
{{"targets": ["agent-name"], "reason": "brief explanation"}}

Examples:
- "寫一個 Python 函數" → {{"targets": ["claude"], "reason": "code writing task"}}
- "分析這份數據" → {{"targets": ["gemini"], "reason": "data analysis task"}}
- "比較兩邊的策略" → {{"targets": ["claude", "gemini"], "reason": "comparison needs both"}}"""

    def _build_user_prompt(
        self, message: Message, context_messages: Optional[list[Message]] = None
    ) -> str:
        parts = []

        # 加入上下文（最近幾則對話）
        if context_messages:
            parts.append("Recent conversation context:")
            for m in context_messages[-5:]:
                parts.append(f"  [{m.sender}]: {m.content[:200]}")
            parts.append("")

        parts.append(f"New message from {message.sender}:")
        parts.append(message.content)
        parts.append("\nWhich agent(s) should handle this? Respond with JSON only.")

        return "\n".join(parts)

    async def _call_ollama(
        self, system_prompt: str, user_prompt: str, model: str, base_url: str
    ) -> Optional[str]:
        """呼叫 Ollama API 取得 LLM 回應"""
        url = f"{base_url}/api/chat"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
            "format": "json",
        }

        try:
            logger.debug(f"[Router] 呼叫 {model} @ {base_url}")
            resp = await self._http_client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")
        except httpx.TimeoutException:
            logger.error(f"[Router] Ollama 請求超時 (model={model} @ {base_url})")
            return None
        except httpx.HTTPError as e:
            logger.error(f"[Router] Ollama HTTP 錯誤: {e}")
            return None
        except Exception as e:
            logger.error(f"[Router] 未預期錯誤: {e}")
            return None

    def _parse_llm_response(self, raw: str) -> list[str]:
        """解析 LLM 回傳的 JSON，提取目標 Agent 清單"""
        try:
            data = json.loads(raw)
            targets = data.get("targets", [])

            # 驗證 Agent 名稱是否有效
            valid = [t for t in targets if t in self.agent_names]
            if not valid and targets:
                logger.warning(
                    f"[Router] LLM 回傳了無效的 Agent 名稱: {targets}, "
                    f"有效清單: {self.agent_names}"
                )
            return valid

        except json.JSONDecodeError:
            logger.error(f"[Router] LLM 回傳的不是有效 JSON: {raw[:200]}")
            return []

    async def close(self) -> None:
        """關閉 HTTP client"""
        await self._http_client.aclose()
