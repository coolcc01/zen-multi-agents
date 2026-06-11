"""
local_llm_agent.py — 本地 LLM Agent

不透過 CLI subprocess，而是直接呼叫 Ollama API。
適用於把本地模型（Qwen, Gemma, GPT-OSS）當作工作 Agent 使用。

使用案例：
  - 高階 Agent (Claude) 將繁瑣任務轉交給本地 LLM
  - 低成本的翻譯、總結、格式轉換
  - 長文件分析（Gemma 210k context）
"""

from __future__ import annotations

import logging
from typing import Optional
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

from agents.base import BaseAgent
from core.state import Message, MessageType

logger = logging.getLogger(__name__)


class LocalLLMAgent(BaseAgent):
    """
    透過 Ollama API 直接呼叫本地 LLM 的 Agent。

    與 CLI Agent 的差異：
    - 不需要安裝 CLI 工具
    - 直接走 HTTP API，更穩定
    - 可自訂 system prompt
    """

    def __init__(
        self,
        name: str,
        display_name: str,
        base_url: str,
        model: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        timeout: int = 120,
    ):
        # 由於不使用 CLI，cli_command 設為佔位符
        super().__init__(
            name=name,
            display_name=display_name,
            cli_command="__local_llm__",
            timeout=timeout,
        )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.system_prompt = system_prompt or (
            "You are a helpful AI assistant. "
            "Answer concisely and accurately. "
            "If the user writes in Chinese, respond in Chinese."
        )
        self.temperature = temperature
        self._http_client = httpx.AsyncClient(timeout=float(timeout))
        self._available = None
        self.api_type = "ollama"

    async def is_available(self) -> bool:
        """透過 ping 伺服器確認可用性（相容 Ollama 和 OpenAI 格式）"""
        try:
            # 優先嘗試 Ollama
            resp = await self._http_client.get(f"{self.base_url}/api/tags", timeout=5.0)
            if resp.status_code == 200:
                self._available = True
                self.api_type = "ollama"
                return True
        except Exception:
            pass

        try:
            # 其次嘗試 OpenAI 相容介面
            resp = await self._http_client.get(f"{self.base_url}/v1/models", timeout=5.0)
            if resp.status_code == 200:
                self._available = True
                self.api_type = "openai"
                return True
        except Exception:
            pass

        self._available = False
        return False

    async def handle_message(self, message: Message, history: Optional[list[Message]] = None, global_state: Optional[Any] = None) -> Message:
        """處理訊息：支援 ReAct Tool Calling 迴圈"""
        import json
        from core.tools import AVAILABLE_TOOLS, execute_tool
        
        logger.info(f"[{self.display_name}] 處理訊息: {message.content[:60]}...")
        now = datetime.now(ZoneInfo("Asia/Taipei"))
        
        # 1. 構建初始對話上下文
        system_instruction = (
            f"你是多智能體協作系統中的 Agent '{self.name}' ({self.display_name})。\n"
            f"目前日期時間是 {now:%Y-%m-%d %H:%M:%S %Z}。處理即時或日期敏感問題時，必須以這個時間為基準判斷過去/現在/未來。\n"
            f"請只以你自己的身分 ({self.name}) 回答。絕對不要模擬、起草、或代替其他 Agent 的回覆或動作。\n"
            "請閱讀對話歷史，並在其他 Agent 已完成的進度之上接續回答或執行你的任務。\n"
            "重要提醒：如果您發現使用者詢問的內容 (例如某位 Agent 剛說過的話) 不在你的對話歷史中，請主動呼叫 `read_chat_history` 工具去系統記憶庫查詢。"
        )
        full_system_prompt = f"{self.system_prompt}\n\n=== 協作規則 ===\n{system_instruction}"
        
        api_messages = [{"role": "system", "content": full_system_prompt}]
        
        current_msg_included = False
        if history:
            for m in history:
                if m.msg_id == message.msg_id:
                    current_msg_included = True

                if m.sender == self.name:
                    api_messages.append({"role": "assistant", "content": m.content})
                else:
                    api_messages.append({"role": "user", "content": f"[{m.sender}] {m.content}"})
                    
        if not current_msg_included:
            api_messages.append({"role": "user", "content": message.content})

        # 2. ReAct 迴圈
        final_content = ""
        loop_count = 0
        max_loops = 5

        while loop_count < max_loops:
            loop_count += 1
            try:
                data = await self._post_chat(api_messages, tools=AVAILABLE_TOOLS)
                
                # 判斷是 OpenAI 還是 Ollama 格式
                message_obj = data.get("choices", [{}])[0].get("message", {}) if self.api_type == "openai" else data.get("message", {})
                
                content = message_obj.get("content", "")
                tool_calls = message_obj.get("tool_calls", [])

                # 將 LLM 的回覆加入對話中 (為了連續性)
                assistant_msg = {"role": "assistant"}
                if content:
                    assistant_msg["content"] = content
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                api_messages.append(assistant_msg)

                if content:
                    final_content += content + "\n"

                if not tool_calls:
                    break  # 沒有呼叫工具，結束迴圈

                # 執行工具
                for tc in tool_calls:
                    func_call = tc.get("function", {})
                    tool_name = func_call.get("name")
                    try:
                        args = json.loads(func_call.get("arguments", "{}"))
                    except:
                        args = {}
                    
                    print(f"\033[90m  🛠️  {self.name} 呼叫工具 {tool_name}({args}) ...\033[0m")
                    
                    result = execute_tool(tool_name, args, context_kwargs={"global_state": global_state})
                    
                    # 放入 tool 執行結果
                    api_messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_123"), # Ollama 可能沒有 id
                        "name": tool_name,
                        "content": str(result)
                    })
                    
                print(f"\033[90m  [{self.name}] 取得工具結果，繼續思考...\033[0m")

            except httpx.TimeoutException:
                final_content += f"\n⏰ 本地 LLM 回應超時（超過 {self.timeout} 秒）"
                break
            except Exception as e:
                final_content += f"\n❌ 本地 LLM 錯誤: {e}"
                logger.error(f"[{self.display_name}] 呼叫失敗: {e}", exc_info=True)
                break

        if not final_content.strip():
            final_content = "(本地 LLM 回傳空內容)"

        return message.create_reply(
            sender=self.name,
            content=final_content.strip(),
            metadata={"model": self.model, "loops": loop_count},
        )

    async def _post_chat(self, messages: list[dict], tools: list = None) -> dict:
        """發送 HTTP 請求給 LLM"""
        if self._available is None:
            await self.is_available()

        if self.api_type == "openai":
            url = f"{self.base_url}/v1/chat/completions"
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "temperature": self.temperature,
            }
            if tools:
                payload["tools"] = tools
        else:
            url = f"{self.base_url}/api/chat"
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": self.temperature},
            }
            if tools:
                payload["tools"] = tools

        resp = await self._http_client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        """關閉 HTTP client"""
        await self._http_client.aclose()

    def __repr__(self) -> str:
        return f"<LocalLLMAgent name={self.name} model={self.model} @ {self.base_url}>"
