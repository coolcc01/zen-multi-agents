"""
state.py — 統一訊息格式與系統狀態定義

所有 Agent 之間的通訊都透過 Message 物件進行，
確保格式一致，方便路由與歷史回溯。
"""

from __future__ import annotations

import uuid
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from pathlib import Path


class MessageType(str, Enum):
    """訊息類型"""
    TASK = "task"                    # 指派任務
    REPLY = "reply"                  # 回覆結果
    SYNC = "sync"                    # 資料同步
    REVIEW_REQUEST = "review_request"  # 請求審查
    BROADCAST = "broadcast"          # 廣播訊息
    SYSTEM = "system"                # 系統通知
    ERROR = "error"                  # 錯誤訊息


class AgentRole(str, Enum):
    """Agent 角色"""
    USER = "user"
    ROUTER = "router"
    WORKER = "worker"


@dataclass
class Message:
    """
    統一訊息格式。

    所有 Agent（包含 Router、Worker、User）之間的通訊
    都使用此格式，確保訊息可追蹤、可路由。

    Attributes:
        sender: 發送者 ID (e.g. "user", "router", "agent-claude")
        recipients: 接收者清單 (e.g. ["agent-claude"] 或 ["all"])
        content: 訊息內容（自然語言或程式碼）
        msg_type: 訊息類型
        msg_id: 唯一識別碼（自動產生）
        parent_id: 回覆所對應的原始訊息 ID（用於追蹤對話鏈）
        timestamp: 建立時間（UTC）
        metadata: 額外資訊（如 workspace 路徑、檔案清單等）
    """
    sender: str
    recipients: list[str]
    content: str
    msg_type: MessageType = MessageType.TASK
    msg_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_id: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)
    read_by: set[str] = field(default_factory=set)

    def is_broadcast(self) -> bool:
        """是否為廣播訊息（發給所有人）"""
        return "all" in self.recipients

    def is_for(self, agent_name: str) -> bool:
        """判斷此訊息是否與指定 Agent 相關"""
        return agent_name in self.recipients or self.is_broadcast()

    def create_reply(self, sender: str, content: str, **kwargs) -> "Message":
        """建立一則回覆訊息，自動設定 parent_id，並保持群組對話（發給原發送者與其他收件者）"""
        # 回覆給原始發送者，以及同一個群組內的其他被標記的 Agent
        reply_recipients = set([self.sender] + self.recipients)
        if sender in reply_recipients:
            reply_recipients.remove(sender)

        return Message(
            sender=sender,
            recipients=list(reply_recipients),
            content=content,
            msg_type=MessageType.REPLY,
            parent_id=self.msg_id,
            **kwargs,
        )

    def __str__(self) -> str:
        ts = self.timestamp.strftime("%H:%M:%S")
        to = ", ".join(self.recipients)
        return f"[{ts}] {self.sender} → {to}: {self.content[:80]}"

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "recipients": self.recipients,
            "content": self.content,
            "msg_type": self.msg_type.value,
            "msg_id": self.msg_id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "read_by": list(self.read_by)
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        msg = cls(
            sender=data["sender"],
            recipients=data["recipients"],
            content=data["content"],
            msg_type=MessageType(data["msg_type"]),
            msg_id=data["msg_id"],
            parent_id=data.get("parent_id"),
            metadata=data.get("metadata", {})
        )
        msg.timestamp = datetime.fromisoformat(data["timestamp"])
        msg.read_by = set(data.get("read_by", []))
        return msg


@dataclass
class ConversationState:
    """
    系統對話狀態。

    保存完整的訊息歷史與當前活動任務，
    Router 會根據此狀態做出路由決策。
    """
    messages: list[Message] = field(default_factory=list)
    active_tasks: dict[str, str] = field(default_factory=dict)  # agent_name -> task_id
    save_file: Path = field(default_factory=lambda: Path("data/history.json"))

    def __post_init__(self):
        """初始化後嘗試載入歷史"""
        self.load_from_file()

    def save_to_file(self) -> None:
        """將對話歷史儲存至 JSON 檔案"""
        self.save_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = [msg.to_dict() for msg in self.messages]
            with open(self.save_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Warning] 無法儲存對話狀態: {e}")

    def load_from_file(self) -> None:
        """從 JSON 檔案還原對話歷史"""
        if not self.save_file.exists():
            return
        try:
            with open(self.save_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.messages = [Message.from_dict(d) for d in data]
            print(f"[System] 💾 已從 {self.save_file} 恢復 {len(self.messages)} 條歷史對話。")
        except Exception as e:
            print(f"[Warning] 無法載入歷史對話: {e}")

    def add_message(self, message: Message) -> None:
        """新增訊息到歷史並存檔"""
        self.messages.append(message)
        self.save_to_file()

    def get_recent(self, n: int = 10) -> list[Message]:
        """取得最近 n 筆訊息"""
        return self.messages[-n:]

    def get_messages_for(self, agent_name: str) -> list[Message]:
        """取得指定 Agent 的所有相關訊息，並標記為已讀"""
        relevant = []
        for m in self.messages:
            if m.is_for(agent_name) or m.sender == agent_name:
                relevant.append(m)
                # 標記已讀 (發送者自己不需標記，只標記接收者)
                if m.sender != agent_name:
                    m.read_by.add(agent_name)
        return relevant

    def get_thread(self, msg_id: str) -> list[Message]:
        """取得特定訊息的完整對話鏈"""
        thread = []
        current_id: Optional[str] = msg_id
        id_map = {m.msg_id: m for m in self.messages}

        while current_id and current_id in id_map:
            msg = id_map[current_id]
            thread.insert(0, msg)
            current_id = msg.parent_id

        return thread
