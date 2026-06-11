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


class TaskStatus(str, Enum):
    """任務派發狀態"""
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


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
class TaskItem:
    """
    一個待派發給指定 Agent 的工作項目。

    Message 是內容本身；TaskItem 是「哪個 Agent 需要處理哪則 Message」的執行狀態。
    """
    message_id: str
    target_agent: str
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: TaskStatus = TaskStatus.QUEUED
    attempts: int = 0
    max_attempts: int = 1
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    reply_id: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "message_id": self.message_id,
            "target_agent": self.target_agent,
            "status": self.status.value,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "reply_id": self.reply_id,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TaskItem":
        task = cls(
            task_id=data["task_id"],
            message_id=data["message_id"],
            target_agent=data["target_agent"],
            status=TaskStatus(data.get("status", TaskStatus.QUEUED)),
            attempts=data.get("attempts", 0),
            max_attempts=data.get("max_attempts", 1),
            reply_id=data.get("reply_id"),
            error=data.get("error"),
        )
        task.created_at = datetime.fromisoformat(data["created_at"])
        task.updated_at = datetime.fromisoformat(data["updated_at"])
        if data.get("started_at"):
            task.started_at = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            task.completed_at = datetime.fromisoformat(data["completed_at"])
        return task


@dataclass
class ConversationState:
    """
    系統對話狀態。

    保存完整的訊息歷史與當前活動任務，
    Router 會根據此狀態做出路由決策。
    """
    messages: list[Message] = field(default_factory=list)
    tasks: list[TaskItem] = field(default_factory=list)
    active_tasks: dict[str, str] = field(default_factory=dict)  # agent_name -> task_id
    save_file: Path = field(default_factory=lambda: Path("data/history.json"))

    def __post_init__(self):
        """初始化後嘗試載入歷史"""
        self.load_from_file()

    def save_to_file(self) -> None:
        """將對話歷史儲存至 JSON 檔案"""
        self.save_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = {
                "messages": [msg.to_dict() for msg in self.messages],
                "tasks": [task.to_dict() for task in self.tasks],
            }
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
            if isinstance(data, list):
                # v1 格式：只有 messages list。
                self.messages = [Message.from_dict(d) for d in data]
                self.tasks = []
            else:
                self.messages = [Message.from_dict(d) for d in data.get("messages", [])]
                self.tasks = [TaskItem.from_dict(d) for d in data.get("tasks", [])]
            self.recover_interrupted_tasks()
            print(
                f"[System] 💾 已從 {self.save_file} 恢復 "
                f"{len(self.messages)} 條歷史對話、{len(self.tasks)} 個任務。"
            )
        except Exception as e:
            print(f"[Warning] 無法載入歷史對話: {e}")

    def add_message(self, message: Message) -> None:
        """新增訊息到歷史並存檔"""
        self.messages.append(message)
        self.save_to_file()

    def get_message(self, msg_id: str) -> Optional[Message]:
        """依 msg_id 取得訊息"""
        for message in self.messages:
            if message.msg_id == msg_id:
                return message
        return None

    def enqueue_message(
        self,
        message: Message,
        targets: list[str],
        *,
        max_attempts: int = 1,
    ) -> list[TaskItem]:
        """把同一則訊息派發給多個 Agent，建立可追蹤的 queue item。"""
        created = []
        for target in targets:
            if target == message.sender:
                continue
            duplicate = any(
                task.message_id == message.msg_id and task.target_agent == target
                for task in self.tasks
            )
            if duplicate:
                continue
            task = TaskItem(
                message_id=message.msg_id,
                target_agent=target,
                max_attempts=max_attempts,
            )
            self.tasks.append(task)
            created.append(task)
        if created:
            self.save_to_file()
        return created

    def get_queued_tasks(self) -> list[TaskItem]:
        """取得尚待執行的任務，依建立時間排序。"""
        return sorted(
            [task for task in self.tasks if task.status == TaskStatus.QUEUED],
            key=lambda task: task.created_at,
        )

    def mark_task_running(self, task: TaskItem) -> None:
        """標記任務開始執行。"""
        now = datetime.now(timezone.utc)
        task.status = TaskStatus.RUNNING
        task.attempts += 1
        task.started_at = now
        task.updated_at = now
        task.error = None
        self.active_tasks[task.target_agent] = task.task_id
        self.save_to_file()

    def mark_task_done(self, task: TaskItem, reply_id: Optional[str] = None) -> None:
        """標記任務完成。"""
        now = datetime.now(timezone.utc)
        task.status = TaskStatus.DONE
        task.completed_at = now
        task.updated_at = now
        task.reply_id = reply_id
        self.active_tasks.pop(task.target_agent, None)
        self.save_to_file()

    def mark_task_error(self, task: TaskItem, error: str) -> None:
        """標記任務失敗；若仍有重試額度則重新排隊。"""
        now = datetime.now(timezone.utc)
        task.updated_at = now
        task.error = error
        self.active_tasks.pop(task.target_agent, None)
        if task.attempts < task.max_attempts:
            task.status = TaskStatus.QUEUED
        else:
            task.status = TaskStatus.ERROR
            task.completed_at = now
        self.save_to_file()

    def recover_interrupted_tasks(self) -> None:
        """重啟後將未完成的 running 任務放回 queue，避免接力中斷後永久卡住。"""
        recovered = False
        for task in self.tasks:
            if task.status == TaskStatus.RUNNING:
                task.status = TaskStatus.QUEUED
                task.updated_at = datetime.now(timezone.utc)
                task.error = "Recovered from interrupted run"
                recovered = True
        self.active_tasks.clear()
        if recovered:
            self.save_to_file()

    def get_recent(self, n: int = 10) -> list[Message]:
        """取得最近 n 筆訊息"""
        return self.messages[-n:]

    def get_messages_for(self, agent_name: str) -> list[Message]:
        """取得指定 Agent 的所有相關訊息，並標記為已讀"""
        relevant = []
        changed = False
        for m in self.messages:
            if m.is_for(agent_name) or m.sender == agent_name:
                relevant.append(m)
                # 標記已讀 (發送者自己不需標記，只標記接收者)
                if m.sender != agent_name and agent_name not in m.read_by:
                    m.read_by.add(agent_name)
                    changed = True
        if changed:
            self.save_to_file()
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
