# zen-multi-agents v1.0

> A lightweight, hybrid multi-agent orchestration system built from scratch using `asyncio`. It seamlessly integrates local open-source models with external CLI agents (like Claude Code, Codex, and Gemini), featuring an intelligent router, cloud session resumption, and advanced OCR/data-parsing capabilities without relying on heavy frameworks like AutoGen or LangChain.

這是一個專為高強度開發與研究工作流設計的**輕量化混合式多智能體協作系統 (Hybrid Local/Cloud Multi-Agent Orchestrator)**。
本系統不依賴 AutoGen、LangChain 等龐大框架，而是採用從零打造的 `asyncio` 輕量化核心，能流暢結合「本地開源模型」與「外部終端機 CLI Agent」。

## 🌟 核心亮點 (Features)
- **🧠 混合智能體路由 (Hybrid Routing)**：
  內建本地主管 (Router)，能根據使用者的需求與 Agent 專長，自動將任務分派給最適合的 Agent。
- **🌐 雲端無縫繼承 (Cloud Session Resumption)**：
  獨家支援外部 CLI 工具 (如 `@codex`, `@claude`, `@gemini`) 的 `/resume <session_id>` 指令，一鍵綁定遠端對話進度。
- **👁️ 視覺與資料解析 (Advanced Tools)**：
  內建 `pypdf`, `pytesseract`, `sqlite3` 等工具，具備強大的 PDF 報表閱讀、圖片 OCR 解析與本地資料庫安全查詢能力。
- **💻 沉浸式終端體驗 (Modern CLI UI)**：
  底層搭載 `prompt_toolkit` 與 `rich`，提供方向鍵歷史編輯、無亂碼的絲滑輸入體驗，以及高質感的 Markdown 對話氣泡排版。

## 📦 安裝與啟動 (Installation & Quick Start)

### 1. 安裝系統相依套件 (OCR 依賴)
```bash
brew install tesseract tesseract-lang
```

### 2. 安裝 Python 核心套件
```bash
pip install -r requirements.txt
```

### 3. 啟動多智能體協作中心
```bash
python main.py
```

## 🛠️ 基本操作指令 (Usage)
- `@all`：廣播指令給所有在線的 Agents。
- `@claude / @qwen`：直接指定特定 Agent 回答。
- `(無標籤)`：直接發問，由系統主管 LLM 自動判定分發對象。
- `/status`：查看所有 Agent 連線與模型狀態。
- `/history`：查看對話歷史紀錄。
- `/quit`：離開系統。

---
*Built with passion via AI Pair Programming.*
