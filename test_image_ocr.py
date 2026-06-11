import asyncio
import yaml
from pathlib import Path
from agents.local_llm_agent import LocalLLMAgent
from core.state import ConversationState, Message, MessageType

async def run_test():
    config_file = Path("config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    agents = {}
    for name in ["gpt-oss", "qwen", "gemma"]:
        agents[name] = LocalLLMAgent(
            name=name, display_name=name.upper(),
            base_url=config["local_agents"][name]["base_url"],
            model=config["local_agents"][name]["model"],
            timeout=300 # 預留時間給爬蟲下載與 OCR 解析
        )
        
    state = ConversationState()

    async def chat(sender, recipients, content):
        print(f"\n========================================")
        print(f"👨 {sender} -> {recipients}:\n{content}")
        print(f"========================================")
        msg = Message(sender=sender, recipients=recipients, content=content, msg_type=MessageType.TASK)
        state.add_message(msg)
        
        last_reply = None
        for target in recipients:
            if target in agents:
                history = state.get_messages_for(target)
                print(f"  > 🤖 {target.upper()} 思考中...")
                reply = await agents[target].handle_message(msg, history=history, global_state=state)
                state.add_message(reply)
                print(f"  > 💬 {reply.sender}:\n{reply.content}\n")
                last_reply = reply
        return last_reply

    print("\n--- 階段一：啟動 GPT-OSS 視覺情報決策流程 ---")
    prompt = """@gpt-oss 請發揮你的能力完成以下一連串任務：
1. 請使用 `python_repl` 工具寫一段爬蟲腳本：使用 httpx 與 BeautifulSoup 去 `https://tw.stock.yahoo.com/` 網頁找出第一張有 src 的 <img> 標籤（建議過濾掉 icon 或 logo，盡量找網址包含 jpg/png/webp 的大圖），將其下載儲存為 `headline.jpg`。
2. 下載成功後，請使用 `read_image` 工具對 `headline.jpg` 進行 OCR 解析。
3. 由你自主判斷解析結果：
   - 如果解析出來的文字是亂碼、空白，或者只是一張單純的風景/人物照（無財經情報價值），請直接回報：「這是一張無文字情報的照片，不予討論」。
   - 如果解析出的文字具有明確的新聞或財經意義，請明確地 Tag `@qwen` 與 `@gemma`，請他們針對你從圖片中找到的線索進行風險討論。"""
    
    reply = await chat("user", ["gpt-oss"], prompt)

    # 模擬 Router 路由行為：如果 GPT-OSS 的回覆中提到了其他 Agent，自動將對話轉發給他們
    if reply and ("@qwen" in reply.content.lower() or "@gemma" in reply.content.lower()):
        print("\n--- 階段二：GPT-OSS 判斷圖片具備情報價值，觸發團隊討論 ---")
        await chat("gpt-oss", ["qwen", "gemma"], reply.content)
    else:
        print("\n--- 任務結束：圖片無明顯文字，未觸發討論 ---")

if __name__ == "__main__":
    asyncio.run(run_test())
