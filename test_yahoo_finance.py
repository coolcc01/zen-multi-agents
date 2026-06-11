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
            name=name,
            display_name=name.upper(),
            base_url=config["local_agents"][name]["base_url"],
            model=config["local_agents"][name]["model"],
            timeout=240 # 爬三個大網頁並翻譯需要較長時間，放寬 timeout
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

    # 1. 讓 GPT-OSS 執行跨國爬蟲任務
    print("\n--- 階段一：啟動 GPT-OSS 跨國情資爬蟲 ---")
    prompt = """@gpt-oss 請使用 read_url 工具依序讀取以下三個網頁：
1. https://tw.stock.yahoo.com/ (台灣 Yahoo 股市)
2. https://finance.yahoo.com/ (美國 Yahoo Finance)
3. https://finance.yahoo.co.jp/ (日本 Yahoo Finance)

請為每個網站擷取「前三則頭條新聞」，並將非中文的內容精準翻譯成繁體中文，最後用條列式匯總成一份『中英日財經早報』。"""
    
    report_reply = await chat("user", ["gpt-oss"], prompt)
    
    # 2. 將報告交給 Qwen 與 Gemma 討論
    if report_reply:
        print("\n--- 階段二：Qwen 與 Gemma 的全球市場關聯性分析 ---")
        discussion_prompt = (
            f"以下是 GPT-OSS 剛跨國爬取並翻譯的中、美、日 Yahoo 財經頭條早報：\n\n"
            f"【跨國財經情資】:\n{report_reply.content}\n\n"
            f"請 @qwen 和 @gemma 根據這份新聞，討論今日全球市場的潛在關聯性與重大投資風險。\n"
            f"請 Qwen 先發表綜合看法，Gemma 再針對 Qwen 的觀點進行補充或反駁。"
        )
        await chat("user", ["qwen", "gemma"], discussion_prompt)

    for agent in agents.values():
        await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
