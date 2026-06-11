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
            timeout=180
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

    # 1. 讓 GPT-OSS 查詢 CPI (發揮他完美的工具能力)
    print("\n--- 階段一：啟動 GPT-OSS 網路搜查 ---")
    cpi_reply = await chat(
        "user", 
        ["gpt-oss"], 
        "@gpt-oss 請使用 search_web 工具搜尋「最新的美國 CPI 數據 (US CPI latest data)」，並用簡短的條列式整理出數據重點。"
    )
    
    # 2. 將查詢結果交給 Qwen 與 Gemma 討論
    if cpi_reply:
        print("\n--- 階段二：Qwen 與 Gemma 的美股走向激辯 ---")
        discussion_prompt = (
            f"以下是 GPT-OSS 剛從網路上查到的最新美國 CPI 數據情報：\n\n"
            f"【GPT-OSS 報告】:\n{cpi_reply.content}\n\n"
            f"請 Qwen 和 Gemma 根據這份真實數據，簡短探討未來美股的可能走向。\n"
            f"Qwen 請從「多頭(樂觀)」的角度發言；Gemma 請從「空頭(保守/悲觀)」的角度回應。請 Qwen 先說。"
        )
        await chat("user", ["qwen", "gemma"], discussion_prompt)

    for agent in agents.values():
        await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
