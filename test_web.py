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
    for name in ["qwen", "gemma", "gpt-oss"]:
        agents[name] = LocalLLMAgent(
            name=name,
            display_name=name.upper(),
            base_url=config["local_agents"][name]["base_url"],
            model=config["local_agents"][name]["model"],
            timeout=120
        )
    
    state = ConversationState()

    print("\n========================================")
    print("🌐 網路讀取能力平行測試 (read_url)")
    print("========================================")

    content = "請使用工具去讀取網頁：https://en.wikipedia.org/wiki/Turing_test ，並用繁體中文以一句話總結「圖靈測試」的核心定義。"
    
    msg = Message(
        sender="user", 
        recipients=["qwen", "gemma", "gpt-oss"], 
        content=content, 
        msg_type=MessageType.TASK
    )
    state.add_message(msg)
    
    print(f"\n👨 user -> ['qwen', 'gemma', 'gpt-oss']:\n{content}\n")

    # 同步執行三個 Agent
    async def fetch_reply(agent):
        history = state.get_messages_for(agent.name)
        print(f"  > 🤖 {agent.name.upper()} 開始行動...")
        reply = await agent.handle_message(msg, history=history, global_state=state)
        print(f"\n  [🎯 {agent.name.upper()} 的最終報告]:\n{reply.content}\n")
        return reply

    tasks = [fetch_reply(agents[name]) for name in agents]
    replies = await asyncio.gather(*tasks)

    for reply in replies:
        state.add_message(reply)

    for agent in agents.values():
        await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
