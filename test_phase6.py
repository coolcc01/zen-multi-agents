import asyncio
import yaml
from pathlib import Path
from agents.local_llm_agent import LocalLLMAgent
from core.state import ConversationState, Message, MessageType

async def run_test():
    config_file = Path("config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    agent = LocalLLMAgent(
        name="gpt-oss",
        display_name="GPT-OSS",
        base_url=config["local_agents"]["gpt-oss"]["base_url"],
        model=config["local_agents"]["gpt-oss"]["model"],
        timeout=120
    )
    await agent.is_available()

    state = ConversationState()

    print("\n--- Test: Advanced Tool Calling (python_repl) ---")
    user_msg = Message(
        sender="user",
        recipients=["gpt-oss"],
        content="@gpt-oss 請寫一段 python 程式碼幫我計算 2 的 30 次方減去 500 是多少？請使用 python_repl 工具執行並告訴我答案。",
        msg_type=MessageType.TASK
    )
    state.add_message(user_msg)

    history = state.get_messages_for(agent.name)
    print("Sending request to GPT-OSS...")
    reply = await agent.handle_message(user_msg, history=history)
    
    print(f"\nFinal Response [{reply.sender}]:\n{reply.content}\n")

    await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
