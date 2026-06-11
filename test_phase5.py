import asyncio
import yaml
from pathlib import Path
from agents.local_llm_agent import LocalLLMAgent
from core.router import Router
from core.state import ConversationState, Message, MessageType

async def run_test():
    config_file = Path("config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    agents = {}
    local_configs = config.get("local_agents", {})
    for name, cfg in local_configs.items():
        agent = LocalLLMAgent(
            name=name,
            display_name=cfg.get("display_name", name),
            base_url=cfg["base_url"],
            model=cfg["model"],
            timeout=120
        )
        await agent.is_available()
        agents[name] = agent

    state = ConversationState()

    print("\n--- Test: Tool Calling with gpt-oss ---")
    user_msg = Message(
        sender="user",
        recipients=["gpt-oss"],
        content="@gpt-oss 請使用 bash 指令幫我列出目前資料夾底下有哪些檔案？",
        msg_type=MessageType.TASK
    )
    state.add_message(user_msg)

    agent_gpt = agents["gpt-oss"]
    history_gpt = state.get_messages_for(agent_gpt.name)
    
    print("Sending request to GPT-OSS...")
    reply_gpt = await agent_gpt.handle_message(user_msg, history=history_gpt)
    state.add_message(reply_gpt)
    print(f"\nFinal Response [{reply_gpt.sender}]:\n{reply_gpt.content}\n")

    for agent in agents.values():
        await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
