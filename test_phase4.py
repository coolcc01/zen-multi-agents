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

    print("\n--- Test 1: @qwen @gemma Group Chat ---")
    user_msg1 = Message(
        sender="user",
        recipients=["qwen", "gemma"],
        content="@qwen @gemma 做文字接龍 第一句",
        msg_type=MessageType.TASK
    )
    state.add_message(user_msg1)

    for target in ["qwen", "gemma"]:
        agent = agents[target]
        history = state.get_messages_for(agent.name)
        print(f"[{target}] 讀取了 {len(history)} 條歷史訊息")
        reply = await agent.handle_message(user_msg1, history=history)
        state.add_message(reply)
        print(f"[{reply.sender} -> {reply.recipients}]: {reply.content[:50]}...")

    print("\n--- Test 2: User talks to @gpt-oss privately ---")
    user_msg2 = Message(
        sender="user",
        recipients=["gpt-oss"],
        content="@gpt-oss 幫我寫個簡單的 hello world",
        msg_type=MessageType.TASK
    )
    state.add_message(user_msg2)

    agent_gpt = agents["gpt-oss"]
    history_gpt = state.get_messages_for(agent_gpt.name)
    print(f"[gpt-oss] 讀取了 {len(history_gpt)} 條歷史訊息 (Should be 1, isolating qwen/gemma's chat)")
    reply_gpt = await agent_gpt.handle_message(user_msg2, history=history_gpt)
    state.add_message(reply_gpt)
    print(f"[{reply_gpt.sender} -> {reply_gpt.recipients}]: {reply_gpt.content[:50]}...")

    print("\n--- /history Output (Read Receipts) ---")
    for msg in state.messages:
        read_status = f" [已讀: {', '.join(sorted(msg.read_by))}]" if msg.read_by else ""
        print(f"{msg.sender} -> {msg.recipients}: {msg.content[:30]}{read_status}")

    for agent in agents.values():
        await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
