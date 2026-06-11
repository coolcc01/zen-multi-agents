import asyncio
import yaml
from pathlib import Path
from agents.local_llm_agent import LocalLLMAgent
from core.state import ConversationState, Message, MessageType

async def run_test():
    config_file = Path("config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    agent_gpt = LocalLLMAgent(
        name="gpt-oss",
        display_name="GPT-OSS",
        base_url=config["local_agents"]["gpt-oss"]["base_url"],
        model=config["local_agents"]["gpt-oss"]["model"],
        timeout=120
    )

    state = ConversationState()

    print("\n--- [1] 模擬 Qwen 自己說了一句話 (GPT-OSS 不在場) ---")
    msg1 = Message(
        sender="qwen",
        recipients=["user"],
        content="我最喜歡的動物是水豚！",
        msg_type=MessageType.REPLY
    )
    state.add_message(msg1)

    print("\n--- [2] 使用者向 GPT-OSS 提問 ---")
    msg2 = Message(
        sender="user",
        recipients=["gpt-oss"],
        content="@gpt-oss 剛剛 qwen 說他最喜歡的動物是什麼？",
        msg_type=MessageType.TASK
    )
    state.add_message(msg2)

    history_gpt = state.get_messages_for("gpt-oss")
    print(f"GPT-OSS 當前的歷史記憶包含 {len(history_gpt)} 條訊息。")
    
    print("Sending request to GPT-OSS...")
    reply = await agent_gpt.handle_message(msg2, history=history_gpt, global_state=state)
    
    print(f"\nFinal Response [{reply.sender}]:\n{reply.content}\n")

    await agent_gpt.close()

if __name__ == "__main__":
    asyncio.run(run_test())
