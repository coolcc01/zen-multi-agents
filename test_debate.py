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

    async def chat_sequential(sender, recipients, content):
        print(f"\n========================================")
        print(f"👨 {sender} -> {recipients}:\n{content}")
        print(f"========================================")
        msg = Message(sender=sender, recipients=recipients, content=content, msg_type=MessageType.TASK)
        state.add_message(msg)
        
        # 依序執行以確保上下文順序 (模擬對話流程)
        for target in recipients:
            if target in agents:
                history = state.get_messages_for(target)
                print(f"  > 🤖 {target.upper()} 思考中... (目前大腦記憶量: {len(history)} 條)")
                reply = await agents[target].handle_message(msg, history=history, global_state=state)
                state.add_message(reply)
                print(f"  > 💬 {reply.sender}:\n{reply.content}\n")

    # 第一階段：隔離辯論
    await chat_sequential(
        "user", 
        ["qwen", "gemma"], 
        "請簡短辯論先有雞還是先有蛋。Qwen主張先有雞，gemma主張先有蛋。請Qwen先說，Gemma再回應，不用太長。"
    )
    
    # 第二階段：突擊測試第三方
    await chat_sequential(
        "user", 
        ["gpt-oss"], 
        "@gpt-oss 剛剛Qwen和Gemma的辯論結果你知道嗎？"
    )
    
    # 第三階段：跨部門溝通與回報
    await chat_sequential(
        "user", 
        ["gemma", "gpt-oss"], 
        "@gemma 請跟 @gpt-oss 簡短說明剛才的辯論結果。說明完畢後，請 @gpt-oss 根據Gemma的說明，回報你收到的總結。"
    )

    for agent in agents.values():
        await agent.close()

if __name__ == "__main__":
    asyncio.run(run_test())
