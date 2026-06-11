import asyncio
from core.state import ConversationState, Message, MessageType

async def run_test():
    print("\n========================================")
    print("💾 系統大腦持久化 (Persistence) 測試")
    print("========================================")
    
    print("Initializing ConversationState...")
    # 初始化時，它會自動觸發 load_from_file()
    state = ConversationState()
    
    print(f"\n目前大腦中載入的歷史對話數: {len(state.messages)} 條")
    for i, msg in enumerate(state.messages):
        print(f"  [{i+1}] {msg.sender} -> {msg.recipients}: {msg.content}")

    # 模擬使用者發送新訊息
    new_msg = Message(
        sender="user",
        recipients=["all"],
        content=f"這是一則測試訊息！目前大腦總容量將變成 {len(state.messages) + 1} 條。",
        msg_type=MessageType.TASK
    )
    
    print("\n[動作] 新增一筆訊息 (觸發 Auto-Save)...")
    state.add_message(new_msg)
    
    print("✅ 執行結束！您可以再次執行此腳本，看看記憶是否會延續。")

if __name__ == "__main__":
    asyncio.run(run_test())
