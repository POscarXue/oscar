# tool_agent.py
import json
import traceback
from llm import LLMClient
from tools import registry  # 导入工具注册表
from message import user_msg, assistant_msg, tool_msg

class ToolAgent:
    def __init__(self):
        self.llm = LLMClient()  # 大脑
        self.tools = registry   # 工具箱
        # self.messages 记忆系统
        self.messages = [{
            "role": "system", 
            "content": "你是一个全能助手，可以调用工具获取实时信息。如果觉得已经足够回复用户了，就不用再调用工具了。"
        }]

    def chat(self, user_input):
        """
        支持工具调用的 ReAct 循环入口
        """
        # 1. 存入用户问题
        self.messages.append(user_msg(user_input))
        
        # 设置最大循环次数，防止 Agent 陷入死循环
        max_turns = 5
        turn_count = 0
        
        while turn_count < max_turns:
            turn_count += 1
            # 2. 调用 LLM（带上 tools 定义）
            print(f"\n🤖 [Thinking] 第 {turn_count} 轮思考...")
            
            response = self.llm.chat(
                messages=self.messages,
                tools=self.tools.schemas  # 关键：把工具说明书发给 LLM
            )
            response_msg = response.choices[0].message
            
            # 3. 判断 LLM 的意图
            tool_calls = response_msg.tool_calls
            
            if tool_calls:
                # === 情况 A: LLM 想要调用工具 ===
                # A1. 先把 LLM 的"调用指令"存入记忆（这步不能省！）
                ai_msg_dict = assistant_msg(
                    content=response_msg.content,
                    tool_calls=tool_calls
                )
                self.messages.append(ai_msg_dict)
                
                # A2. 遍历所有工具调用请求
                for tool_call in tool_calls:
                    func_name = tool_call.function.name
                    func_args = tool_call.function.arguments
                    call_id = tool_call.id
                    
                    print(f"✋ [Action] 正在调用工具: {func_name} ...")
                    
                    # A3. 执行真正的 Python 代码
                    tool_result = self.tools.execute(func_name, func_args)
                    
                    # A4. 构建 Tool Message（观察结果）
                    # 关键：一定要带上 call_id，否则 LLM 会报错
                    tm = tool_msg(tool_call_id=call_id, content=tool_result)
                    self.messages.append(tm)
                    
                    # 截取前 50 个字符显示，避免控制台刷屏
                    print(f"👀 [Observation] 工具返回: {str(tool_result)[:100]}...")
                
                # A5. 循环继续 -> 回到 while 开头，把结果发给 LLM 让其总结
            else:
                # === 情况 B: LLM 没调工具，直接回复 ===
                content = response_msg.content
                self.messages.append(assistant_msg(content=content))
                return content
                
        return "❌ 任务太复杂，超过最大循环次数。"

# --- 演示代码 ---
if __name__ == "__main__":
    # 确保 .env 里配置了 API_KEY 和 SERPAPI_API_KEY
    agent = ToolAgent()
    print("=== 集成工具的AI助手已启动 ===")
    print("输入 'exit' 或 'q' 退出对话\n")
    
    while True:
        try:
            user_input = input("\n👤 你：").strip()
            
            if user_input.lower() in ['exit', 'q', '退出']:
                print("\n👏 再见！")
                break
                
            if not user_input:
                continue
                
            final_answer = agent.chat(user_input)
            
            print("\n" + "=" * 30)
            print(f"🤖 Final Answer:\n{final_answer}")
            print("=" * 30)
            
        except KeyboardInterrupt:
            print("\n\n 🙏 检测到中断，退出程序")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")
            traceback.print_exc()