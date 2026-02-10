# agent.py (基础版)
from llm import LLMClient
class SimpleAgent:    
    def __init__(self):        
        self.llm = LLMClient()        
        # 初始化记忆，设定基础背景        
        self.messages = [{"role": "system", "content": "你是一个乐于助人的AI助手。"}]  
          
    def chat(self, user_input):        
        # 1. 接收：将用户输入存入记忆        
        self.messages.append({"role": "user", "content": user_input})        
        # 2. 思考：带着所有历史记录去请求 LLM        
        response = self.llm.chat(self.messages)        
        content = response.choices[0].message.content        
        # 3. 闭环：将 AI 的回答也存入记忆        
        self.messages.append({"role": "assistant", "content": content})        
        return content

# system: 设定 AI 的身份和行为规则{"role": "system", "content": "你是一个乐于助人的AI助手。"}# user: 用户的输入{"role": "user", "content": "我叫小明"}# assistant: AI 的回答{"role": "assistant", "content": "你好小明，很高兴认识你！"}
