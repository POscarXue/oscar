# llm.py
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()  # 加载环境变量

class LLMClient:
    def __init__(self):
        # 通过环境变量配置，轻松切换不同厂商
        self.client = OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("BASE_URL")
        )
        self.model = os.getenv("MODEL_NAME", "deepseek-v3.2")
        
    def chat(self, messages, tools=None):
        """        
        统一的对话入口，屏蔽底层差异        
        参数:            
        messages: 对话历史列表            
        tools: 工具定义列表（可选）        
        返回:            
        OpenAI API 的响应对象        
        """
        params = {            
            "model": self.model,            
            "messages": messages,        
        }        
        if tools:            
            params["tools"] = tools        # 这里为了演示简洁，暂不开启流式输出        
        print(params)
        return self.client.chat.completions.create(**params)