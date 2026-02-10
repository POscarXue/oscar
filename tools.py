# tools.py
import inspect
import json
import os
from functools import wraps

from serpapi import GoogleSearch
try:
    from langchain_core.tools import StructuredTool
except Exception:
    StructuredTool = None


class ToolRegistry:
    """工具注册中心：管理所有可用工具"""

    def __init__(self):
        self.tools = {}
        self.schemas = []

    def register(self, func):
        """
        魔法装饰器：自动将 Python 函数转换为 OpenAI Tool Schema
        """
        name = func.__name__
        doc = func.__doc__ or "No description"

        sig = inspect.signature(func)
        params = {"type": "object", "properties": {}, "required": []}

        for param_name, param in sig.parameters.items():
            params["properties"][param_name] = {
                "type": "string",
                "description": f"参数 {param_name}",
            }
            if param.default == inspect.Parameter.empty:
                params["required"].append(param_name)

        self.schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": doc,
                    "parameters": params,
                },
            }
        )

        self.tools[name] = func

        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper

    def to_langchain_tools(self):
        if StructuredTool is None:
            return []
        out = []
        for name, func in self.tools.items():
            out.append(
                StructuredTool.from_function(
                    func=func,
                    name=name,
                    description=func.__doc__ or "No description",
                )
            )
        return out

    def execute(self, name, args_json):
        """执行器：根据 LLM 的指令运行代码"""
        if name in self.tools:
            try:
                args = json.loads(args_json) if isinstance(args_json, str) else args_json
                print(f"⚙️ [System] 正在调用工具: {name} 参数: {args}")
                return self.tools[name](**args)
            except Exception as e:
                return f"Error: {str(e)}"
        return "Tool not found"


registry = ToolRegistry()


@registry.register
def google_search(query: str):
    """当用户询问当前事件、新闻、天气或不知道的信息时，使用此工具进行搜索。"""
    print(f"🔎 [Search] 正在搜索: {query}")
    try:
        search = GoogleSearch(
            {
                "q": query,
                "api_key": os.getenv("SERPAPI_API_KEY"),
            }
        )
        results = search.get_dict().get("organic_results", [])[:3]

        if not results:
            return "没有找到相关的搜索结果。"

        summary = ""
        for r in results:
            summary += f"标题: {r.get('title')}\\n摘要: {r.get('snippet')}\\n链接: {r.get('link')}\\n\\n"
        return summary

    except Exception as e:
        return f"搜索失败: {e}"
