import os

from dotenv import load_dotenv
from openai import OpenAI

try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None

load_dotenv()


class LLMClient:
    def __init__(self):
        api_key = os.getenv("API_KEY")
        if not api_key:
            raise ValueError("Missing API_KEY in environment.")

        self.model_name = os.getenv("MODEL_NAME", "deepseek-chat")
        self.base_url = os.getenv("BASE_URL")
        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
        )
        self.langchain_model = None
        if ChatOpenAI is not None:
            self.langchain_model = ChatOpenAI(
                model=self.model_name,
                api_key=api_key,
                base_url=self.base_url,
                temperature=0,
            )

    def bind_tools(self, tools):
        if self.langchain_model is None:
            raise RuntimeError("LangChain is not installed.")
        return self.langchain_model.bind_tools(tools)

    @property
    def supports_langchain(self):
        return self.langchain_model is not None

    @staticmethod
    def _normalize_messages(messages):
        normalized = []
        for msg in messages or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if not role:
                continue

            item = {"role": role}
            if "content" in msg:
                item["content"] = msg.get("content")
            if "tool_calls" in msg:
                item["tool_calls"] = msg.get("tool_calls")
            if "tool_call_id" in msg:
                item["tool_call_id"] = msg.get("tool_call_id")
            normalized.append(item)
        return normalized

    def chat(self, messages, tools=None, stream=False, **kwargs):
        norm_messages = self._normalize_messages(messages)
        if not norm_messages:
            raise ValueError("messages cannot be empty after normalization.")

        params = {
            "model": self.model_name,
            "messages": norm_messages,
            "stream": stream,
        }
        if tools:
            params["tools"] = tools
        params.update(kwargs)

        try:
            return self.client.chat.completions.create(**params)
        except Exception as e:
            raise RuntimeError(f"LLM chat call failed: {e}") from e
