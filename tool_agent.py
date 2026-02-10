import json
import time
import uuid

from llm import LLMClient
from message import assistant_msg, tool_msg, user_msg
from tools import google_search, registry

try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.tools import tool
except Exception:
    AIMessage = None
    HumanMessage = None
    SystemMessage = None
    ToolMessage = None
    tool = None

try:
    from langgraph.prebuilt import create_react_agent
except Exception:
    create_react_agent = None


if tool is not None:
    @tool("google_search")
    def google_search_tool(query: str) -> str:
        """当用户询问当前事件、新闻、天气或不知道的信息时，使用此工具进行搜索。"""
        return google_search(query)
else:
    google_search_tool = None


class ToolAgent:
    def __init__(self):
        self.llm = LLMClient()
        self.tools = registry
        self.system_prompt = "你是一个全能助手，可以调用工具获取实时信息。如果信息已足够，请直接回答用户。"
        self.chat_memories = {}
        self.views = {}

        self.mode = "openai"  # openai | langchain | langgraph
        self.bound_model = None
        self.agent_executor = None

        if create_react_agent is not None and self.llm.supports_langchain and google_search_tool is not None:
            self.agent_executor = create_react_agent(self.llm.langchain_model, [google_search_tool])
            self.mode = "langgraph"
        elif self.llm.supports_langchain and HumanMessage is not None:
            lc_tools = self.tools.to_langchain_tools()
            if lc_tools:
                self.bound_model = self.llm.bind_tools(lc_tools)
                self.mode = "langchain"

    def _get_memory(self, chat_id):
        if chat_id not in self.chat_memories:
            if self.mode in {"langchain", "langgraph"}:
                self.chat_memories[chat_id] = [SystemMessage(content=self.system_prompt)]
            else:
                self.chat_memories[chat_id] = [{"role": "system", "content": self.system_prompt}]
        return self.chat_memories[chat_id]

    @staticmethod
    def _event(event_type, **fields):
        payload = {
            "type": event_type,
            "timestamp": int(time.time()),
        }
        payload.update(fields)
        return f"data: {json.dumps(payload, ensure_ascii=False)}\\n\\n"

    @staticmethod
    def _content_to_text(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        chunks.append(text)
                elif isinstance(item, str):
                    chunks.append(item)
            return "".join(chunks)
        return str(content or "")

    @staticmethod
    def _tool_call_fields(tool_call):
        if isinstance(tool_call, dict):
            func = tool_call.get("function", {})
            return (
                tool_call.get("id") or str(uuid.uuid4()),
                func.get("name"),
                func.get("arguments", "{}"),
            )
        func = getattr(tool_call, "function", None)
        return (
            getattr(tool_call, "id", str(uuid.uuid4())),
            getattr(func, "name", None),
            getattr(func, "arguments", "{}"),
        )

    @staticmethod
    def _normalize_tool_calls(tool_calls):
        out = []
        for tc in tool_calls or []:
            if isinstance(tc, dict):
                out.append(tc)
            else:
                out.append(
                    {
                        "id": getattr(tc, "id", str(uuid.uuid4())),
                        "type": getattr(tc, "type", "function"),
                        "function": {
                            "name": getattr(getattr(tc, "function", None), "name", None),
                            "arguments": getattr(getattr(tc, "function", None), "arguments", "{}"),
                        },
                    }
                )
        return out

    @staticmethod
    def _extract_langgraph_final_text(result):
        if isinstance(result, dict):
            msgs = result.get("messages") or []
            for msg in reversed(msgs):
                content = getattr(msg, "content", None)
                if content is None and isinstance(msg, dict):
                    content = msg.get("content")
                if content:
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        parts = []
                        for chunk in content:
                            if isinstance(chunk, dict) and chunk.get("text"):
                                parts.append(chunk["text"])
                            elif isinstance(chunk, str):
                                parts.append(chunk)
                        return "".join(parts)
        return ""

    def get_view(self, view_id):
        return self.views.get(view_id)

    def chat(self, user_input, chat_id="default"):
        if self.mode == "langgraph" and self.agent_executor is not None:
            result = self.agent_executor.invoke({"messages": [("system", self.system_prompt), ("user", user_input)]})
            return self._extract_langgraph_final_text(result)

        final_text = ""
        for raw in self.stream_chat(user_input=user_input, chat_id=chat_id, run_id=str(uuid.uuid4())):
            if not raw.startswith("data: "):
                continue
            data = json.loads(raw[6:].strip())
            if data.get("type") == "message.delta":
                final_text += data.get("delta", "")
        return final_text

    async def astream_chat(self, user_input, chat_id, run_id):
        if self.mode != "langgraph" or self.agent_executor is None:
            for item in self.stream_chat(user_input, chat_id, run_id):
                yield item
            return

        yield self._event("run.start", runId=run_id, chatId=chat_id)
        content_id = str(uuid.uuid4())
        yield self._event("content.start", contentId=content_id, runId=run_id)

        message_id = None
        tool_run_to_id = {}

        try:
            inputs = {"messages": [("system", self.system_prompt), ("user", user_input)]}
            async for event in self.agent_executor.astream_events(inputs, version="v1"):
                kind = event.get("event")

                if kind == "on_chat_model_stream":
                    chunk = (event.get("data") or {}).get("chunk")
                    content = getattr(chunk, "content", "") if chunk else ""
                    text = self._content_to_text(content)
                    if text:
                        if not message_id:
                            message_id = str(uuid.uuid4())
                            yield self._event("message.start", messageId=message_id, contentId=content_id)
                        yield self._event("message.delta", messageId=message_id, delta=text)

                elif kind == "on_tool_start":
                    tool_name = event.get("name") or "tool"
                    tool_input = (event.get("data") or {}).get("input", {})
                    tool_id = str(uuid.uuid4())
                    event_run_id = event.get("run_id")
                    if event_run_id:
                        tool_run_to_id[event_run_id] = tool_id

                    view_id = f"view_{tool_id}"
                    self.views[view_id] = {
                        "viewId": view_id,
                        "toolId": tool_id,
                        "viewType": "json_schema",
                        "payload": {
                            "type": "object",
                            "title": f"{tool_name} params",
                            "properties": {
                                "arguments": {
                                    "type": "string",
                                    "default": json.dumps(tool_input, ensure_ascii=False),
                                }
                            },
                        },
                    }

                    yield self._event(
                        "tool.start",
                        toolId=tool_id,
                        toolName=tool_name,
                        toolParams=json.dumps(tool_input, ensure_ascii=False),
                        contentId=content_id,
                        viewId=view_id,
                    )

                elif kind == "on_tool_end":
                    event_run_id = event.get("run_id")
                    tool_id = tool_run_to_id.get(event_run_id, str(uuid.uuid4()))
                    output = (event.get("data") or {}).get("output")
                    yield self._event("tool.result", toolId=tool_id, result=str(output))
                    yield self._event("tool.end", toolId=tool_id)

            if message_id:
                yield self._event("message.end", messageId=message_id)
            yield self._event("content.end", contentId=content_id)
            yield self._event("run.complete", runId=run_id)
        except Exception as e:
            yield self._event("run.error", runId=run_id, error=str(e))

    def _stream_langchain(self, messages, run_id, chat_id, content_id, max_turns):
        for _ in range(max_turns):
            response_msg: AIMessage = self.bound_model.invoke(messages)
            tool_calls = response_msg.tool_calls or []

            if tool_calls:
                messages.append(response_msg)

                for tool_call in tool_calls:
                    tool_id = tool_call.get("id") or str(uuid.uuid4())
                    func_name = tool_call.get("name")
                    func_args = tool_call.get("args") or {}
                    func_args_json = json.dumps(func_args, ensure_ascii=False)

                    view_id = f"view_{tool_id}"
                    self.views[view_id] = {
                        "viewId": view_id,
                        "toolId": tool_id,
                        "viewType": "json_schema",
                        "payload": {
                            "type": "object",
                            "title": f"{func_name} params",
                            "properties": {
                                "arguments": {
                                    "type": "string",
                                    "default": func_args_json,
                                }
                            },
                        },
                    }

                    yield self._event(
                        "tool.start",
                        toolId=tool_id,
                        contentId=content_id,
                        toolName=func_name,
                        toolParams=func_args_json,
                        viewId=view_id,
                    )
                    yield self._event("tool.args", toolId=tool_id, delta=func_args_json)

                    tool_result = self.tools.execute(func_name, func_args)
                    messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_id,
                            name=func_name,
                        )
                    )

                    yield self._event("tool.end", toolId=tool_id)
                    yield self._event("tool.result", toolId=tool_id, result=str(tool_result))
                continue

            content = self._content_to_text(response_msg.content)
            messages.append(response_msg)

            message_id = str(uuid.uuid4())
            yield self._event("message.start", messageId=message_id, contentId=content_id)
            yield self._event("message.delta", messageId=message_id, delta=content)
            yield self._event("message.end", messageId=message_id)
            yield self._event("content.end", contentId=content_id)
            yield self._event("run.complete", runId=run_id)
            return

        yield self._event("run.error", runId=run_id, error="任务超过最大循环次数")

    def _stream_openai(self, messages, run_id, content_id, max_turns):
        for _ in range(max_turns):
            response = self.llm.chat(messages=messages, tools=self.tools.schemas)
            response_msg = response.choices[0].message
            tool_calls = getattr(response_msg, "tool_calls", None) or []

            if tool_calls:
                normalized_calls = self._normalize_tool_calls(tool_calls)
                messages.append(
                    assistant_msg(
                        content=getattr(response_msg, "content", None),
                        tool_calls=normalized_calls,
                    )
                )

                for tool_call in tool_calls:
                    tool_id, func_name, func_args = self._tool_call_fields(tool_call)
                    view_id = f"view_{tool_id}"
                    self.views[view_id] = {
                        "viewId": view_id,
                        "toolId": tool_id,
                        "viewType": "json_schema",
                        "payload": {
                            "type": "object",
                            "title": f"{func_name} params",
                            "properties": {
                                "arguments": {
                                    "type": "string",
                                    "default": func_args
                                    if isinstance(func_args, str)
                                    else json.dumps(func_args, ensure_ascii=False),
                                }
                            },
                        },
                    }

                    yield self._event(
                        "tool.start",
                        toolId=tool_id,
                        contentId=content_id,
                        toolName=func_name,
                        toolParams=func_args,
                        viewId=view_id,
                    )
                    yield self._event(
                        "tool.args",
                        toolId=tool_id,
                        delta=func_args if isinstance(func_args, str) else json.dumps(func_args, ensure_ascii=False),
                    )

                    tool_result = self.tools.execute(func_name, func_args)
                    messages.append(tool_msg(tool_call_id=tool_id, content=tool_result))

                    yield self._event("tool.end", toolId=tool_id)
                    yield self._event("tool.result", toolId=tool_id, result=str(tool_result))
                continue

            content = getattr(response_msg, "content", "") or ""
            messages.append(assistant_msg(content=content))

            message_id = str(uuid.uuid4())
            yield self._event("message.start", messageId=message_id, contentId=content_id)
            yield self._event("message.delta", messageId=message_id, delta=content)
            yield self._event("message.end", messageId=message_id)
            yield self._event("content.end", contentId=content_id)
            yield self._event("run.complete", runId=run_id)
            return

        yield self._event("run.error", runId=run_id, error="任务超过最大循环次数")

    def stream_chat(self, user_input, chat_id, run_id):
        messages = self._get_memory(chat_id)
        if self.mode in {"langchain", "langgraph"}:
            messages.append(HumanMessage(content=user_input))
        else:
            messages.append(user_msg(user_input))

        max_turns = 5
        yield self._event("run.start", runId=run_id, chatId=chat_id)

        content_id = str(uuid.uuid4())
        yield self._event("content.start", contentId=content_id, runId=run_id)

        try:
            if self.mode == "langchain":
                yield from self._stream_langchain(messages, run_id, chat_id, content_id, max_turns)
            elif self.mode == "langgraph":
                # LangGraph streaming use async endpoint path, sync path falls back to invoke behavior.
                result = self.agent_executor.invoke({"messages": [("system", self.system_prompt), ("user", user_input)]})
                content = self._extract_langgraph_final_text(result)
                message_id = str(uuid.uuid4())
                yield self._event("message.start", messageId=message_id, contentId=content_id)
                yield self._event("message.delta", messageId=message_id, delta=content)
                yield self._event("message.end", messageId=message_id)
                yield self._event("content.end", contentId=content_id)
                yield self._event("run.complete", runId=run_id)
            else:
                yield from self._stream_openai(messages, run_id, content_id, max_turns)
        except Exception as e:
            yield self._event("run.error", runId=run_id, error=str(e))
