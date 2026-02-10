# message.py

def user_msg(content):
    """
    生成用户消息对象
    """
    return {"role": "user", "content": content}


def assistant_msg(content=None, tool_calls=None):
    """
    生成助手消息对象
    - content: 文本回复（可选）
    - tool_calls: 工具调用请求（可选）
    """
    msg = {"role": "assistant"}
    if content:
        msg["content"] = content
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def tool_msg(tool_call_id, content):
    """
    生成工具消息对象
    - tool_call_id: 工具调用 ID（必须与 assistant_msg 中的 ID 对应）
    - content: 工具执行的实际返回结果
    """
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": str(content)
    }