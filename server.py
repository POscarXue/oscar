import uuid

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from tool_agent import ToolAgent

load_dotenv()
app = FastAPI()
my_agent = ToolAgent()

def _as_bool(value, default=True):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


@app.post("/query")
async def query_endpoint(request: Request):
    data = await request.json()

    chat_id = data.get("chatId", str(uuid.uuid4()))
    request_id = data.get("requestId", str(uuid.uuid4()))
    agent = data.get("agent", "auto")
    role = data.get("role", "user")
    stream = _as_bool(data.get("stream", True), default=True)
    content = data.get("content", {})
    user_text = content.get("text") or data.get("query", "")

    references = data.get("references", [])
    params = data.get("params", {})
    page = data.get("page", {})
    run_id = str(uuid.uuid4())

    print(
        f"requestId={request_id} chatId={chat_id} agent={agent} role={role} "
        f"stream={stream} refs={len(references)} runId={run_id} text={user_text[:80]}"
    )
    if params:
        print(f"params={params}")
    if page:
        print(f"page={page}")

    if not stream:
        output = my_agent.chat(user_input=user_text, chat_id=chat_id)
        return JSONResponse(
            {
                "requestId": request_id,
                "chatId": chat_id,
                "runId": run_id,
                "acceptedAgent": agent,
                "output": output,
            }
        )

    stream_source = my_agent.astream_chat(user_text, chat_id, run_id)

    return StreamingResponse(
        stream_source,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.post("/upload")
async def upload_endpoint(request: Request):
    data = await request.json()
    request_id = data.get("requestId", str(uuid.uuid4()))
    chat_id = data.get("chatId", str(uuid.uuid4()))
    ref_type = data.get("type")
    name = data.get("name", "")
    mime_type = data.get("mimeType", "application/octet-stream")
    size_bytes = data.get("sizeBytes")
    sha256 = data.get("sha256")

    if ref_type not in {"file", "image"}:
        return JSONResponse(
            {
                "requestId": request_id,
                "chatId": chat_id,
                "error": "type must be 'file' or 'image'",
            },
            status_code=400,
        )
    if not name:
        return JSONResponse(
            {"requestId": request_id, "chatId": chat_id, "error": "name is required"},
            status_code=400,
        )
    if size_bytes is None:
        return JSONResponse(
            {"requestId": request_id, "chatId": chat_id, "error": "sizeBytes is required"},
            status_code=400,
        )

    prefix = "f" if ref_type == "file" else "i"
    reference_id = f"{prefix}{str(uuid.uuid4())[:8]}"
    file_url = f"https://files.example.local/chat/{chat_id}/{reference_id}"
    upload_url = f"https://upload.example.local/chat/{chat_id}/{reference_id}"

    response = {
        "requestId": request_id,
        "chatId": chat_id,
        "reference": {
            "referenceId": reference_id,
            "type": ref_type,
            "name": name,
            "mimeType": mime_type,
            "sizeBytes": size_bytes,
            "url": file_url,
            "meta": {"origin": "upload"},
        },
        "upload": {
            "url": upload_url,
            "method": "PUT",
            "headers": {"Content-Type": mime_type},
        },
    }
    if sha256:
        response["reference"]["sha256"] = sha256

    return JSONResponse(response)


@app.post("/view")
async def view_endpoint(request: Request):
    data = await request.json()
    request_id = data.get("requestId", str(uuid.uuid4()))
    view_id = data.get("viewId")
    if not view_id:
        return JSONResponse(
            {"requestId": request_id, "error": "viewId is required"},
            status_code=400,
        )

    view = my_agent.get_view(view_id)
    if not view:
        return JSONResponse(
            {"requestId": request_id, "error": f"viewId not found: {view_id}"},
            status_code=404,
        )

    return JSONResponse(
        {
            "requestId": request_id,
            "viewId": view["viewId"],
            "toolId": view["toolId"],
            "viewType": view["viewType"],
            "payload": view["payload"],
        }
    )


@app.post("/submit")
async def submit_endpoint(request: Request):
    data = await request.json()
    request_id = data.get("requestId", str(uuid.uuid4()))
    run_id = data.get("runId")
    tool_id = data.get("toolId")
    payload = data.get("payload")

    if not tool_id:
        return JSONResponse(
            {"requestId": request_id, "accepted": False, "error": "toolId is required"},
            status_code=400,
        )

    print(f"submit toolId={tool_id} runId={run_id} payload={payload}")
    return JSONResponse(
        {
            "requestId": request_id,
            "accepted": True,
            "runId": run_id,
            "toolId": tool_id,
        }
    )


if __name__ == "__main__":
    print("Agent gateway service started at :8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
