"""A test MCP client side of the Tasks extension (io.modelcontextprotocol/tasks, protocol 2026-07-28): it declares the
extension, claims `resultType: "task"` results, and can send tasks/get, tasks/update and tasks/cancel."""
from typing import Any, Literal

import mcp_types as types
from mcp.client.extension import ClientExtension, ResultClaim
from mcp_types import RequestParams, Result
from pydantic import ConfigDict

TASKS = "io.modelcontextprotocol/tasks"


class TaskHandle(Result):
    model_config = ConfigDict(extra="allow")
    result_type: Literal["task"] = "task"
    task_id: str
    status: str
    status_message: str | None = None


class Detailed(Result):
    model_config = ConfigDict(extra="allow")
    task_id: str
    status: str
    status_message: str | None = None


class Ack(Result):
    model_config = ConfigDict(extra="allow")


class TaskId(RequestParams):
    task_id: str


class TaskUpdate(RequestParams):
    task_id: str
    input_responses: dict[str, Any]


class GetReq(types.Request[TaskId, Literal["tasks/get"]]):
    method: Literal["tasks/get"] = "tasks/get"
    params: TaskId


class CancelReq(types.Request[TaskId, Literal["tasks/cancel"]]):
    method: Literal["tasks/cancel"] = "tasks/cancel"
    params: TaskId


class UpdateReq(types.Request[TaskUpdate, Literal["tasks/update"]]):
    method: Literal["tasks/update"] = "tasks/update"
    params: TaskUpdate


class TasksClient(ClientExtension):
    identifier = TASKS

    def claims(self):
        async def resolve(handle, ctx):  # tests drive polling themselves
            return types.CallToolResult(content=[types.TextContent(type="text", text=handle.task_id)], structured_content={"task": handle.model_dump(by_alias=True)})
        return [ResultClaim(result_type="task", model=TaskHandle, resolve=resolve)]


async def get(session, tid: str) -> dict:
    return (await session.send_request(GetReq(params=TaskId(task_id=tid)), Detailed)).model_dump(by_alias=True, exclude_none=True)


async def cancel(session, tid: str) -> dict:
    return (await session.send_request(CancelReq(params=TaskId(task_id=tid)), Ack)).model_dump(by_alias=True, exclude_none=True)


async def update(session, tid: str, responses: dict) -> dict:
    return (await session.send_request(UpdateReq(params=TaskUpdate(task_id=tid, input_responses=responses)), Ack)).model_dump(by_alias=True)
