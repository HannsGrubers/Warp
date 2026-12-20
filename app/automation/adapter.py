"""Warp's local Model Context Protocol adapter, using the official Python SDK.

No remote transport, shell tool, arbitrary file reader or free-form job JSON.
This process may disappear at any time without owning a running reconstruction.
"""

from __future__ import annotations

import re
from functools import partial

import anyio
import mcp
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from automation.channel import request
from automation.models import SCHEMAS
from automation.policy import Problem, canonical, read_profile
from automation.service import available, safe_failure
from studio_config import VERSION

DESCRIPTIONS = {
    "warp_capabilities": "Inspect the current Warp build, host readiness, GPU, permissions, root aliases and supported output formats. Call this first.",
    "warp_plan": "Inspect a capture or model and resolve settings. Use a path relative to an allowed input alias. No training starts. Resolve needs_input choices and review limits before submitting.",
    "warp_submit": "Queue exactly one reviewed plan. Supply its current digest and a unique workflow key. Repeat the key and digest on a lost reply. Uses local disk and may use the GPU.",
    "warp_status": "Poll job state, stage, counters and a bounded page of events. Reuse next_cursor. wait_ms may be 0 to 10000. A failed job is returned as data.",
    "warp_list_jobs": "List this profile's jobs newest first. Use next_cursor for another page. No input filenames or raw logs.",
    "warp_finish": "Ask a running fit to save a usable model and end early. Check can_finish first. No automatic restart.",
    "warp_cancel": "Cancel a queued or running job explicitly. Preserves original captures and already completed files. Poll for a terminal state.",
    "warp_artifacts": "Read the verified manifest with output root aliases, relative paths, formats, sizes, hashes and availability. Files stay on disk.",
    "warp_export": "Create a fresh derivative from a published project, PLY or SPLAT. Use a project for cameras. Optional crop dimensions use world units and XYZ angles in degrees. Returns a separate job ID. No retraining.",
}
READ_ONLY = {"warp_capabilities", "warp_plan", "warp_status", "warp_list_jobs", "warp_artifacts"}
PROMPTS = {
    "warp_video_to_splat": "Inspect Warp capabilities, ask for an approved video alias and relative path, then plan Balanced training with a PLY. Review the resolved budget and obtain authorization before submitting. Persist the job ID, poll status, and return only verified results and warnings.",
    "warp_reuse_cameras": "Plan a new Warp fit from a completed job ID using kind reuse. Confirm the requested profile and delivery root before submission. Use the original project's verified cameras and report whether they were reused.",
}
JOB_STATES = [
    "queued",
    "running",
    "cancelling",
    "publishing",
    "succeeded",
    "partial",
    "failed",
    "cancelled",
    "interrupted",
]


def tool_definition(name):
    read = name in READ_ONLY
    if name == "warp_capabilities":
        fields = {"host_ready": {"type": "boolean"}, "version": {"type": "string"}}
    elif name == "warp_plan":
        fields = {"state": {"enum": ["ready", "needs_input"]}}
    elif name == "warp_list_jobs":
        fields = {"jobs": {"type": "array", "items": {"type": "object"}}}
    else:
        fields = {"job_id": {"type": "string"}, "state": {"type": "string", "enum": JOB_STATES}}
        if name == "warp_artifacts":
            fields["artifacts"] = {"type": "array", "items": {"type": "object"}}
    return types.Tool(
        name=name,
        description=DESCRIPTIONS[name],
        inputSchema=SCHEMAS[name].model_json_schema(),
        outputSchema={
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": True,
        },
        annotations=types.ToolAnnotations(
            readOnlyHint=read,
            destructiveHint=name in ("warp_cancel", "warp_finish"),
            idempotentHint=True,
            openWorldHint=False,
        ),
    )


def invoke(profile_name, name, args):
    profile = read_profile(profile_name)
    values = SCHEMAS[name].model_validate(args).model_dump(exclude_none=True)
    try:
        return request(profile, name, values)
    except Problem as exc:
        if name != "warp_capabilities" or exc.code not in (
            "HOST_REQUIRED",
            "HOST_VERSION",
            "HOST_UNAVAILABLE",
        ):
            raise
        return dict(available(profile, False), host_error=exc.payload())


def server(profile_name):
    tools = [tool_definition(name) for name in DESCRIPTIONS]
    schema = {t.name: t.input_schema for t in tools}

    async def dispatch(name, args):
        return await anyio.to_thread.run_sync(
            partial(invoke, profile_name, name, args), abandon_on_cancel=True
        )

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx, params):
        name = params.name
        try:
            if name not in SCHEMAS:
                raise Problem("UNKNOWN_TOOL", "No such Warp tool.")
            if name == "warp_plan":
                await ctx.session.report_progress(1, 2, "Checking the input and requested budget")
            result = await dispatch(name, params.arguments or {})
            if name == "warp_plan":
                await ctx.session.report_progress(
                    2, 2, "Plan ready" if result["state"] == "ready" else "Input choice required"
                )
            elif name == "warp_status" and result.get("events"):
                # Stages reset their counters. Only the durable event cursor
                # is monotonic, and only this live poll owns a progress token.
                await ctx.session.report_progress(result["next_cursor"], None, result["stage"])
            error = False
        except Exception as exc:
            result = {"error": safe_failure(exc, "plan").payload()}
            error = True
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=canonical(result))],
            structuredContent=result,
            isError=error,
        )

    async def resources(ctx, params):
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    name="Warp capabilities",
                    uri="warp://configuration/capabilities",
                    mimeType="application/json",
                )
            ]
        )

    async def templates(ctx, params):
        return types.ListResourceTemplatesResult(
            resourceTemplates=[
                types.ResourceTemplate(
                    name="Warp job " + key,
                    uriTemplate="warp://jobs/{job_id}/" + key,
                    mimeType="application/json",
                )
                for key in ("status", "manifest", "events")
            ]
        )

    async def read_resource(ctx, params):
        uri = str(params.uri)
        if uri == "warp://configuration/capabilities":
            op, args = "warp_capabilities", {}
        else:
            match = re.fullmatch(
                r"warp://jobs/(j_[0-9a-f]{32})/(manifest|status|events)(?:\?cursor=([0-9]{1,15}))?",
                uri,
            )
            if not match:
                raise mcp.MCPError(types.ErrorData(code=-32002, message="Unknown Warp resource."))
            jid, kind, cursor = match.groups()
            op = "warp_artifacts" if kind == "manifest" else "warp_status"
            args = {"job_id": jid}
            if op == "warp_status":
                args["cursor"] = int(cursor or 0)
        try:
            data = await dispatch(op, args)
            if op == "warp_status" and kind == "events":
                data = {
                    key: data[key] for key in ("job_id", "events", "next_cursor", "more_events")
                }
        except Exception as exc:
            raise mcp.MCPError(
                types.ErrorData(code=-32002, message=str(safe_failure(exc, "plan")))
            ) from None
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=uri, mimeType="application/json", text=canonical(data)
                )
            ]
        )

    async def prompts(ctx, params):
        return types.ListPromptsResult(
            prompts=[types.Prompt(name=key, description=value) for key, value in PROMPTS.items()]
        )

    async def prompt(ctx, params):
        if params.name not in PROMPTS:
            raise mcp.MCPError(types.ErrorData(code=-32602, message="Unknown prompt."))
        return types.GetPromptResult(
            messages=[
                types.PromptMessage(
                    role="user", content=types.TextContent(type="text", text=PROMPTS[params.name])
                )
            ]
        )

    return Server(
        "warp",
        version=VERSION,
        title="Warp",
        description="Local Gaussian splat generation",
        instructions="Inspect capabilities, plan, then submit authorized jobs. Store idempotency keys and poll by job ID. File delivery uses root-relative paths.",
        get_tool_input_schema=schema.get,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=resources,
        on_list_resource_templates=templates,
        on_read_resource=read_resource,
        on_list_prompts=prompts,
        on_get_prompt=prompt,
    )


async def run(profile_name):
    instance = server(profile_name)
    async with stdio_server() as streams:
        await instance.run(*streams, instance.create_initialization_options())
