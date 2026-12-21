import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mcp_access import LOCAL, install_access
from App import App
from ChatManager import ChatManager
from User import User


class UserUpdateModel(BaseModel):
    name: Optional[str] = None
    profile_picture: Optional[str] = None
    profile_description: Optional[str] = None


class SendMessageModel(BaseModel):
    message: str


class EditMessageModel(BaseModel):
    content: str
    regenerate: bool = False


class GenerateImageModel(BaseModel):
    mode: Literal["context", "custom"] = "context"
    custom_prompt: str = ""


class RegenerateSamePromptModel(BaseModel):
    message_index: int
    prompt: Optional[str] = None


class ThinkingConfigModel(BaseModel):
    think: bool = True
    exclude_past_thinking_from_context: Optional[bool] = None
    adapter_name: Optional[str] = None
    assistant_gen: Optional[str] = None
    custom_thinking_instructions: Optional[str] = None
    system_prompt: Optional[str] = None


class RuntimeConfigModel(BaseModel):
    llm_base_url: Optional[str] = None
    llm_api_mode: Optional[str] = None
    llm_model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    enable_auto_image_tool: Optional[bool] = None
    truncate_image_prompts_from_context: Optional[bool] = None
    exclude_past_thinking_from_context: Optional[bool] = None
    comfy_base_url: Optional[str] = None
    negative_prompt: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    image_prompt_system: Optional[str] = None
    image_case_prompts: Optional[dict[Literal["context", "custom"], str]] = None


class InternalMCPConfigModel(BaseModel):
    enabled: Optional[bool] = None
    enable_image_generation: Optional[bool] = None
    enable_web_search: Optional[bool] = None
    enable_math: Optional[bool] = None
    search_provider: Optional[str] = None
    safe_search: Optional[str] = None
    custom_search_url: Optional[str] = None


class ExternalMCPIPModel(BaseModel):
    ip_or_url: str
    name: Optional[str] = ""
    headers: Optional[dict[str, str]] = None


class ExternalMCPJSONModel(BaseModel):
    json_config: str


class MCPToolTestModel(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = {}
    chat_id: Optional[int] = None


class GrantModel(BaseModel):
    name: str
    allow: bool


class ApprovalModel(BaseModel):
    allow: bool



class Interface:
    def __init__(self, app_instance: Optional[App] = None):
        self.app_core = app_instance or App()
        self.user = User()
        self.chat_manager = ChatManager(user_id=self.user.ID)
        self.executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="LunaWorker")
        self.fastapi = FastAPI(title="LunaChat")
        install_access(self.fastapi)

        base_dir = Path(__file__).resolve().parent
        self.templates_dir = base_dir / "templates"
        self.static_dir = base_dir / "static"
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir.mkdir(parents=True, exist_ok=True)

        self.fastapi.mount(
            "/static",
            StaticFiles(directory=str(self.static_dir)),
            name="static",
        )
        self._register_routes()

    def _ensure_ready(self):
        if not self.user.ID:
            self.user.load_default_user()

    def _get_preview_with_user(self) -> str:
        self._ensure_ready()
        return self.chat_manager.get_example_turn_preview(
            user_name=self.user.name or "User",
            user_description=self.user.profile.get("profile_description", "")
        )

    def _register_routes(self):
        api = self.fastapi

        @api.get("/", response_class=HTMLResponse)
        async def index():
            index_file = self.templates_dir / "index.html"
            if not index_file.is_file():
                raise HTTPException(status_code=500, detail="Frontend template templates/index.html not found.")
            return FileResponse(index_file, media_type="text/html")

        @api.get("/api/user")
        async def get_user():
            self._ensure_ready()
            profile = self.user.return_Profile()
            profile["example_turn_preview"] = self._get_preview_with_user()
            return profile

        @api.put("/api/user")
        async def update_user(payload: UserUpdateModel):
            self._ensure_ready()
            updated = await asyncio.to_thread(
                self.user.update_Profile,
                name=payload.name,
                profile_picture=payload.profile_picture,
                profile_description=payload.profile_description,
            )
            updated["example_turn_preview"] = self._get_preview_with_user()
            return updated

        @api.get("/api/chats")
        async def list_chats():
            self._ensure_ready()
            return await asyncio.to_thread(self.user.fetch_User_Chats)

        @api.post("/api/chats")
        async def create_chat():
            self._ensure_ready()
            try:
                chat_data = await asyncio.to_thread(
                    self.chat_manager.create_new_chat,
                    user_id=self.user.ID,
                    user_name=self.user.name or "User",
                    user_description=self.user.profile.get("profile_description", "")
                )
                return chat_data
            except ValueError as err:
                raise HTTPException(status_code=404, detail=str(err))

        @api.get("/api/chats/{chat_id}")
        async def get_chat(chat_id: int):
            session = await asyncio.to_thread(self.chat_manager.load_chat_session, chat_id)
            if not session:
                raise HTTPException(status_code=404, detail="Chat not found.")
            return session

        @api.delete("/api/chats/{chat_id}")
        async def delete_chat(chat_id: int):
            deleted = await asyncio.to_thread(self.chat_manager.delete_chat_session, chat_id)
            if not deleted:
                raise HTTPException(status_code=404, detail="Chat not found.")
            return {"success": True}

        @api.post("/api/chats/{chat_id}/message")
        async def send_message(
            chat_id: int,
            message: str = Form(""),
            image: Optional[UploadFile] = File(None)
        ):
            self._ensure_ready()
            attached_path: Optional[str] = None
            if image and image.filename:
                ext = Path(image.filename).suffix.lower() or ".png"
                save_name = f"upload_{chat_id}_{os.urandom(4).hex()}{ext}"
                dest = self.chat_manager.generated_images_dir / save_name
                raw_img = await image.read()
                await asyncio.to_thread(dest.write_bytes, raw_img)
                attached_path = dest.as_posix()

            try:
                result = await asyncio.to_thread(
                    self.chat_manager.send_chat_message,
                    chat_id=chat_id,
                    user_message=message,
                    user_name=self.user.name or "User",
                    user_description=self.user.profile.get("profile_description", ""),
                    attached_image_path=attached_path,
                )
                return result
            except ValueError as err:
                raise HTTPException(status_code=404, detail=str(err))

        @api.put("/api/chats/{chat_id}/messages/{message_index}")
        async def edit_message(
            chat_id: int,
            message_index: int,
            payload: EditMessageModel
        ):
            self._ensure_ready()
            try:
                result = await asyncio.to_thread(
                    self.chat_manager.edit_chat_message,
                    chat_id=chat_id,
                    message_index=message_index,
                    new_content=payload.content,
                    regenerate=payload.regenerate,
                    user_name=self.user.name or "User",
                    user_description=self.user.profile.get("profile_description", ""),
                )
                return result
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err))

        @api.delete("/api/chats/{chat_id}/messages/{message_index}")
        async def delete_message(chat_id: int, message_index: int):
            self._ensure_ready()
            try:
                result = await asyncio.to_thread(
                    self.chat_manager.delete_chat_message,
                    chat_id=chat_id,
                    message_index=message_index,
                )
                return result
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err))

        @api.post("/api/chats/{chat_id}/messages/{message_index}/regenerate")
        async def regenerate_message(chat_id: int, message_index: int):
            self._ensure_ready()
            try:
                result = await asyncio.to_thread(
                    self.chat_manager.regenerate_assistant_message,
                    chat_id=chat_id,
                    message_index=message_index,
                    user_name=self.user.name or "User",
                    user_description=self.user.profile.get("profile_description", ""),
                )
                return result
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err))

        @api.post("/api/chats/{chat_id}/generate-image")
        async def generate_chat_image(chat_id: int, payload: GenerateImageModel):
            try:
                result = await asyncio.to_thread(
                    self.chat_manager.generate_manual_chat_image,
                    chat_id=chat_id,
                    mode=payload.mode,
                    custom_prompt=payload.custom_prompt,
                )
                return result
            except ValueError as err:
                raise HTTPException(status_code=404, detail=str(err))

        @api.post("/api/chats/{chat_id}/regenerate-image")
        async def regenerate_chat_image(chat_id: int, payload: RegenerateSamePromptModel):
            try:
                result = await asyncio.to_thread(
                    self.chat_manager.regenerate_message_image_same_prompt,
                    chat_id=chat_id,
                    message_index=payload.message_index,
                    prompt=payload.prompt,
                )
                return result
            except ValueError as err:
                raise HTTPException(status_code=404, detail=str(err))

        @api.get("/api/images/{filename}")
        async def get_generated_image(filename: str):
            safe_name = Path(filename).name
            target = self.chat_manager.generated_images_dir / safe_name
            if not target.is_file():
                raise HTTPException(status_code=404, detail="Image not found.")
            return FileResponse(target)

        @api.get("/api/adapters")
        async def get_adapters():
            return {
                "adapters": self.chat_manager.list_adapters(),
                "active_adapter": self.chat_manager.active_adapter_name,
                "think": self.chat_manager.think,
                "exclude_past_thinking_from_context": self.chat_manager.exclude_past_thinking_from_context,
                "system_prompt": self.chat_manager.SYSTEMPROMPT,
                "assistant_gen": self.chat_manager.Assistant_Gen,
                "custom_thinking_instructions": self.chat_manager.custom_thinking_instructions,
                "full_thinking_prefix": self.chat_manager.get_full_thinking_prefix(),
                "example_turn_preview": self._get_preview_with_user(),
            }

        @api.post("/api/thinking")
        async def update_thinking(payload: ThinkingConfigModel):
            self.chat_manager.think = payload.think
            if payload.exclude_past_thinking_from_context is not None:
                self.chat_manager.exclude_past_thinking_from_context = bool(payload.exclude_past_thinking_from_context)
            if payload.system_prompt is not None:
                self.chat_manager.set_system_prompt(payload.system_prompt)
            if payload.adapter_name:
                self.chat_manager.Load_Adaptor(payload.adapter_name)
            if payload.assistant_gen is not None and payload.assistant_gen.strip():
                self.chat_manager.Assistant_Gen = payload.assistant_gen
            if payload.custom_thinking_instructions is not None:
                self.chat_manager.set_Thinking_Prefix(payload.custom_thinking_instructions)
            else:
                self.chat_manager._rebuild_thinking_prefix()

            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            return {
                "success": True,
                "think": self.chat_manager.think,
                "exclude_past_thinking_from_context": self.chat_manager.exclude_past_thinking_from_context,
                "system_prompt": self.chat_manager.SYSTEMPROMPT,
                "active_adapter": self.chat_manager.active_adapter_name,
                "assistant_gen": self.chat_manager.Assistant_Gen,
                "custom_thinking_instructions": self.chat_manager.custom_thinking_instructions,
                "full_thinking_prefix": self.chat_manager.get_full_thinking_prefix(),
                "example_turn_preview": self._get_preview_with_user(),
            }

        @api.get("/api/comfy/workflows")
        async def get_workflows():
            await asyncio.to_thread(self.app_core.sync_comfy_workflows)
            return await asyncio.to_thread(self.chat_manager.list_comfy_workflows)

        @api.get("/api/comfy/loras")
        async def get_comfy_loras():
            loras = await asyncio.to_thread(self.chat_manager.list_comfy_loras)
            return {"loras": loras}

        @api.post("/api/comfy/workflows/upload")
        async def upload_workflow(
            file: UploadFile = File(...),
            name: Optional[str] = Form(None)
        ):
            filename = file.filename or "custom_workflow.json"
            try:
                raw_bytes = await file.read()
                wf_json = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(wf_json, dict):
                    raise ValueError("Workflow must be a JSON object.")
            except Exception as err:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid ComfyUI API JSON file: {err}"
                )

            wf_name = (name or Path(filename).stem).strip() or "Custom Workflow"
            wf_id = await asyncio.to_thread(self.chat_manager.add_custom_workflow, wf_name, wf_json, filename)
            await asyncio.to_thread(self.chat_manager.set_active_workflow, wf_id)
            workflows = await asyncio.to_thread(self.chat_manager.list_comfy_workflows)
            return {
                "success": True,
                "workflow_id": wf_id,
                "workflows": workflows,
            }

        @api.post("/api/comfy/workflows/{workflow_id}/activate")
        async def activate_workflow(workflow_id: int):
            ok = await asyncio.to_thread(self.chat_manager.set_active_workflow, workflow_id)
            if not ok:
                raise HTTPException(status_code=404, detail="Workflow not found.")
            workflows = await asyncio.to_thread(self.chat_manager.list_comfy_workflows)
            return {
                "success": True,
                "workflows": workflows,
            }

        @api.delete("/api/comfy/workflows/{workflow_id}")
        async def delete_workflow(workflow_id: int):
            ok = await asyncio.to_thread(self.chat_manager.delete_workflow, workflow_id)
            if not ok:
                raise HTTPException(status_code=404, detail="Workflow not found.")
            await asyncio.to_thread(self.app_core.sync_comfy_workflows)
            workflows = await asyncio.to_thread(self.chat_manager.list_comfy_workflows)
            return {
                "success": True,
                "workflows": workflows,
            }

        @api.get("/api/config")
        async def get_config():
            cfg = self.chat_manager.get_config()
            cfg["example_turn_preview"] = self._get_preview_with_user()
            status = await asyncio.to_thread(self.chat_manager.check_services_status)
            return {**cfg, "status": status}

        @api.post("/api/config")
        async def update_config(payload: RuntimeConfigModel):
            if payload.llm_base_url is not None:
                self.chat_manager.llm_base_url = payload.llm_base_url.strip().rstrip("/")
            if payload.llm_api_mode is not None:
                self.chat_manager.llm_api_mode = payload.llm_api_mode
            if payload.llm_model is not None:
                self.chat_manager.llm_model = payload.llm_model.strip() or "local-model"
            if payload.temperature is not None:
                self.chat_manager.temperature = float(payload.temperature)
            if payload.max_tokens is not None:
                self.chat_manager.max_tokens = int(payload.max_tokens)
            if payload.top_p is not None:
                self.chat_manager.top_p = float(payload.top_p)
            if payload.enable_auto_image_tool is not None:
                self.chat_manager.enable_auto_image_tool = bool(payload.enable_auto_image_tool)
                self.chat_manager.mcp_manager.internal_config["enable_image_generation"] = bool(
                    payload.enable_auto_image_tool
                )
            if payload.truncate_image_prompts_from_context is not None:
                self.chat_manager.truncate_image_prompts_from_context = bool(payload.truncate_image_prompts_from_context)
            if payload.exclude_past_thinking_from_context is not None:
                self.chat_manager.exclude_past_thinking_from_context = bool(payload.exclude_past_thinking_from_context)
            if payload.comfy_base_url is not None:
                self.chat_manager.comfy_base_url = payload.comfy_base_url.strip().rstrip("/")
            if payload.negative_prompt is not None:
                self.chat_manager.negative_prompt = payload.negative_prompt
            if payload.image_width is not None:
                self.chat_manager.image_width = int(payload.image_width)
            if payload.image_height is not None:
                self.chat_manager.image_height = int(payload.image_height)
            if payload.image_prompt_system is not None:
                self.chat_manager.image_prompt_system = payload.image_prompt_system
            if payload.image_case_prompts is not None:
                self.chat_manager.image_case_prompts.update(payload.image_case_prompts)

            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            status = await asyncio.to_thread(self.chat_manager.check_services_status)
            cfg = self.chat_manager.get_config()
            cfg["example_turn_preview"] = self._get_preview_with_user()
            return {**cfg, "status": status}
        manager = self.chat_manager.mcp_manager

        @api.get("/api/mcp/approvals")
        async def pending_approvals():
            return manager.approvals.list()

        @api.post("/api/mcp/approvals/{key}")
        async def decide(key: str, payload: ApprovalModel):
            if not manager.approvals.decide(key, payload.allow):
                raise HTTPException(409, "Request expired or already decided.")
            return {"success": True}

        @api.post("/api/mcp/servers/{server_id}/grant")
        async def grant(server_id: str, payload: GrantModel):
            try:
                manager.set_grant(server_id, payload.name, payload.allow)
            except ValueError as err:
                raise HTTPException(400, str(err))
            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            return manager.get_status_summary()


        # ------------------------------------------------------------------
        # Internal MCP Server Endpoint (/mcp) & MCP Management API
        # ------------------------------------------------------------------
        @api.post("/mcp")
        async def internal_mcp_jsonrpc(request: Request):
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > 1_048_576:
                    raise HTTPException(413, "MCP request exceeds 1 MiB.")
                raw.extend(chunk)
            try:
                body = json.loads(raw)
            except (ValueError, RecursionError):
                raise HTTPException(status_code=400, detail="Invalid JSON-RPC payload.")
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="JSON-RPC payload must be an object.")
            return await asyncio.to_thread(self.chat_manager.mcp_manager.handle_internal_jsonrpc, body)

        @api.get("/mcp")
        async def internal_mcp_info():
            info = manager.get_status_summary()["internal"]
            info.pop("custom_search_url", None)
            return info

        @api.get("/api/mcp/servers")
        async def get_mcp_servers():
            return self.chat_manager.mcp_manager.get_status_summary()

        @api.post("/api/mcp/internal")
        async def update_internal_mcp(payload: InternalMCPConfigModel):
            icfg = self.chat_manager.mcp_manager.internal_config
            if payload.enabled is not None:
                icfg["enabled"] = bool(payload.enabled)
            if payload.enable_image_generation is not None:
                icfg["enable_image_generation"] = bool(payload.enable_image_generation)
                self.chat_manager.enable_auto_image_tool = bool(payload.enable_image_generation)
            if payload.enable_web_search is not None:
                icfg["enable_web_search"] = bool(payload.enable_web_search)
            if payload.enable_math is not None:
                icfg["enable_math"] = bool(payload.enable_math)
            if payload.search_provider is not None:
                prov = payload.search_provider.strip().lower()
                if prov in ("duckduckgo", "brave", "wikipedia", "searxng", "google", "bing"):
                    icfg["search_provider"] = prov
            if payload.safe_search is not None:
                safe = payload.safe_search.strip().lower()
                if safe in ("off", "moderate", "strict"):
                    icfg["safe_search"] = safe
            if payload.custom_search_url is not None:
                icfg["custom_search_url"] = payload.custom_search_url.strip()

            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            return self.chat_manager.mcp_manager.get_status_summary()

        @api.post("/api/mcp/servers/ip")
        async def add_mcp_server_by_ip(payload: ExternalMCPIPModel):
            try:
                server = await asyncio.to_thread(
                    self.chat_manager.mcp_manager.add_server_by_ip,
                    ip_or_url=payload.ip_or_url,
                    name=payload.name or "",
                    headers=payload.headers,
                )
                await asyncio.to_thread(self.chat_manager.save_persisted_config)
                return {
                    "success": True,
                    "server": manager.public_server(server),
                    "mcp": self.chat_manager.mcp_manager.get_status_summary(),
                }
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err))

        @api.post("/api/mcp/servers/json")
        async def add_mcp_servers_by_json(
            payload: Optional[ExternalMCPJSONModel] = None,
        ):
            if not payload or not payload.json_config.strip():
                raise HTTPException(status_code=400, detail="JSON configuration string is required.")
            try:
                servers = await asyncio.to_thread(
                    self.chat_manager.mcp_manager.add_servers_from_json,
                    payload.json_config,
                )
                await asyncio.to_thread(self.chat_manager.save_persisted_config)
                return {
                    "success": True,
                    "added": [manager.public_server(s) for s in servers],
                    "mcp": self.chat_manager.mcp_manager.get_status_summary(),
                }
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err))

        @api.post("/api/mcp/servers/upload")
        async def upload_mcp_servers_json_file(file: UploadFile = File(...)):
            try:
                raw_bytes = await file.read(1_048_577)
                if len(raw_bytes) > 1_048_576:
                    raise HTTPException(413, "MCP configuration exceeds 1 MiB.")
                raw_str = raw_bytes.decode("utf-8")
                servers = await asyncio.to_thread(
                    self.chat_manager.mcp_manager.add_servers_from_json,
                    raw_str,
                )
                await asyncio.to_thread(self.chat_manager.save_persisted_config)
                return {
                    "success": True,
                    "added": [manager.public_server(s) for s in servers],
                    "mcp": self.chat_manager.mcp_manager.get_status_summary(),
                }
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err))
            except Exception as err:
                raise HTTPException(status_code=400, detail=f"Failed to read MCP JSON file: {err}")

        @api.post("/api/mcp/servers/{server_id}/toggle")
        async def toggle_mcp_server(server_id: str):
            srv = await asyncio.to_thread(self.chat_manager.mcp_manager.toggle_external_server, server_id)
            if not srv:
                raise HTTPException(status_code=404, detail="MCP server not found.")
            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            return self.chat_manager.mcp_manager.get_status_summary()

        @api.post("/api/mcp/servers/{server_id}/refresh")
        async def refresh_mcp_server(server_id: str):
            try:
                srv = await asyncio.to_thread(manager.refresh_external_server, server_id)
            except ValueError as err:
                raise HTTPException(400, str(err))
            if not srv:
                raise HTTPException(status_code=404, detail="MCP server not found.")
            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            return self.chat_manager.mcp_manager.get_status_summary()

        @api.delete("/api/mcp/servers/{server_id}")
        async def delete_mcp_server(server_id: str):
            ok = await asyncio.to_thread(self.chat_manager.mcp_manager.delete_external_server, server_id)
            if not ok:
                raise HTTPException(status_code=404, detail="MCP server not found.")
            await asyncio.to_thread(self.chat_manager.save_persisted_config)
            return self.chat_manager.mcp_manager.get_status_summary()

        @api.post("/api/mcp/tools/test")
        async def test_mcp_tool(payload: MCPToolTestModel):
            ctx: dict[str, Any] = {}
            if payload.chat_id:
                session = await asyncio.to_thread(self.chat_manager.load_chat_session, payload.chat_id)
                if session:
                    ctx["messages"] = session.get("messages", [])
            result = await asyncio.to_thread(
                self.chat_manager.mcp_manager.call_tool,
                payload.tool_name,
                payload.arguments,
                ctx,
                source="Quick test",
            )
            return result

    def run(self, host: str = "127.0.0.1", port: int = 8000):
        tls = {}
        if host not in LOCAL:
            if not all(os.getenv(key) for key in ("LUNACHAT_PASSWORD", "LUNACHAT_CERT", "LUNACHAT_KEY")):
                raise RuntimeError("LAN mode requires LUNACHAT_PASSWORD, LUNACHAT_CERT and LUNACHAT_KEY.")
            tls = dict(ssl_certfile=os.environ["LUNACHAT_CERT"], ssl_keyfile=os.environ["LUNACHAT_KEY"])
        uvicorn.run(self.fastapi, host=host, port=port, proxy_headers=False, access_log=False, **tls)
