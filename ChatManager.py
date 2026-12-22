import base64
import copy
import io
import json
import os
import random
import re
import threading
import time
import urllib.parse
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image

from DB_Connector import DB_Connector
from MCPManager import MCPManager


class ChatManager:
    """Handles chats, chat history, adapter/thinking formatting, LLM communication, and ComfyUI image generation."""

    def __init__(self, user_id: Optional[int] = None):
        self.user_id = user_id
        self._lock = threading.RLock()
        self.chat_history: list[dict[str, Any]] = []

        self.DB_Connector = DB_Connector(
            db_name="LunaChatDB.db",
            data_dir="Data"
        )

        self.chats_dir = Path("Data/Chats")
        self.generated_images_dir = Path("Data/GeneratedImages")
        self.workflows_dir = Path("Workflows")
        self.config_path = Path("Data/config.json")

        self.chats_dir.mkdir(parents=True, exist_ok=True)
        self.generated_images_dir.mkdir(parents=True, exist_ok=True)
        self.workflows_dir.mkdir(parents=True, exist_ok=True)

        # Chat format tokens
        self.System_Start = ""
        self.System_End = ""
        self.User_Start = ""
        self.User_End = ""
        self.Assistant_Start = ""
        self.Assistant_Gen = ""
        self.Assistant_End = ""
        self.Thinking_Prefix = ""
        self.custom_thinking_instructions = ""
        self.active_adapter_name = "Gemma-4-Thinking.json"
        self.think = True
        self.SYSTEMPROMPT = ""

        self.chat_format_adaptor: dict[str, str] = {}

        # LLM & ComfyUI runtime configuration
        self.llm_base_url = "http://127.0.0.1:5001"
        self.llm_api_mode = "auto"  # "chat" (/v1/chat/completions), "completions" (raw adapter prompt), or "auto"
        self.llm_model = "local-model"
        self.temperature = 0.7
        self.max_tokens = 1024
        self.top_p = 0.95
        self.enable_auto_image_tool = True
        self.truncate_image_prompts_from_context = True
        self.exclude_past_thinking_from_context = True

        self.comfy_base_url = "http://127.0.0.1:8188"
        self.negative_prompt = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, blurry"
        self.image_width = 512
        self.image_height = 768

        # User-definable LLM prompt instructions for each image generation case
        self.image_prompt_system = (
            "You are an expert Stable Diffusion / ComfyUI image prompt generator. "
            "Convert the provided request and conversation into a single, highly detailed, "
            "comma-separated positive image generation prompt. Output ONLY the raw prompt tags/description "
            "with no explanations, markdown, or surrounding quotes."
        )
        self.image_case_prompts: dict[str, str] = {
            "context": "Illustrate this conversation: {{context}} {{request}}",
            "custom": "Illustrate this request: {{request}} Context: {{context}}",
        }

        self.Load_Adaptor(self.active_adapter_name)
        self.mcp_manager = MCPManager(image_generator_callback=self._mcp_image_generation_callback)
        self._load_persisted_config()

    def _mcp_image_generation_callback(
        self,
        scene_description: str,
        shot_type: str = "custom",
        context: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Callback used by MCPManager's `generate_image` tool to render an image via ComfyUI.
        Args:
            scene_description (str): The description of the scene or image to generate.
            shot_type (str): The type of shot, either "scene" or "custom".
            context (Optional[dict[str, Any]]): Optional context containing recent messages.
        Returns:
            dict[str, Any]: The generated image data.
        """
        ctx = context or {}
        recent_messages = ctx.get("messages")

        mode = "custom"
        if shot_type == "scene":
            mode = "context" if not scene_description else "custom"

        img_prompt = self.build_image_prompt(
            mode=mode,
            scene_description=scene_description,
            recent_messages=recent_messages,
        )
        return self.generate_image_comfyui(positive_prompt=img_prompt)

    # ------------------------------------------------------------------
    # Configuration persistence
    # ------------------------------------------------------------------
    def _load_persisted_config(self):
        """Load persisted configuration from config.json if it exists."""
        if not self.config_path.is_file():
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.llm_base_url = cfg.get("llm_base_url", self.llm_base_url).rstrip("/")
            self.llm_api_mode = cfg.get("llm_api_mode", self.llm_api_mode)
            self.llm_model = cfg.get("llm_model", self.llm_model)
            self.temperature = float(cfg.get("temperature", self.temperature))
            self.max_tokens = int(cfg.get("max_tokens", self.max_tokens))
            self.top_p = float(cfg.get("top_p", self.top_p))
            self.enable_auto_image_tool = bool(cfg.get("enable_auto_image_tool", self.enable_auto_image_tool))
            self.truncate_image_prompts_from_context = bool(
                cfg.get("truncate_image_prompts_from_context", self.truncate_image_prompts_from_context)
            )
            self.exclude_past_thinking_from_context = bool(
                cfg.get("exclude_past_thinking_from_context", self.exclude_past_thinking_from_context)
            )
            self.comfy_base_url = cfg.get("comfy_base_url", self.comfy_base_url).rstrip("/")
            self.negative_prompt = cfg.get("negative_prompt", self.negative_prompt)
            self.image_width = int(cfg.get("image_width", self.image_width))
            self.image_height = int(cfg.get("image_height", self.image_height))
            # Retire saved templates that require the old card fields.
            system = cfg.get("image_prompt_system", "")
            if system and "provided character details" not in system:
                self.image_prompt_system = system
            for key, value in (cfg.get("image_case_prompts") or {}).items():
                if key in self.image_case_prompts and not re.search(
                    r"{{(char|appearance|description|personality|scenario)}}", value, re.I
                ):
                    self.image_case_prompts[key] = value
            self.think = bool(cfg.get("think", self.think))
            if "system_prompt" in cfg:
                self.set_system_prompt(cfg["system_prompt"])
            adapter = cfg.get("active_adapter_name", self.active_adapter_name)
            if adapter:
                self.Load_Adaptor(adapter)
            if "assistant_gen_override" in cfg and cfg["assistant_gen_override"]:
                self.Assistant_Gen = cfg["assistant_gen_override"]
            if "custom_thinking_instructions" in cfg:
                self.set_Thinking_Prefix(cfg["custom_thinking_instructions"])
            self.mcp_manager.load_from_config(cfg)
            # Keep enable_auto_image_tool synced with internal MCP image tool toggle
            if "internal_mcp_config" in cfg and isinstance(cfg["internal_mcp_config"], dict):
                self.enable_auto_image_tool = bool(
                    cfg["internal_mcp_config"].get("enable_image_generation", self.enable_auto_image_tool)
                )
        except Exception as err:
            print(f"Warning: could not load config.json: {err}")

    def save_persisted_config(self):
        """Persist the current configuration to config.json."""
        with self._lock:
            self._write_config()

    def _write_config(self):
        """Write the current configuration to config.json."""
        mcp_exported = self.mcp_manager.export_for_config()
        cfg = {
            "llm_base_url": self.llm_base_url,
            "llm_api_mode": self.llm_api_mode,
            "llm_model": self.llm_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "enable_auto_image_tool": self.enable_auto_image_tool,
            "truncate_image_prompts_from_context": self.truncate_image_prompts_from_context,
            "exclude_past_thinking_from_context": self.exclude_past_thinking_from_context,
            "comfy_base_url": self.comfy_base_url,
            "negative_prompt": self.negative_prompt,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "image_prompt_system": self.image_prompt_system,
            "image_case_prompts": self.image_case_prompts,
            "think": self.think,
            "system_prompt": self.SYSTEMPROMPT,
            "active_adapter_name": self.active_adapter_name,
            "assistant_gen_override": self.Assistant_Gen,
            "custom_thinking_instructions": self.custom_thinking_instructions,
            **mcp_exported,
        }
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            staged = self.config_path.with_suffix(".json.tmp")
            with open(staged, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            staged.replace(self.config_path)
        except OSError as err:
            raise RuntimeError("Could not persist settings to disk.") from err

    def get_example_turn_preview(
        self,
        user_name: str = "User",
        user_description: str = ""
    ) -> str:
        """Build a live preview including the user-defined system prompt, user profile, and user/model turn.
        Args:
            user_name (str): The name of the user.
            user_description (str): A description of the user.
        Returns:
            str: The live preview string.
        """
        instructions = self.build_system_prompt(user_name, user_description)
        sys_block = f"{self.System_Start}{instructions}{self.System_End}"
        return sys_block + self.Format_Message("What is the water formula?", think=self.think)

    def get_config(self) -> dict[str, Any]:
        """Return the current configuration as a dictionary.
        Returns:
            dict[str, Any]: The current configuration.
        """
        return {
            "llm_base_url": self.llm_base_url,
            "llm_api_mode": self.llm_api_mode,
            "llm_model": self.llm_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "enable_auto_image_tool": self.enable_auto_image_tool,
            "truncate_image_prompts_from_context": self.truncate_image_prompts_from_context,
            "exclude_past_thinking_from_context": self.exclude_past_thinking_from_context,
            "comfy_base_url": self.comfy_base_url,
            "negative_prompt": self.negative_prompt,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "image_prompt_system": self.image_prompt_system,
            "image_case_prompts": self.image_case_prompts,
            "think": self.think,
            "system_prompt": self.SYSTEMPROMPT,
            "active_adapter_name": self.active_adapter_name,
            "assistant_gen": self.Assistant_Gen,
            "custom_thinking_instructions": self.custom_thinking_instructions,
            "full_thinking_prefix": self.get_full_thinking_prefix(),
            "example_turn_preview": self.get_example_turn_preview(),
        }

    # ------------------------------------------------------------------
    # Adapters & Thinking Prefix Formatting
    # ------------------------------------------------------------------
    def set_system_prompt(self, prompt: str):
        """Set the system prompt for the chat."""
        self.SYSTEMPROMPT = prompt

    def list_adapters(self) -> list[str]:
        """List all available adapter JSON files in Adapters/."""
        adapters_dir = Path("Adapters")
        if not adapters_dir.exists():
            return []
        return sorted([f.name for f in adapters_dir.glob("*.json")])

    def Load_Adaptor(self, FileName: str = "Gemma-4-Thinking.json"):
        """Load a chat format adaptor from a JSON file.
        Args:
            FileName (str): The name of the JSON file containing the adaptor configuration.
        """
        self.active_adapter_name = FileName
        adaptor_path = os.path.join("Adapters", FileName)

        defaults = {
            "system_start": "<|turn>system\n",
            "system_end": "<turn|>\n",
            "user_start": "<|turn>user\n",
            "user_end": "<turn|>\n",
            "assistant_start": "<|turn>model\n",
            "assistant_gen": (
                "<|turn>model\n"
                "<|channel>thought"
            ),
            "assistant_end": "<turn|>\n",
        }

        try:
            with open(adaptor_path, "r", encoding="utf-8") as file:
                adaptor = json.load(file)

            if not isinstance(adaptor, dict):
                raise ValueError("Adaptor JSON must contain a JSON object.")

            # If adapter doesn't specify assistant_gen, default to assistant_start + <|channel>thought or <think>
            if "assistant_gen" not in adaptor:
                a_start = adaptor.get("assistant_start", defaults["assistant_start"])
                if "<|turn>model" in a_start:
                    adaptor["assistant_gen"] = a_start + "<|channel>thought"
                else:
                    adaptor["assistant_gen"] = a_start + "<think>"

            self.chat_format_adaptor = {
                **defaults,
                **adaptor,
            }

        except FileNotFoundError:
            print(f"Adaptor '{adaptor_path}' not found. Using default format.")
            self.chat_format_adaptor = defaults.copy()

        except json.JSONDecodeError as error:
            print(f"Invalid JSON in '{adaptor_path}': {error}. Using default format.")
            self.chat_format_adaptor = defaults.copy()

        # Assign tokens
        self.System_Start = self.chat_format_adaptor["system_start"]
        self.System_End = self.chat_format_adaptor["system_end"]

        self.User_Start = self.chat_format_adaptor["user_start"]
        self.User_End = self.chat_format_adaptor["user_end"]

        self.Assistant_Start = self.chat_format_adaptor["assistant_start"]
        self.Assistant_Gen = self.chat_format_adaptor["assistant_gen"]
        self.Assistant_End = self.chat_format_adaptor["assistant_end"]

        self._rebuild_thinking_prefix()

    def _rebuild_thinking_prefix(self):
        """Combine Assistant_Gen and custom_thinking_instructions into Thinking_Prefix."""
        base_gen = self.Assistant_Gen or self.Assistant_Start
        if self.custom_thinking_instructions:
            sep = "" if base_gen.endswith("\n") else "\n"
            self.Thinking_Prefix = f"{base_gen}{sep}{self.custom_thinking_instructions}"
        else:
            self.Thinking_Prefix = base_gen

    def set_Thinking_Prefix(self, prefix: str):
        """
        Set a custom thinking prefix / instruction block.
        Can be either the custom lines after `<|channel>thought` (e.g.
        'Act as a crazy professor\\nBegin Thinking Process:') or a full prefix
        including `<|turn>model`.
        ARGS:
            prefix (str): The custom thinking prefix or instruction block.
        """
        cleaned = prefix.strip("\r")
        if cleaned.startswith("<|turn>") or cleaned.startswith("<|im_start|>") or cleaned.startswith("<｜"):
            self.Thinking_Prefix = cleaned
            self.custom_thinking_instructions = cleaned
        else:
            self.custom_thinking_instructions = cleaned
            self._rebuild_thinking_prefix()

    def get_full_thinking_prefix(self) -> str:
        """Return the active assistant generation + thinking prefix string."""
        return self.Thinking_Prefix or self.Assistant_Gen or self.Assistant_Start

    def Format_Message(self, message: str, think: bool = True) -> str:
        """
        Format a user message followed by an assistant generation prefix.

        Example output when think=True and custom prefix is set:
        <|turn>user
        What is the water formula?<turn|>
        <|turn>model
        <|channel>thought
        Act as a crazy professor
        Begin Thinking Process:

        Args:
            message (str): The user's message.
            think (bool): Whether to include thinking instructions.

        Returns:
            str: The formatted message. 
        """
        user_message = (
            self.User_Start
            + message
            + self.User_End
        )

        if think:
            assistant_prefix = self.Thinking_Prefix or self.Assistant_Gen
        else:
            assistant_prefix = self.Assistant_Start

        return user_message + assistant_prefix

    def Format_System_Message(self, message: str, user_profile: str = "") -> str:
        """Format a system message with optional user profile following the system prompt.
        Args:
            message (str): The system message content.
            user_profile (str): Optional user profile description.
        Returns:
            str: The formatted system message.
        """
        sys_parts: list[str] = []
        if self.SYSTEMPROMPT:
            sys_parts.append(self.SYSTEMPROMPT)
        if user_profile:
            sys_parts.append(user_profile)
        if message:
            sys_parts.append(message)
        return (
            self.System_Start
            + "\n\n".join(sys_parts)
            + self.System_End
        )

    def Format_Assistant_Message(self, message: str, end: bool = True) -> str:
        """Format a completed assistant message.
        Args:
            message (str): The assistant's message.
            end (bool): Whether to include the assistant end token.
        Returns:
            str: The formatted assistant message.
        """
        result = self.Assistant_Start + message

        if end:
            result += self.Assistant_End

        return result

    def send_image(self, image_path: str, message: str) -> str:
        """
        Resize an image to fit within 1024x1024 pixels and
        return the formatted message with a base64-encoded PNG.
        Args:
            image_path (str): The path to the image file.
            message (str): The message to format.
        Returns:
            str: The formatted message with the image.
        """
        b64 = self.encode_image_base64(image_path)
        if not b64:
            return ""
        formatted_message = self.Format_Message(message, think=self.think)
        image_content = f"\n![Image](data:image/png;base64,{b64})"
        return formatted_message + image_content

    @staticmethod
    def encode_image_base64(image_path: str) -> str:
        """Resize image within 1024x1024 and return raw base64 PNG string.
        Args:
            image_path (str): The path to the image file.
        Returns:
            str: The base64-encoded PNG string.
        """
        try:
            with Image.open(image_path) as img:
                img.thumbnail((1024, 1024))
                if img.mode not in ("RGB", "RGBA"):
                    img = img.convert("RGBA")
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                return base64.b64encode(buffered.getvalue()).decode("utf-8")
        except (OSError, ValueError) as error:
            print(f"Error processing image '{image_path}': {error}")
            return ""

    # ------------------------------------------------------------------
    # Thinking Parser
    # ------------------------------------------------------------------
    def split_thinking_and_content(
        self,
        raw_text: str,
        reasoning_field: str = "",
        prefilled_prefix: str = ""
    ) -> tuple[str, str]:
        """
        Extract internal model thinking and final visible response from raw LLM output.
        Supports:
        - Explicit reasoning_content field from OpenAI-compatible servers (llama.cpp / KoboldCpp)
        - Gemma 4 channel tags: <|channel>thought ... <channel|>
        - DeepSeek / Qwen / Standard tags: <think> ... </think> or <thought> ... </thought>
        - Prefilled thinking blocks where the prompt already opened the thought tag.

        ARGS:
            raw_text (str): The raw text from the LLM.
            reasoning_field (str): The reasoning field content.
            prefilled_prefix (str): The prefilled prefix content.
        Returns:
            tuple[str, str]: A tuple containing the thinking parts and the visible content.
        """
        text = raw_text or ""
        thinking_parts: list[str] = []

        if prefilled_prefix:
            # Strip adapter tokens like <|turn>model\n<|think|><|channel>thought from the visible prefix
            clean_prefill = re.sub(
                r"^(?:<\|turn>model\s*)?(?:<\|think\|>)?(?:<\|channel>thought\s*|<(?:think|thought)>\s*)?",
                "",
                prefilled_prefix,
                flags=re.IGNORECASE
            ).strip()
        else:
            clean_prefill = ""

        if reasoning_field and reasoning_field.strip():
            rf = reasoning_field.strip()
            if clean_prefill and not rf.startswith(clean_prefill):
                thinking_parts.append(f"{clean_prefill}\n{rf}")
            else:
                thinking_parts.append(rf)

        # 1. Check complete paired tags: <|channel>thought ... <channel|> or <think> ... </think>
        paired_patterns = [
            r"(?:<\|think\|>)?<\|channel>thought\s*([\s\S]*?)<channel\|>",
            r"<\|thought\|>([\s\S]*?)<\|/thought\|>",
            r"<think>([\s\S]*?)</think>",
            r"<thought>([\s\S]*?)</thought>",
        ]
        for pat in paired_patterns:
            matches = re.findall(pat, text, flags=re.IGNORECASE)
            if matches:
                for m in matches:
                    if m.strip():
                        thinking_parts.append(m.strip())
                text = re.sub(pat, "", text, flags=re.IGNORECASE)

        # 2. Check closing tag without opening tag (happens when opening tag was in the prompt prefill)
        closing_markers = ["<channel|>", "</think>", "</thought>", "<|channel|>"]
        for marker in closing_markers:
            if marker in text:
                before, after = text.split(marker, 1)
                before_clean = re.sub(
                    r"^(?:<\|turn>model\s*)?(?:<\|think\|>)?(?:<\|channel>thought\s*|<(?:think|thought)>\s*)?",
                    "",
                    before,
                    flags=re.IGNORECASE
                ).strip()
                if clean_prefill and before_clean and not before_clean.startswith(clean_prefill):
                    thinking_parts.append(f"{clean_prefill}\n{before_clean}")
                elif before_clean:
                    thinking_parts.append(before_clean)
                elif clean_prefill:
                    thinking_parts.append(clean_prefill)
                text = after
                break
        else:
            # If no closing tag was emitted, check if output starts with an unclosed thought tag
            unclosed_match = re.match(
                r"^\s*(?:<\|think\|>)?(?:<\|channel>thought|<(?:think|thought)>)\s*([\s\S]+)$",
                text,
                flags=re.IGNORECASE
            )
            if unclosed_match:
                body = unclosed_match.group(1)
                # Look for double newline or "Response:" / "Final Answer:" split if model didn't close tag
                split_match = re.split(r"\n\s*(?:Final Response|Response|Answer):\s*", body, maxsplit=1)
                if len(split_match) == 2:
                    thinking_parts.append(split_match[0].strip())
                    text = split_match[1].strip()
            elif clean_prefill and not thinking_parts and self.think:
                # If user defined a custom thinking prefix and the model continued directly:
                # check if the model wrote a paragraph break before answering
                pass

        # Clean trailing end-of-turn tokens
        if self.Assistant_End and self.Assistant_End.strip():
            text = text.replace(self.Assistant_End.strip(), "")
        text = re.sub(r"<turn\|>|<\|im_end\|>|<｜end▁of▁sentence｜>", "", text).strip()

        combined_thinking = "\n\n".join([p for p in thinking_parts if p]).strip()
        return combined_thinking, text

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    @staticmethod
    def _replace_macros(text: str, user_name: str) -> str:
        """Replace macros in the text with user-specific values.
        Args:
            text (str): The text containing macros.
            user_name (str): The user's name.
        Returns:
            str: The text with macros replaced.
        """
        if not text:
            return ""
        return re.sub(r"\{\{user\}\}", lambda _: user_name, text, flags=re.IGNORECASE)

    def build_system_prompt(
        self,
        user_name: str = "User",
        user_description: str = ""
    ) -> str:
        """Build the system prompt including user profile and available tools.
        Args:
            user_name (str): The user's name.
            user_description (str): The user's description.
        Returns:
            str: The formatted system prompt.
        """
        instructions = self.SYSTEMPROMPT.strip() or "You are a helpful assistant."
        parts = [self._replace_macros(instructions, user_name)]
        clean_user_desc = self._replace_macros(user_description.strip(), user_name)
        if clean_user_desc:
            parts.append(f"User Profile ({user_name}):\n{clean_user_desc}")
        else:
            parts.append(f"User Profile ({user_name}):\nThe user's name is {user_name}.")

        active_tools = self.mcp_manager.get_all_enabled_tools()
        if active_tools:
            tool_lines = ["MCP Tools Available:"]
            for t in active_tools:
                t_name = t.get("name", "")
                t_desc = t.get("description", "")
                props = list((t.get("inputSchema") or {}).get("properties", {}).keys())
                arg_hint = ", ".join([f'"{p}": "..."' for p in props])
                tool_lines.append(
                    f"- `{t_name}` ({t.get('server_name', 'MCP')}): {t_desc} "
                    f'(Args: {{{arg_hint}}})'
                )
            tool_lines.append(
                f"To use a tool when needed, either invoke the native tool call OR include "
                f'`[TOOL_CALL: {{"name": "<tool_name>", "arguments": {{...}}}}]` in your response. '
                f"For web search, you may also use `[WEB_SEARCH: <search query>]`. "
                "For images use [GENERATE_IMAGE: <visual description>]."
            )
            parts.append("\n".join(tool_lines))
        elif self.enable_auto_image_tool:
            parts.append(
                f"Image Generation Tool Instruction:\n"
                "For an image request include [GENERATE_IMAGE: <visual description>]."
            )

        return "\n\n".join(parts)

    def create_new_chat(
        self,
        user_id: int,
        user_name: str = "User",
        user_description: str = ""
    ) -> dict[str, Any]:
        """Create a new chat session for the specified user.
        Args:
            user_id (int): The ID of the user.
            user_name (str): The name of the user.
            user_description (str): The description of the user.
        Returns:
            dict[str, Any]: The chat session data.
        Raises:
            ValueError: If the provided user_id does not match the current user_id.
        """
        if self.user_id is not None and user_id != self.user_id:
            raise ValueError("Invalid chat owner")
        messages = [{"role": "system", "content": self.build_system_prompt(user_name, user_description)}]
        title = "New Chat"
        temp_file = self.chats_dir / f"chat_{uuid.uuid4().hex[:8]}.json"

        chat_id = self.DB_Connector.execute_insert(
            """
            INSERT INTO ChatHistory (UserID, Title, ChatFile, UpdatedAt)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (user_id, title, temp_file.as_posix())
        )

        final_file = self.chats_dir / f"chat_{chat_id}.json"
        self.DB_Connector.execute_query(
            "UPDATE ChatHistory SET ChatFile = ? WHERE ChatID = ?",
            (final_file.as_posix(), chat_id)
        )

        chat_payload = {
            "ChatID": chat_id,
            "UserID": user_id,
            "Title": title,
            "ChatFile": final_file.as_posix(),
            "messages": messages,
        }
        self._write_chat_file(final_file.as_posix(), chat_payload)
        self.chat_history = messages
        return chat_payload

    def _write_chat_file(self, file_path: str, payload: dict[str, Any]):
        """Write the chat session payload to a JSON file, ensuring thread safety.
        Args:
            file_path (str): The path to the chat file.
            payload (dict[str, Any]): The chat session data to write.
        """
        with self._lock:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)

    def load_chat_session(self, chat_id: int) -> Optional[dict[str, Any]]:
        """Load a chat session and its messages by ChatID.
        Args:
            chat_id (int): The ID of the chat session to load.
        Returns:
            Optional[dict[str, Any]]: The loaded chat session data or None if not found.
        """
        with self._lock:
            record = self.DB_Connector.fetch_one_dict(
                """
                SELECT ch.ChatID, ch.UserID, ch.Title, ch.ChatFile, ch.UpdatedAt
                FROM ChatHistory ch
                WHERE ch.ChatID = ? AND (? IS NULL OR ch.UserID = ?)
                """,
                (chat_id, self.user_id, self.user_id)
            )
            if not record:
                return None

            chat_file = record.get("ChatFile", "")
            messages: list[dict[str, Any]] = []
            if chat_file and os.path.isfile(chat_file):
                try:
                    with open(chat_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, dict):
                            messages = data.get("messages", [])
                        elif isinstance(data, list):
                            messages = data
                except (OSError, json.JSONDecodeError):
                    messages = []

            record["messages"] = messages
            self.chat_history = messages
            return record
## Continue Adding Comments From Here
    def save_chat_session(self, chat_id: int, messages: list[dict[str, Any]], title: Optional[str] = None):
        """Save updated messages to the chat file and update timestamp in SQLite."""
        with self._lock:
            record = self.DB_Connector.fetch_one_dict(
                "SELECT * FROM ChatHistory WHERE ChatID = ? AND (? IS NULL OR UserID = ?)",
                (chat_id, self.user_id, self.user_id)
            )
            if not record:
                return

            new_title = title or record.get("Title", "Chat")
            chat_file = record.get("ChatFile") or (self.chats_dir / f"chat_{chat_id}.json").as_posix()

            self.DB_Connector.execute_query(
                """
                UPDATE ChatHistory
                SET Title = ?, ChatFile = ?, UpdatedAt = CURRENT_TIMESTAMP
                WHERE ChatID = ?
                """,
                (new_title, chat_file, chat_id)
            )

            payload = {
                "ChatID": chat_id,
                "UserID": record["UserID"],
                "Title": new_title,
                "ChatFile": chat_file,
                "messages": messages,
            }
            self._write_chat_file(chat_file, payload)
            self.chat_history = messages

    def delete_chat_message(self, chat_id: int, message_index: int) -> dict[str, Any]:
        """
        Delete a user or assistant message at `message_index` from a chat session.
        System messages (role == 'system') cannot be deleted.
        """
        with self._lock:
            session = self.load_chat_session(chat_id)
            if not session:
                raise ValueError(f"Chat session {chat_id} not found.")

            messages = session.get("messages", [])
            if message_index < 0 or message_index >= len(messages):
                raise ValueError(f"Message index {message_index} out of range.")

            target_msg = messages[message_index]
            if target_msg.get("role") == "system":
                raise ValueError("System messages cannot be deleted.")

            deleted_msg = messages.pop(message_index)
            self.save_chat_session(chat_id, messages)
            return {
                "success": True,
                "chat_id": chat_id,
                "deleted_index": message_index,
                "deleted_message": deleted_msg,
                "messages": messages,
            }

    def delete_chat_session(self, chat_id: int) -> bool:
        with self._lock:
            record = self.DB_Connector.fetch_one_dict(
                "SELECT ChatFile FROM ChatHistory WHERE ChatID = ? AND (? IS NULL OR UserID = ?)",
                (chat_id, self.user_id, self.user_id)
            )
            if not record:
                return False
            chat_file = record.get("ChatFile", "")
            if chat_file and os.path.isfile(chat_file):
                try:
                    os.remove(chat_file)
                except OSError:
                    pass
            self.DB_Connector.execute_query("DELETE FROM ChatHistory WHERE ChatID = ?", (chat_id,))
            return True

    # ------------------------------------------------------------------
    # ComfyUI Workflow Management & Image Generation
    # ------------------------------------------------------------------
    def list_comfy_workflows(self) -> list[dict[str, Any]]:
        return self.DB_Connector.fetch_all_dicts(
            "SELECT * FROM ComfyWorkflows ORDER BY IsDefault DESC, WorkflowID ASC"
        )

    def get_active_workflow(self) -> Optional[dict[str, Any]]:
        wf = self.DB_Connector.fetch_one_dict(
            "SELECT * FROM ComfyWorkflows WHERE IsDefault = 1 LIMIT 1"
        )
        if not wf:
            wf = self.DB_Connector.fetch_one_dict(
                "SELECT * FROM ComfyWorkflows ORDER BY WorkflowID ASC LIMIT 1"
            )
        return wf

    def set_active_workflow(self, workflow_id: int) -> bool:
        exists = self.DB_Connector.fetch_one(
            "SELECT WorkflowID FROM ComfyWorkflows WHERE WorkflowID = ?",
            (workflow_id,)
        )
        if not exists:
            return False
        self.DB_Connector.execute_query("UPDATE ComfyWorkflows SET IsDefault = 0")
        self.DB_Connector.execute_query(
            "UPDATE ComfyWorkflows SET IsDefault = 1 WHERE WorkflowID = ?",
            (workflow_id,)
        )
        return True

    def add_custom_workflow(self, name: str, workflow_json: dict[str, Any], filename: str) -> int:
        safe_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", filename)
        if not safe_name.lower().endswith(".json"):
            safe_name += ".json"
        dest_path = self.workflows_dir / safe_name
        with open(dest_path, "w", encoding="utf-8") as f:
            json.dump(workflow_json, f, indent=2)

        existing = self.DB_Connector.fetch_one(
            "SELECT WorkflowID FROM ComfyWorkflows WHERE FilePath = ?",
            (dest_path.as_posix(),)
        )
        if existing:
            wf_id = existing[0]
            self.DB_Connector.execute_query(
                "UPDATE ComfyWorkflows SET Name = ? WHERE WorkflowID = ?",
                (name, wf_id)
            )
            return wf_id

        return self.DB_Connector.execute_insert(
            "INSERT INTO ComfyWorkflows (Name, FilePath, IsDefault) VALUES (?, ?, 0)",
            (name, dest_path.as_posix())
        )

    def delete_workflow(self, workflow_id: int) -> bool:
        wf = self.DB_Connector.fetch_one_dict(
            "SELECT * FROM ComfyWorkflows WHERE WorkflowID = ?",
            (workflow_id,)
        )
        if not wf:
            return False
        file_path = wf.get("FilePath", "")
        if file_path and os.path.isfile(file_path) and Path(file_path).name != "default_txt2img.json":
            try:
                os.remove(file_path)
            except OSError:
                pass
        self.DB_Connector.execute_query(
            "DELETE FROM ComfyWorkflows WHERE WorkflowID = ?",
            (workflow_id,)
        )
        return True

    def list_comfy_loras(self) -> list[str]:
        """Fetch available LoRA filenames from the connected ComfyUI server."""
        base_url = self.comfy_base_url.rstrip("/")
        loras: list[str] = []

        # 1. Try ComfyUI /models/loras endpoint
        try:
            resp = requests.get(f"{base_url}/models/loras", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    loras = [str(item) for item in data if item]
        except Exception:
            pass

        # 2. Fallback to /object_info/LoraLoaderModelOnly or /object_info/LoraLoader
        if not loras:
            for node_class in ("LoraLoaderModelOnly", "LoraLoader"):
                try:
                    resp = requests.get(f"{base_url}/object_info/{node_class}", timeout=5)
                    if resp.status_code == 200:
                        data = resp.json()
                        node_info = data.get(node_class, {}) if isinstance(data, dict) else {}
                        req_inputs = node_info.get("input", {}).get("required", {})
                        lora_input = req_inputs.get("lora_name")
                        if isinstance(lora_input, list) and len(lora_input) > 0 and isinstance(lora_input[0], list):
                            loras = [str(item) for item in lora_input[0] if item]
                            if loras:
                                break
                except Exception:
                    pass

        # Deduplicate and sort case-insensitively
        unique_loras = sorted(set(loras), key=lambda s: s.lower())
        return unique_loras

    def populate_workflow_placeholders(
        self,
        workflow_template: dict[str, Any],
        positive_prompt: str,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_name: Optional[str] = None,
        lora_strength: float = 1.0
    ) -> dict[str, Any]:
        """
        Populate a ComfyUI API JSON workflow with positive_prompt, negative_prompt, seed, width, height, and optional LoRA.
        Supports:
        1. Explicit string placeholders ({{prompt}}, %prompt%, {{negative_prompt}}, %negative_prompt%,
           {{seed}}, %seed%, {{width}}, %width%, {{height}}, %height%, {{lora}}, %lora%).
        2. Direct ComfyUI API exports (like AnimaAPI.json and AnimaLORA.json) that do not contain placeholder tokens by:
           - Tracing KSampler / SamplerCustom `positive` and `negative` input node links to their
             upstream CLIPTextEncode (or text encoding) nodes.
           - Matching `_meta.title` (e.g. "CLIP Text Encode (Positive Prompt)" / "(Negative Prompt)").
           - Updating KSampler `seed` / `noise_seed` and EmptyLatentImage `width` / `height` when overridden.
           - Updating or dynamically inserting a `LoraLoaderModelOnly` node when `lora_name` is provided,
             or bypassing hardcoded LoRA nodes when `lora_name` is empty.
        """
        neg = negative_prompt if negative_prompt is not None else self.negative_prompt
        actual_seed = seed if seed is not None else random.randint(1, 2**48 - 1)
        w = width or self.image_width
        h = height or self.image_height
        clean_lora = (lora_name or "").strip()

        wf = copy.deepcopy(workflow_template)
        pos_replaced = False
        neg_replaced = False
        seed_replaced = False
        width_replaced = False
        height_replaced = False
        lora_replaced = False

        def replace_in_node(obj: Any) -> Any:
            nonlocal pos_replaced, neg_replaced, seed_replaced, width_replaced, height_replaced, lora_replaced
            if isinstance(obj, dict):
                return {k: replace_in_node(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace_in_node(item) for item in obj]
            elif isinstance(obj, str):
                stripped = obj.strip()
                if stripped in ("{{seed}}", "%seed%"):
                    seed_replaced = True
                    return actual_seed
                if stripped in ("{{width}}", "%width%"):
                    width_replaced = True
                    return w
                if stripped in ("{{height}}", "%height%"):
                    height_replaced = True
                    return h

                res = obj
                for token in ("{{prompt}}", "%prompt%"):
                    if token in res:
                        pos_replaced = True
                        res = res.replace(token, positive_prompt)
                for token in ("{{negative_prompt}}", "%negative_prompt%"):
                    if token in res:
                        neg_replaced = True
                        res = res.replace(token, neg)
                for token in ("{{seed}}", "%seed%"):
                    if token in res:
                        seed_replaced = True
                        res = res.replace(token, str(actual_seed))
                for token in ("{{width}}", "%width%"):
                    if token in res:
                        width_replaced = True
                        res = res.replace(token, str(w))
                for token in ("{{height}}", "%height%"):
                    if token in res:
                        height_replaced = True
                        res = res.replace(token, str(h))
                for token in ("{{lora}}", "%lora%"):
                    if token in res:
                        lora_replaced = True
                        res = res.replace(token, clean_lora)
                return res
            return obj

        populated = replace_in_node(wf)

        if not isinstance(populated, dict):
            return populated

        # Helper to set prompt text on a target node ID (resolving upstream if needed)
        def set_node_prompt_text(node_id: str, text_val: str) -> bool:
            visited = set()
            curr_id = str(node_id)
            while curr_id and curr_id not in visited:
                visited.add(curr_id)
                node = populated.get(curr_id)
                if not isinstance(node, dict):
                    return False
                inputs = node.get("inputs")
                if not isinstance(inputs, dict):
                    return False

                # Check common text input keys in CLIPTextEncode / conditioning nodes
                for key in ("text", "prompt", "positive", "clip_l", "t5xxl"):
                    if key in inputs and isinstance(inputs[key], str):
                        inputs[key] = text_val
                        return True

                # Follow upstream conditioning link if this node is a conditioning modifier
                next_id = None
                for link_key in ("conditioning", "conditioning_1", "positive", "negative"):
                    val = inputs.get(link_key)
                    if isinstance(val, list) and len(val) >= 1:
                        next_id = str(val[0])
                        break
                curr_id = next_id
            return False

        # Helper to set width/height on a target latent image node ID (resolving upstream if needed)
        def set_node_dimensions(node_id: str) -> tuple[bool, bool]:
            w_set = False
            h_set = False
            visited = set()
            curr_id = str(node_id)
            while curr_id and curr_id not in visited:
                visited.add(curr_id)
                node = populated.get(curr_id)
                if not isinstance(node, dict):
                    break
                inputs = node.get("inputs")
                if not isinstance(inputs, dict):
                    break

                if "width" in inputs and isinstance(inputs["width"], (int, float)):
                    inputs["width"] = int(w)
                    w_set = True
                if "height" in inputs and isinstance(inputs["height"], (int, float)):
                    inputs["height"] = int(h)
                    h_set = True
                if w_set or h_set:
                    break

                next_id = None
                for link_key in ("samples", "latent", "latent_image"):
                    val = inputs.get(link_key)
                    if isinstance(val, list) and len(val) >= 1:
                        next_id = str(val[0])
                        break
                curr_id = next_id
            return w_set, h_set

        # 1. Trace KSampler / sampler nodes for positive & negative links, latent_image dimensions, and seed
        for node_id, node_data in populated.items():
            if not isinstance(node_data, dict):
                continue
            class_type = str(node_data.get("class_type", ""))
            inputs = node_data.get("inputs")
            if not isinstance(inputs, dict):
                continue

            if "Sampler" in class_type or "seed" in inputs or "noise_seed" in inputs:
                if not seed_replaced:
                    if "seed" in inputs and isinstance(inputs["seed"], int):
                        inputs["seed"] = actual_seed
                    elif "noise_seed" in inputs and isinstance(inputs["noise_seed"], int):
                        inputs["noise_seed"] = actual_seed

                if not pos_replaced:
                    pos_link = inputs.get("positive")
                    if isinstance(pos_link, list) and len(pos_link) >= 1:
                        if set_node_prompt_text(str(pos_link[0]), positive_prompt):
                            pos_replaced = True

                if not neg_replaced:
                    neg_link = inputs.get("negative")
                    if isinstance(neg_link, list) and len(neg_link) >= 1:
                        if set_node_prompt_text(str(neg_link[0]), neg):
                            neg_replaced = True

                if not (width_replaced and height_replaced):
                    latent_link = inputs.get("latent_image") or inputs.get("latent") or inputs.get("samples")
                    if isinstance(latent_link, list) and len(latent_link) >= 1:
                        w_ok, h_ok = set_node_dimensions(str(latent_link[0]))
                        if w_ok:
                            width_replaced = True
                        if h_ok:
                            height_replaced = True

        # 2. Fallback for dimensions: update any EmptyLatentImage / latent generator node
        if not (width_replaced and height_replaced):
            for node_id, node_data in populated.items():
                if not isinstance(node_data, dict):
                    continue
                class_type = str(node_data.get("class_type", "")).lower()
                inputs = node_data.get("inputs")
                if not isinstance(inputs, dict):
                    continue
                is_latent_node = ("latent" in class_type and "empty" in class_type) or (
                    "width" in inputs and "height" in inputs and "batch_size" in inputs
                )
                if is_latent_node:
                    if not width_replaced and isinstance(inputs.get("width"), (int, float)):
                        inputs["width"] = int(w)
                        width_replaced = True
                    if not height_replaced and isinstance(inputs.get("height"), (int, float)):
                        inputs["height"] = int(h)
                        height_replaced = True

        # 2. Fallback: match by _meta.title or class_type if not linked directly on KSampler
        if not pos_replaced or not neg_replaced:
            clip_nodes: list[tuple[str, dict[str, Any]]] = []
            for node_id, node_data in populated.items():
                if not isinstance(node_data, dict):
                    continue
                class_type = str(node_data.get("class_type", ""))
                meta_title = str(node_data.get("_meta", {}).get("title", "")).lower()
                inputs = node_data.get("inputs")
                if not isinstance(inputs, dict):
                    continue

                if "cliptextencode" in class_type.lower() or "text" in inputs:
                    if not pos_replaced and "positive" in meta_title:
                        if set_node_prompt_text(str(node_id), positive_prompt):
                            pos_replaced = True
                    elif not neg_replaced and "negative" in meta_title:
                        if set_node_prompt_text(str(node_id), neg):
                            neg_replaced = True
                    else:
                        clip_nodes.append((str(node_id), node_data))

            # If still not replaced and there are generic CLIPTextEncode nodes, assign first to positive
            if not pos_replaced and clip_nodes:
                set_node_prompt_text(clip_nodes[0][0], positive_prompt)
                pos_replaced = True
                if not neg_replaced and len(clip_nodes) > 1:
                    set_node_prompt_text(clip_nodes[1][0], neg)
                    neg_replaced = True

        # 3. Handle LoRA node injection, update, or bypass
        existing_lora_nodes: list[tuple[str, dict[str, Any]]] = []
        for node_id, node_data in populated.items():
            if not isinstance(node_data, dict):
                continue
            class_type = str(node_data.get("class_type", ""))
            if class_type in ("LoraLoaderModelOnly", "LoraLoader"):
                existing_lora_nodes.append((str(node_id), node_data))

        if clean_lora:
            if existing_lora_nodes:
                # Update existing LoRA loader node(s)
                for _, l_node in existing_lora_nodes:
                    l_inputs = l_node.get("inputs")
                    if isinstance(l_inputs, dict):
                        l_inputs["lora_name"] = clean_lora
                        if "strength_model" in l_inputs:
                            l_inputs["strength_model"] = lora_strength
                        if "strength_clip" in l_inputs:
                            l_inputs["strength_clip"] = lora_strength
            elif not lora_replaced:
                # Dynamically insert a LoraLoaderModelOnly node (like node "50" in AnimaLORA.json)
                # Find the sampler node's model input link
                sampler_nodes: list[tuple[str, dict[str, Any]]] = []
                for node_id, node_data in populated.items():
                    if not isinstance(node_data, dict):
                        continue
                    class_type = str(node_data.get("class_type", ""))
                    inputs = node_data.get("inputs")
                    if isinstance(inputs, dict) and ("Sampler" in class_type or "seed" in inputs or "noise_seed" in inputs):
                        if isinstance(inputs.get("model"), list) and len(inputs["model"]) >= 2:
                            sampler_nodes.append((str(node_id), node_data))

                if sampler_nodes:
                    # Pick an unused node ID ("50" preferred to match AnimaLORA.json, else max+1)
                    lora_node_id = "50"
                    if lora_node_id in populated:
                        numeric_ids = [int(k) for k in populated.keys() if str(k).isdigit()]
                        lora_node_id = str((max(numeric_ids) + 1) if numeric_ids else 50)

                    first_sampler_inputs = sampler_nodes[0][1]["inputs"]
                    upstream_model_link = copy.deepcopy(first_sampler_inputs["model"])

                    populated[lora_node_id] = {
                        "inputs": {
                            "lora_name": clean_lora,
                            "strength_model": lora_strength,
                            "model": upstream_model_link,
                        },
                        "class_type": "LoraLoaderModelOnly",
                        "_meta": {
                            "title": "Load LoRA",
                        },
                    }

                    for _, s_node in sampler_nodes:
                        s_inputs = s_node.get("inputs")
                        if isinstance(s_inputs, dict) and s_inputs.get("model") == upstream_model_link:
                            s_inputs["model"] = [lora_node_id, 0]
        else:
            # When no LoRA is selected, bypass any hardcoded LoraLoader node in the template
            if existing_lora_nodes:
                for l_id, l_node in existing_lora_nodes:
                    l_inputs = l_node.get("inputs")
                    if not isinstance(l_inputs, dict):
                        continue
                    upstream_model = l_inputs.get("model")
                    upstream_clip = l_inputs.get("clip")
                    if isinstance(upstream_model, list) and len(upstream_model) >= 2:
                        # Rewire any downstream node referencing this LoRA node's model/clip output
                        for _, d_node in populated.items():
                            if not isinstance(d_node, dict):
                                continue
                            d_inputs = d_node.get("inputs")
                            if not isinstance(d_inputs, dict):
                                continue
                            for k, v in list(d_inputs.items()):
                                if isinstance(v, list) and len(v) >= 2 and str(v[0]) == l_id:
                                    if int(v[1]) == 0:
                                        d_inputs[k] = copy.deepcopy(upstream_model)
                                    elif int(v[1]) == 1 and isinstance(upstream_clip, list) and len(upstream_clip) >= 2:
                                        d_inputs[k] = copy.deepcopy(upstream_clip)
                        populated.pop(l_id, None)

        return populated

    def generate_image_comfyui(
        self,
        positive_prompt: str,
        negative_prompt: Optional[str] = None,
        workflow_id: Optional[int] = None,
        seed: Optional[int] = None,
        lora_name: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Execute the active (or specified) ComfyUI workflow with the given positive prompt
        and save the generated image to Data/GeneratedImages/.
        """
        if workflow_id is not None:
            wf_record = self.DB_Connector.fetch_one_dict(
                "SELECT * FROM ComfyWorkflows WHERE WorkflowID = ?",
                (workflow_id,)
            )
        else:
            wf_record = self.get_active_workflow()

        if not wf_record or not os.path.isfile(wf_record["FilePath"]):
            return {
                "success": False,
                "error": "No valid ComfyUI workflow file found.",
                "prompt": positive_prompt,
            }

        try:
            with open(wf_record["FilePath"], "r", encoding="utf-8") as f:
                workflow_template = json.load(f)
        except Exception as err:
            return {
                "success": False,
                "error": f"Failed to load workflow JSON: {err}",
                "prompt": positive_prompt,
            }

        populated_workflow = self.populate_workflow_placeholders(
            workflow_template=workflow_template,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            lora_name=lora_name,
        )

        client_id = str(uuid.uuid4())
        base_url = self.comfy_base_url.rstrip("/")

        try:
            resp = requests.post(
                f"{base_url}/prompt",
                json={"prompt": populated_workflow, "client_id": client_id},
                timeout=15
            )
            resp.raise_for_status()
            prompt_id = resp.json().get("prompt_id")
            if not prompt_id:
                return {
                    "success": False,
                    "error": "ComfyUI did not return a prompt_id.",
                    "prompt": positive_prompt,
                }
        except requests.RequestException as err:
            return {
                "success": False,
                "error": f"Could not connect to ComfyUI at {base_url}: {err}",
                "prompt": positive_prompt,
            }

        # Poll /history/{prompt_id} until output images are ready
        deadline = time.time() + 180.0
        output_image_meta: Optional[dict[str, Any]] = None

        while time.time() < deadline:
            try:
                hist_resp = requests.get(f"{base_url}/history/{prompt_id}", timeout=10)
                if hist_resp.status_code == 200:
                    hist_data = hist_resp.json()
                    if prompt_id in hist_data:
                        outputs = hist_data[prompt_id].get("outputs", {})
                        for node_output in outputs.values():
                            images = node_output.get("images", [])
                            if images:
                                output_image_meta = images[0]
                                break
                        if output_image_meta:
                            break
                        status_info = hist_data[prompt_id].get("status", {})
                        if status_info.get("status_str") == "error":
                            return {
                                "success": False,
                                "error": f"ComfyUI execution error: {status_info}",
                                "prompt": positive_prompt,
                            }
            except requests.RequestException:
                pass
            time.sleep(1.0)

        if not output_image_meta:
            return {
                "success": False,
                "error": "Timed out waiting for ComfyUI image generation.",
                "prompt": positive_prompt,
            }

        # Download the rendered image from ComfyUI /view
        query = urllib.parse.urlencode({
            "filename": output_image_meta.get("filename", ""),
            "subfolder": output_image_meta.get("subfolder", ""),
            "type": output_image_meta.get("type", "output"),
        })
        try:
            img_resp = requests.get(f"{base_url}/view?{query}", timeout=30)
            img_resp.raise_for_status()
            local_filename = f"gen_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
            local_path = self.generated_images_dir / local_filename
            with open(local_path, "wb") as f:
                f.write(img_resp.content)

            return {
                "success": True,
                "image_url": f"/api/images/{local_filename}",
                "local_path": local_path.as_posix(),
                "prompt": positive_prompt,
                "workflow_name": wf_record.get("Name", "Custom"),
            }
        except Exception as err:
            return {
                "success": False,
                "error": f"Failed to download image from ComfyUI: {err}",
                "prompt": positive_prompt,
            }

    def build_image_prompt(
        self,
        mode: str = "context",
        scene_description: str = "",
        recent_messages: Optional[list[dict[str, Any]]] = None
    ) -> str:
        """
        Use the connected LLM and the user-defined prompt template for each image generation case
        ("context" or "custom") to generate a detailed ComfyUI image prompt.
        Falls back to a structured tag prompt if the LLM is unreachable.
        """

        context_snippet = ""
        if recent_messages:
            filtered_recent = self.prepare_messages_for_llm_context(recent_messages)
            non_sys = [
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in filtered_recent[-5:]
                if m.get("role") in ("user", "assistant") and m.get("content")
            ]
            context_snippet = "\n".join(non_sys)

        if mode not in self.image_case_prompts:
            raise ValueError("Unsupported image mode.")
        case_key = mode
        case_template = self.image_case_prompts.get(case_key, "")

        # Populate macros in the user-configured case prompt template
        populated_instruction = case_template
        replacements = {
            "{{context}}": context_snippet,
            "{{request}}": scene_description or "",
        }
        for token, val in replacements.items():
            populated_instruction = re.sub(re.escape(token), lambda _: val, populated_instruction, flags=re.IGNORECASE)

        # Ensure essential context is appended if the user wrote a short custom instruction without macros
        if case_key == "context" and "{{context}}" not in case_template.lower() and context_snippet:
            populated_instruction += f"\nRecent Conversation Context:\n{context_snippet}"
        if case_key == "custom" and scene_description and "{{request}}" not in case_template.lower():
            populated_instruction += f"\nRequested Scene / Action: {scene_description}"

        llm_generated = self._generate_image_prompt_via_llm(populated_instruction)
        if llm_generated:
            return llm_generated

        return scene_description or context_snippet or "Illustrate the conversation."

    def _generate_image_prompt_via_llm(self, instruction_prompt: str) -> str:
        """
        Query the connected LLM (via /v1/chat/completions with fallback to raw /v1/completions or
        KoboldCpp /api/v1/generate) to generate the ComfyUI positive image prompt.
        """
        base_url = self.llm_base_url.rstrip("/")
        sys_msg = self.image_prompt_system.strip() or (
            "You are an expert Stable Diffusion / ComfyUI image prompt generator. "
            "Output ONLY the comma-separated positive image prompt tags and visual description."
        )

        # 1. Try OpenAI-compatible /v1/chat/completions
        try:
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": self.llm_model,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": instruction_prompt},
                    ],
                    "temperature": 0.5,
                    "max_tokens": 220,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                msg_obj = data.get("choices", [{}])[0].get("message", {})
                raw = msg_obj.get("content", "")
                _, clean = self.split_thinking_and_content(raw)
                clean = clean.strip().strip('"').strip("'")
                if clean:
                    return clean
        except Exception:
            pass

        # 2. Fallback to raw completion (/v1/completions or KoboldCpp /api/v1/generate)
        raw_prompt = (
            f"{self.System_Start}{sys_msg}{self.System_End}"
            f"{self.User_Start}{instruction_prompt}{self.User_End}"
            f"{self.Assistant_Start}"
        )
        stop_tokens = [s for s in [self.Assistant_End.strip(), self.User_Start.strip(), "<turn|>", "<|im_end|>"] if s]

        for ep, payload in (
            (
                "/v1/completions",
                {
                    "model": self.llm_model,
                    "prompt": raw_prompt,
                    "temperature": 0.5,
                    "max_tokens": 220,
                    "stop": stop_tokens,
                },
            ),
            (
                "/api/v1/generate",
                {
                    "prompt": raw_prompt,
                    "temperature": 0.5,
                    "max_length": 220,
                    "stop_sequence": stop_tokens,
                },
            ),
        ):
            try:
                resp = requests.post(f"{base_url}{ep}", json=payload, timeout=30)
                if resp.status_code == 200:
                    data = resp.json()
                    text = (
                        data.get("choices", [{}])[0].get("text", "")
                        if "choices" in data
                        else data.get("results", [{}])[0].get("text", "")
                    )
                    _, clean = self.split_thinking_and_content(text)
                    clean = clean.strip().strip('"').strip("'")
                    if clean:
                        return clean
            except Exception:
                pass

        return ""

    # ------------------------------------------------------------------
    # Local LLM Client (KoboldCpp / llama.cpp)
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_user_image_intent(user_message: str) -> Optional[str]:
        pattern = re.compile(
            r"\b(?:send|show|take|generate|draw|make|give)\b[\s\w]{0,25}?\b(?:picture|photo|image|illustration|pic)\b\s*(.*)",
            re.IGNORECASE
        )
        match = pattern.search(user_message)
        if match:
            extra = match.group(1).strip(" .,!?")
            return extra or user_message.strip()
        return None

    @staticmethod
    def _is_manual_image_message(msg: dict[str, Any]) -> bool:
        """Return True if the message is a standalone manual ComfyUI image turn."""
        if msg.get("is_manual_image"):
            return True
        if msg.get("role") == "assistant" and (msg.get("generated_image") or msg.get("generated_images")):
            content = (msg.get("content") or "").strip()
            if re.match(
                r"^\*[^*]+—\s*(?:Face Portrait|Full Body Portrait|Current Scene|Generated Image)\*$",
                content,
                flags=re.IGNORECASE,
            ):
                return True
        return False

    def _format_past_thinking_block(self, thinking_text: str) -> str:
        """Wrap past thinking text in the active adapter's thought tags when included in context."""
        cleaned = (thinking_text or "").strip()
        if not cleaned:
            return ""
        gen = self.Assistant_Gen or ""
        if "<|channel>thought" in gen:
            return f"<|channel>thought\n{cleaned}<channel|>\n"
        if "<thought>" in gen:
            return f"<thought>\n{cleaned}\n</thought>\n"
        return f"<think>\n{cleaned}\n</think>\n"

    def prepare_messages_for_llm_context(
        self,
        messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Filter and sanitize chat history before sending to the LLM:
        1. If `truncate_image_prompts_from_context` is True:
           - Omit standalone manual image-generation turns (`is_manual_image`) from context while keeping them in chat.
           - Strip `[GENERATE_IMAGE: ...]` tags and `image_prompt` metadata from message context.
        2. If `exclude_past_thinking_from_context` is True:
           - Strip any `<think>...</think>`, `<thought>...</thought>`, or `<|channel>thought...<channel|>` blocks
             and do not include `msg["thinking"]` from past assistant turns.
           If `exclude_past_thinking_from_context` is False:
           - Prepend `msg["thinking"]` (wrapped in thought tags) to past assistant turns so the model sees its prior reasoning.
        """
        prepared: list[dict[str, Any]] = []
        thought_tag_patterns = [
            r"(?:<\|think\|>)?<\|channel>thought\s*[\s\S]*?<channel\|>",
            r"<\|thought\|>[\s\S]*?<\|/thought\|>",
            r"<think>[\s\S]*?</think>",
            r"<thought>[\s\S]*?</thought>",
        ]

        for msg in messages:
            role = msg.get("role", "user")
            if self.truncate_image_prompts_from_context and self._is_manual_image_message(msg):
                continue

            content = str(msg.get("content") or "")

            if self.truncate_image_prompts_from_context and role == "assistant":
                content = re.sub(r"\[GENERATE_IMAGE:\s*[^\]]+\]", "", content, flags=re.IGNORECASE).strip()
                if not content and (msg.get("generated_image") or msg.get("generated_images")):
                    continue

            if role == "assistant":
                # Always clean any raw thought tags embedded in content first
                for pat in thought_tag_patterns:
                    content = re.sub(pat, "", content, flags=re.IGNORECASE).strip()

                if not self.exclude_past_thinking_from_context:
                    past_thinking = (msg.get("thinking") or "").strip()
                    if past_thinking:
                        content = f"{self._format_past_thinking_block(past_thinking)}{content}"

            entry: dict[str, Any] = {
                "role": role,
                "content": content,
            }
            if msg.get("attached_image"):
                entry["attached_image"] = msg["attached_image"]
            prepared.append(entry)

        return prepared

    def build_raw_prompt_from_history(
        self,
        messages: list[dict[str, Any]],
        think: bool = True
    ) -> str:
        """
        Build a full raw prompt string using the loaded Adapter tokens and Thinking_Prefix.
        """
        filtered_messages = self.prepare_messages_for_llm_context(messages)
        prompt_chunks: list[str] = []
        last_index = len(filtered_messages) - 1

        for idx, msg in enumerate(filtered_messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                prompt_chunks.append(f"{self.System_Start}{content}{self.System_End}")
            elif role == "assistant":
                prompt_chunks.append(f"{self.Assistant_Start}{content}{self.Assistant_End}")
            elif role == "user":
                if idx == last_index:
                    prompt_chunks.append(self.Format_Message(content, think=think))
                else:
                    prompt_chunks.append(f"{self.User_Start}{content}{self.User_End}")

        return "".join(prompt_chunks)

    @staticmethod
    def _extract_inline_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
        """
        Extract inline tool call tags from model output:
        - `[TOOL_CALL: {"name": "...", "arguments": {...}}]`
        - `[WEB_SEARCH: <query>]`
        - `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
        - `<|tool_call>call:tool_name{...}<tool_call|>` (Gemma 4 format)
        Returns `(cleaned_text, parsed_tool_calls)`.
        """
        if not text:
            return "", []
        calls: list[dict[str, Any]] = []
        cleaned = text

        def _parse_json_tool_obj(raw_json: str) -> Optional[dict[str, Any]]:
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments") or obj.get("args") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"input": args}
                    return {
                        "name": str(obj["name"]).strip(),
                        "arguments": args if isinstance(args, dict) else {},
                    }
            except json.JSONDecodeError:
                pass
            return None

        # 1. [TOOL_CALL: {...}]
        pattern_bracket = re.compile(r"\[TOOL_CALL:\s*(\{[\s\S]*?\})\s*\]", re.IGNORECASE)
        for match in pattern_bracket.finditer(cleaned):
            parsed = _parse_json_tool_obj(match.group(1))
            if parsed:
                calls.append(parsed)
        cleaned = pattern_bracket.sub("", cleaned)

        # 2. [WEB_SEARCH: <query>]
        pattern_ws = re.compile(r"\[WEB_SEARCH:\s*([^\]]+)\]", re.IGNORECASE)
        for match in pattern_ws.finditer(cleaned):
            q = match.group(1).strip().strip("\"'")
            if q:
                calls.append({"name": "web_search", "arguments": {"query": q}})
        cleaned = pattern_ws.sub("", cleaned)

        # 3. <tool_call>{...}</tool_call>
        pattern_xml = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)
        for match in pattern_xml.finditer(cleaned):
            parsed = _parse_json_tool_obj(match.group(1))
            if parsed:
                calls.append(parsed)
        cleaned = pattern_xml.sub("", cleaned)

        # 4. Gemma 4 <|tool_call>call:tool_name{...}<tool_call|>
        pattern_gemma = re.compile(
            r"<\|tool_call>call:([a-zA-Z0-9_\-]+)\{([\s\S]*?)\}(?:<tool_call\|>|<\|tool_call\|>)",
            re.IGNORECASE,
        )
        for match in pattern_gemma.finditer(cleaned):
            t_name = match.group(1).strip()
            raw_inner = match.group(2).strip()
            args_dict: dict[str, Any] = {}
            if raw_inner:
                try:
                    args_dict = json.loads("{" + raw_inner + "}")
                except json.JSONDecodeError:
                    # Parse unquoted key:value pairs like query:"latest news", max_results:5
                    for kv in re.finditer(r'([a-zA-Z0-9_]+)\s*:\s*(?:"([^"]*)"|\'([^\']*)\'|([^,}]+))', raw_inner):
                        k = kv.group(1).strip()
                        v = kv.group(2) if kv.group(2) is not None else (kv.group(3) if kv.group(3) is not None else (kv.group(4) or "").strip())
                        args_dict[k] = v
            if t_name:
                calls.append({"name": t_name, "arguments": args_dict})
        cleaned = pattern_gemma.sub("", cleaned)

        return cleaned.strip(), calls

    def query_local_llm(
        self,
        messages: list[dict[str, Any]],
        image_base64: Optional[str] = None,
        allow_tools: bool = True
    ) -> dict[str, Any]:
        """
        Send the conversation to KoboldCpp or llama.cpp.
        Supports:
        1. Custom Thinking Prefix injection (via raw completion `/v1/completions` when a custom thinking prefix is active or `llm_api_mode == 'completions'`, OR via `/v1/chat/completions` assistant prefill).
        2. OpenAI-compatible MCP tool calling + inline `[TOOL_CALL: ...]` and `[GENERATE_IMAGE: ...]` parsing.
        """
        base_url = self.llm_base_url.rstrip("/")
        prefill_used = self.get_full_thinking_prefix() if self.think else ""
        context_messages = self.prepare_messages_for_llm_context(messages)

        # Prepare OpenAI messages list
        oai_messages: list[dict[str, Any]] = []
        for idx, msg in enumerate(context_messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user" and idx == len(context_messages) - 1 and image_base64:
                oai_messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": content},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                        }
                    ]
                })
            else:
                oai_messages.append({"role": role, "content": content})

        # If the user configured a custom thinking prefix or selected 'completions' mode,
        # try raw completion with the exact adapter format first, or prefill in chat completions.
        use_raw_completion = (
            self.llm_api_mode == "completions"
            or (self.think and bool(self.custom_thinking_instructions.strip()))
        )

        if use_raw_completion and not image_base64:
            raw_res = self._call_raw_completions_endpoint(base_url, context_messages)
            if raw_res is not None:
                return raw_res

        # Build OpenAI tools specification from MCPManager
        tools_spec = self.mcp_manager.get_openai_tools_spec() if allow_tools else []

        # If thinking is enabled with custom instructions, append an assistant prefill message if supported
        messages_for_chat = copy.deepcopy(oai_messages)
        if self.think and self.custom_thinking_instructions.strip():
            messages_for_chat.append({
                "role": "assistant",
                "content": f"<think>\n{self.custom_thinking_instructions.strip()}\n"
            })

        payload: dict[str, Any] = {
            "model": self.llm_model,
            "messages": messages_for_chat,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }
        if tools_spec:
            payload["tools"] = tools_spec
            payload["tool_choice"] = "auto"

        try:
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=120
            )
            # Fallback without `tools` if the local server rejects tool definitions
            if resp.status_code >= 400 and "tools" in payload:
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                resp = requests.post(
                    f"{base_url}/v1/chat/completions",
                    json=payload,
                    timeout=120
                )

            resp.raise_for_status()
            data = resp.json()
            choice = data.get("choices", [{}])[0]
            msg_obj = choice.get("message", {})

            raw_content = msg_obj.get("content") or ""
            reasoning_content = (
                msg_obj.get("reasoning_content")
                or msg_obj.get("thinking")
                or ""
            )

            # Check for native OpenAI tool_calls
            tool_scene: Optional[str] = None
            parsed_mcp_calls: list[dict[str, Any]] = []
            tool_calls = msg_obj.get("tool_calls") or []
            for tc in tool_calls:
                fn = tc.get("function", {})
                fn_name = str(fn.get("name") or "").strip()
                if not fn_name:
                    continue
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {"scene_description": str(raw_args)} if "image" in fn_name else {"input": str(raw_args)}
                if not isinstance(args, dict):
                    args = {"input": str(args)}

                if fn_name == "generate_image":
                    tool_scene = str(args.get("scene_description") or args.get("prompt") or "")
                parsed_mcp_calls.append({"name": fn_name, "arguments": args})

            thinking, clean_content = self.split_thinking_and_content(
                raw_text=raw_content,
                reasoning_field=reasoning_content,
                prefilled_prefix=prefill_used
            )

            # Check for inline [TOOL_CALL: ...], [WEB_SEARCH: ...], <tool_call>, and Gemma 4 <|tool_call> tags
            clean_content, inline_calls = self._extract_inline_tool_calls(clean_content)
            if not inline_calls and thinking:
                _, thinking_calls = self._extract_inline_tool_calls(thinking)
                inline_calls.extend(thinking_calls)
            for ic in inline_calls:
                if ic["name"] == "generate_image" and not tool_scene:
                    tool_scene = str(ic["arguments"].get("scene_description") or ic["arguments"].get("prompt") or "")
                parsed_mcp_calls.append(ic)

            # Check for inline [GENERATE_IMAGE: ...] tag
            tag_match = re.search(r"\[GENERATE_IMAGE:\s*([^\]]+)\]", clean_content, flags=re.IGNORECASE)
            if tag_match:
                if not tool_scene:
                    tool_scene = tag_match.group(1).strip()
                clean_content = re.sub(r"\[GENERATE_IMAGE:\s*[^\]]+\]", "", clean_content, flags=re.IGNORECASE).strip()

            return {
                "success": True,
                "content": clean_content,
                "thinking": thinking,
                "tool_image_request": tool_scene,
                "mcp_tool_calls": parsed_mcp_calls,
            }

        except requests.RequestException as err:
            # Final fallback to raw completion endpoint (/v1/completions or /api/v1/generate)
            raw_fallback = self._call_raw_completions_endpoint(base_url, messages)
            if raw_fallback is not None:
                return raw_fallback
            return {
                "success": False,
                "error": f"LLM connection failed ({base_url}): {err}",
                "content": "",
                "thinking": "",
                "tool_image_request": None,
                "mcp_tool_calls": [],
            }

    def _call_raw_completions_endpoint(
        self,
        base_url: str,
        messages: list[dict[str, Any]]
    ) -> Optional[dict[str, Any]]:
        """
        Format the conversation using the active Adapter tokens and custom thinking prefix:
        <|turn>user
        What is the water formula?<turn|>
        <|turn>model
        <|channel>thought
        Act as a crazy professor
        Begin Thinking Process:
        and send to /v1/completions (or KoboldCpp /api/v1/generate).
        """
        raw_prompt = self.build_raw_prompt_from_history(messages, think=self.think)
        stop_tokens = [s for s in [self.Assistant_End.strip(), self.User_Start.strip(), "<turn|>", "<|im_end|>"] if s]
        prefill_used = self.get_full_thinking_prefix() if self.think else ""

        # Try OpenAI-compatible /v1/completions first
        try:
            resp = requests.post(
                f"{base_url}/v1/completions",
                json={
                    "model": self.llm_model,
                    "prompt": raw_prompt,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "top_p": self.top_p,
                    "stop": stop_tokens,
                },
                timeout=120
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("choices", [{}])[0].get("text", "")
                thinking, clean_content = self.split_thinking_and_content(
                    raw_text=text,
                    prefilled_prefix=prefill_used
                )
                clean_content, inline_calls = self._extract_inline_tool_calls(clean_content)
                if not inline_calls and thinking:
                    _, thinking_calls = self._extract_inline_tool_calls(thinking)
                    inline_calls.extend(thinking_calls)
                tool_scene = None
                for ic in inline_calls:
                    if ic["name"] == "generate_image" and not tool_scene:
                        tool_scene = str(ic["arguments"].get("scene_description") or ic["arguments"].get("prompt") or "")
                tag_match = re.search(r"\[GENERATE_IMAGE:\s*([^\]]+)\]", clean_content, flags=re.IGNORECASE)
                if tag_match:
                    tool_scene = tag_match.group(1).strip()
                    clean_content = re.sub(r"\[GENERATE_IMAGE:\s*[^\]]+\]", "", clean_content, flags=re.IGNORECASE).strip()

                return {
                    "success": True,
                    "content": clean_content,
                    "thinking": thinking,
                    "tool_image_request": tool_scene,
                    "mcp_tool_calls": inline_calls,
                }
        except requests.RequestException:
            pass

        # Try native KoboldCpp /api/v1/generate
        try:
            resp = requests.post(
                f"{base_url}/api/v1/generate",
                json={
                    "prompt": raw_prompt,
                    "temperature": self.temperature,
                    "max_length": self.max_tokens,
                    "top_p": self.top_p,
                    "stop_sequence": stop_tokens,
                },
                timeout=120
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("results", [{}])[0].get("text", "")
                thinking, clean_content = self.split_thinking_and_content(
                    raw_text=text,
                    prefilled_prefix=prefill_used
                )
                clean_content, inline_calls = self._extract_inline_tool_calls(clean_content)
                if not inline_calls and thinking:
                    _, thinking_calls = self._extract_inline_tool_calls(thinking)
                    inline_calls.extend(thinking_calls)
                tool_scene = None
                for ic in inline_calls:
                    if ic["name"] == "generate_image" and not tool_scene:
                        tool_scene = str(ic["arguments"].get("scene_description") or ic["arguments"].get("prompt") or "")
                tag_match = re.search(r"\[GENERATE_IMAGE:\s*([^\]]+)\]", clean_content, flags=re.IGNORECASE)
                if tag_match:
                    tool_scene = tag_match.group(1).strip()
                    clean_content = re.sub(r"\[GENERATE_IMAGE:\s*[^\]]+\]", "", clean_content, flags=re.IGNORECASE).strip()

                return {
                    "success": True,
                    "content": clean_content,
                    "thinking": thinking,
                    "tool_image_request": tool_scene,
                    "mcp_tool_calls": inline_calls,
                }
        except requests.RequestException:
            pass

        return None

    def _generate_assistant_turn_with_tools(
        self,
        messages: list[dict[str, Any]],
        user_message_for_intent: str = "",
        image_base64: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Query the local LLM, execute any invoked MCP tools (Internal or External),
        re-query the LLM with tool results if information-returning tools were invoked,
        and build the final assistant message dictionary.
        """
        llm_result = self.query_local_llm(messages, image_base64=image_base64)

        if not llm_result.get("success"):
            error_msg = llm_result.get("error", "Unknown LLM error.")
            return {
                "role": "assistant",
                "content": f"[LLM Offline / Error] {error_msg}",
                "thinking": "",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "error": True,
            }

        reply_content = llm_result.get("content", "").strip()
        thinking_content = llm_result.get("thinking", "").strip()
        tool_image_request = llm_result.get("tool_image_request")
        mcp_tool_calls = list(llm_result.get("mcp_tool_calls") or [])

        executed_tool_logs: list[dict[str, Any]] = []
        non_image_tool_outputs: list[str] = []

        generated_image_url = None
        generated_image_prompt = None
        generated_image_error = None

        # Execute non-image MCP tool calls first (e.g., web_search, math_calculate, external MCP tools)
        for tc in mcp_tool_calls:
            t_name = tc.get("name", "")
            t_args = tc.get("arguments", {})
            if t_name == "generate_image":
                if not tool_image_request:
                    tool_image_request = str(t_args.get("scene_description") or t_args.get("prompt") or user_message_for_intent)
                continue

            exec_res = self.mcp_manager.call_tool(
                tool_name=t_name,
                arguments=t_args,
                context={"messages": messages},
            )
            out_text = str(exec_res.get("text") or "")
            executed_tool_logs.append({
                "name": t_name,
                "server": exec_res.get("server", "MCP"),
                "arguments": t_args,
                "output": out_text,
                "success": bool(exec_res.get("success", True)),
            })
            non_image_tool_outputs.append(f"[Tool '{t_name}' Output]:\n{out_text}")

        # If information-returning tools were called, feed their results back to the LLM for the final reply
        if non_image_tool_outputs:
            followup_messages = list(messages)
            tool_block = "\n\n".join(non_image_tool_outputs)
            followup_messages.append({
                "role": "user",
                "content": (
                    f"MCP Tool Execution Results:\n{tool_block}\n\n"
                    "Use the tool results above to answer the user."
                ),
            })
            second_llm = self.query_local_llm(followup_messages, allow_tools=False)
            if second_llm.get("success"):
                second_reply = second_llm.get("content", "").strip()
                second_think = second_llm.get("thinking", "").strip()
                if second_reply:
                    reply_content = second_reply
                if second_think:
                    thinking_content = f"{thinking_content}\n\n--- After Tool Execution ---\n{second_think}".strip()
                if not tool_image_request and second_llm.get("tool_image_request"):
                    tool_image_request = second_llm.get("tool_image_request")

        # Fallback heuristic if auto-image tool is enabled and user explicitly asked for a picture
        img_tool_enabled = (
            self.enable_auto_image_tool
            and self.mcp_manager.internal_config.get("enabled", True)
            and self.mcp_manager.internal_config.get("enable_image_generation", True)
        )
        if not tool_image_request and img_tool_enabled and user_message_for_intent:
            detected_scene = self._detect_user_image_intent(user_message_for_intent)
            if detected_scene:
                tool_image_request = detected_scene

        if tool_image_request and img_tool_enabled:
            img_exec = self.mcp_manager.call_tool(
                tool_name="generate_image",
                arguments={"scene_description": tool_image_request, "shot_type": "custom"},
                context={"messages": messages},
            )
            executed_tool_logs.append({
                "name": "generate_image",
                "server": "Internal MCP Server",
                "arguments": {"scene_description": tool_image_request},
                "output": str(img_exec.get("text") or ""),
                "success": bool(img_exec.get("success", False)),
            })
            if img_exec.get("success") and img_exec.get("image_url"):
                generated_image_url = img_exec["image_url"]
                generated_image_prompt = img_exec.get("prompt", "")
                if not reply_content:
                    reply_content = "Here is a picture for you!"
            else:
                generated_image_error = img_exec.get("error")

        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": reply_content or "...",
            "thinking": thinking_content,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        if executed_tool_logs:
            assistant_entry["tool_calls"] = executed_tool_logs
        if generated_image_url:
            assistant_entry["generated_image"] = generated_image_url
            assistant_entry["generated_images"] = [generated_image_url]
            assistant_entry["image_prompt"] = generated_image_prompt
        if generated_image_error:
            assistant_entry["image_error"] = generated_image_error

        return assistant_entry

    def send_chat_message(
        self,
        chat_id: int,
        user_message: str,
        user_name: str = "User",
        user_description: str = "",
        attached_image_path: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Append user message to the chat session, query the local LLM, execute any MCP tool calls
        (including ComfyUI image generation, web search, math, or external MCP tools), persist the updated history,
        and return the assistant message dict.
        """
        with self._lock:
            session = self.load_chat_session(chat_id)
            if not session:
                raise ValueError(f"Chat session {chat_id} not found.")


            messages = list(session.get("messages", []))
            # Keep system message up to date with latest user/tool instructions
            sys_prompt = self.build_system_prompt(user_name, user_description)
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] = sys_prompt
            else:
                messages.insert(0, {"role": "system", "content": sys_prompt})

            image_b64 = None
            user_image_url = None
            if attached_image_path and os.path.isfile(attached_image_path):
                image_b64 = self.encode_image_base64(attached_image_path)
                user_image_url = f"/api/images/{Path(attached_image_path).name}"

            now_iso = datetime.now().isoformat(timespec="seconds")
            user_entry: dict[str, Any] = {
                "role": "user",
                "content": user_message,
                "timestamp": now_iso,
            }
            if user_image_url:
                user_entry["attached_image"] = user_image_url

            messages.append(user_entry)

            # Update chat title from first user message if still default
            title = session.get("Title", "")
            if title == "New Chat" and user_message.strip():
                short = user_message.strip()[:36]
                title = short

            # Persist the user message immediately so concurrent GET /api/chats/{chat_id} sees it while LLM is generating
            self.save_chat_session(chat_id, messages, title=title)

        assistant_entry = self._generate_assistant_turn_with_tools(
            messages=messages,
            user_message_for_intent=user_message,
            image_base64=image_b64,
        )

        with self._lock:
            latest_session = self.load_chat_session(chat_id)
            if latest_session:
                latest_messages = list(latest_session.get("messages", []))
                latest_messages.append(assistant_entry)
                self.save_chat_session(chat_id, latest_messages, title=title)
            else:
                messages.append(assistant_entry)
                self.save_chat_session(chat_id, messages, title=title)

        return {
            "chat_id": chat_id,
            "title": title,
            "user_message": user_entry,
            "assistant_message": assistant_entry,
        }

    def edit_chat_message(
        self,
        chat_id: int,
        message_index: int,
        new_content: str,
        regenerate: bool = False,
        user_name: str = "User",
        user_description: str = ""
    ) -> dict[str, Any]:
        """
        Edit a user or assistant message at `message_index`.
        If `regenerate` is False, updates the message in-place and saves.
        If `regenerate` is True:
          - For a `user` message: truncates subsequent messages and generates a new assistant reply.
          - For an `assistant` message: delegates to `regenerate_assistant_message`.
        """
        session = self.load_chat_session(chat_id)
        if not session:
            raise ValueError(f"Chat session {chat_id} not found.")


        messages = session.get("messages", [])
        if message_index < 0 or message_index >= len(messages):
            raise ValueError(f"Message index {message_index} out of range.")

        target_msg = messages[message_index]
        target_role = target_msg.get("role")
        if target_role not in ("user", "assistant"):
            raise ValueError("Only user or assistant messages can be edited.")

        now_iso = datetime.now().isoformat(timespec="seconds")
        previous_title = target_msg.get("content", "").strip()[:36]
        target_msg["content"] = new_content
        target_msg["edited"] = True
        target_msg["edited_at"] = now_iso

        # Update chat title if editing the first user message
        title = session.get("Title", "")
        user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        if (target_role == "user" and user_indices and user_indices[0] == message_index
                and title in ("New Chat", previous_title) and new_content.strip()):
            short = new_content.strip()[:36]
            title = short

        if not regenerate:
            self.save_chat_session(chat_id, messages, title=title)
            return {
                "chat_id": chat_id,
                "title": title,
                "regenerated": False,
                "messages": messages,
            }

        if target_role == "assistant":
            self.save_chat_session(chat_id, messages, title=title)
            return self.regenerate_assistant_message(
                chat_id=chat_id,
                message_index=message_index,
                user_name=user_name,
                user_description=user_description,
            )

        # Truncate any messages after the edited user message
        messages = messages[: message_index + 1]

        # Refresh system message at index 0
        sys_prompt = self.build_system_prompt(user_name, user_description)
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = sys_prompt
        else:
            messages.insert(0, {"role": "system", "content": sys_prompt})

        # Re-encode attached image on the edited user message if present
        image_b64 = None
        attached_url = target_msg.get("attached_image", "")
        if attached_url:
            img_filename = Path(attached_url).name
            candidate_path = self.generated_images_dir / img_filename
            if candidate_path.is_file():
                image_b64 = self.encode_image_base64(candidate_path.as_posix())

        assistant_entry = self._generate_assistant_turn_with_tools(
            messages=messages,
            user_message_for_intent=new_content,
            image_base64=image_b64,
        )

        messages.append(assistant_entry)
        self.save_chat_session(chat_id, messages, title=title)

        return {
            "chat_id": chat_id,
            "title": title,
            "regenerated": True,
            "messages": messages,
            "user_message": target_msg,
            "assistant_message": assistant_entry,
        }

    def regenerate_assistant_message(
        self,
        chat_id: int,
        message_index: int,
        user_name: str = "User",
        user_description: str = ""
    ) -> dict[str, Any]:
        """
        Regenerate an assistant message at `message_index`:
        1. Truncates the target assistant message and any subsequent messages.
        2. Queries the LLM using the conversation history up to `message_index - 1`.
        4. Appends the new assistant message and saves the chat session.
        """
        session = self.load_chat_session(chat_id)
        if not session:
            raise ValueError(f"Chat session {chat_id} not found.")


        messages = list(session.get("messages", []))
        if message_index < 0 or message_index >= len(messages):
            raise ValueError(f"Message index {message_index} out of range.")

        target_msg = messages[message_index]
        if target_msg.get("role") != "assistant":
            raise ValueError("Target message is not an assistant message.")

        title = session.get("Title", "")
        # Keep messages strictly before this assistant message (truncating target and subsequent turns)
        prior_messages = messages[:message_index]

        # Refresh system message at index 0
        sys_prompt = self.build_system_prompt(user_name, user_description)
        if prior_messages and prior_messages[0].get("role") == "system":
            prior_messages[0]["content"] = sys_prompt
        else:
            prior_messages.insert(0, {"role": "system", "content": sys_prompt})

        # Find the last user message in prior_messages (if any)
        last_user_msg: Optional[dict[str, Any]] = None
        for m in reversed(prior_messages):
            if m.get("role") == "user":
                last_user_msg = m
                break

        image_b64 = None
        user_intent_text = ""
        llm_input_messages = list(prior_messages)

        if last_user_msg is not None:
            user_intent_text = str(last_user_msg.get("content") or "")
            attached_url = last_user_msg.get("attached_image", "")
            if attached_url:
                img_filename = Path(attached_url).name
                candidate_path = self.generated_images_dir / img_filename
                if candidate_path.is_file():
                    image_b64 = self.encode_image_base64(candidate_path.as_posix())
        else:
            raise ValueError("No preceding user message to regenerate from.")

        assistant_entry = self._generate_assistant_turn_with_tools(
            messages=llm_input_messages,
            user_message_for_intent=user_intent_text,
            image_base64=image_b64,
        )

        prior_messages.append(assistant_entry)
        self.save_chat_session(chat_id, prior_messages, title=title)

        return {
            "chat_id": chat_id,
            "title": title,
            "regenerated": True,
            "messages": prior_messages,
            "assistant_message": assistant_entry,
        }

    def generate_manual_chat_image(
        self,
        chat_id: int,
        mode: str = "context",
        custom_prompt: str = ""
    ) -> dict[str, Any]:
        """
        Illustrate the conversation or a custom request
        and append the generated image message into the active chat history.
        """
        session = self.load_chat_session(chat_id)
        if not session:
            raise ValueError(f"Chat session {chat_id} not found.")


        messages = session.get("messages", [])
        img_prompt = self.build_image_prompt(
            mode=mode,
            scene_description=custom_prompt,
            recent_messages=messages
        )

        comfy_res = self.generate_image_comfyui(positive_prompt=img_prompt)
        if not comfy_res.get("success"):
            return comfy_res

        caption = "*Current Scene*" if mode == "context" else "*Generated Image*"

        img_msg = {
            "role": "assistant",
            "content": caption,
            "thinking": "",
            "generated_image": comfy_res["image_url"],
            "generated_images": [comfy_res["image_url"]],
            "image_prompt": img_prompt,
            "is_manual_image": True,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        with self._lock:
            latest_session = self.load_chat_session(chat_id)
            if latest_session:
                latest_messages = list(latest_session.get("messages", []))
                latest_messages.append(img_msg)
                self.save_chat_session(chat_id, latest_messages)
                msg_idx = len(latest_messages) - 1
            else:
                messages.append(img_msg)
                self.save_chat_session(chat_id, messages)
                msg_idx = len(messages) - 1

        return {
            "success": True,
            "message": img_msg,
            "image_url": comfy_res["image_url"],
            "prompt": img_prompt,
            "message_index": msg_idx,
        }

    def regenerate_message_image_same_prompt(
        self,
        chat_id: int,
        message_index: int,
        prompt: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Generate another image in ComfyUI using the exact same prompt (without querying the LLM)
        and append it to the specified message's `generated_images` slideshow list.
        """
        session = self.load_chat_session(chat_id)
        if not session:
            raise ValueError(f"Chat session {chat_id} not found.")

        messages = session.get("messages", [])
        if message_index < 0 or message_index >= len(messages):
            raise ValueError(f"Message index {message_index} out of range.")

        target_msg = messages[message_index]
        positive_prompt = (prompt or target_msg.get("image_prompt") or "").strip()
        if not positive_prompt:
            raise ValueError("No saved prompt for this image.")

        comfy_res = self.generate_image_comfyui(positive_prompt=positive_prompt)
        if not comfy_res.get("success"):
            return comfy_res

        new_url = comfy_res["image_url"]
        with self._lock:
            latest_session = self.load_chat_session(chat_id)
            if latest_session:
                messages = list(latest_session.get("messages", []))
            if 0 <= message_index < len(messages):
                target_msg = messages[message_index]
            existing_list = target_msg.get("generated_images")
            if not isinstance(existing_list, list):
                existing_list = []
                if target_msg.get("generated_image"):
                    existing_list.append(target_msg["generated_image"])

            existing_list.append(new_url)
            target_msg["generated_images"] = existing_list
            target_msg["generated_image"] = new_url
            target_msg["image_prompt"] = positive_prompt

            self.save_chat_session(chat_id, messages)
        return {
            "success": True,
            "image_url": new_url,
            "generated_images": existing_list,
            "prompt": positive_prompt,
            "message_index": message_index,
        }

    def check_services_status(self) -> dict[str, Any]:
        """Check connectivity to the local LLM server and ComfyUI server."""
        llm_ok = False
        llm_models: list[str] = []
        base_llm = self.llm_base_url.rstrip("/")

        for endpoint in ("/v1/models", "/api/v1/model"):
            try:
                r = requests.get(f"{base_llm}{endpoint}", timeout=3)
                if r.status_code == 200:
                    llm_ok = True
                    data = r.json()
                    if isinstance(data.get("data"), list):
                        llm_models = [m.get("id", "") for m in data["data"] if m.get("id")]
                    elif data.get("result"):
                        llm_models = [str(data["result"])]
                    break
            except requests.RequestException:
                pass

        comfy_ok = False
        base_comfy = self.comfy_base_url.rstrip("/")
        try:
            r = requests.get(f"{base_comfy}/system_stats", timeout=3)
            comfy_ok = r.status_code == 200
        except requests.RequestException:
            pass

        mcp_summary = self.mcp_manager.get_status_summary()
        return {
            "llm_online": llm_ok,
            "llm_url": self.llm_base_url,
            "llm_models": llm_models,
            "comfy_online": comfy_ok,
            "comfy_url": self.comfy_base_url,
            "mcp_online": bool(mcp_summary["internal"]["enabled"]) or any(
                s.get("enabled") and s.get("online") for s in mcp_summary.get("external_servers", [])
            ),
            "mcp_tools_count": mcp_summary.get("total_enabled_tools", 0),
        }
