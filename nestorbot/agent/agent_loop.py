"""Agent loop: the core processing engine."""

import asyncio
import json
from pathlib import Path
from typing import Any

from loguru import logger

from nestorbot.msgbus.events import InBoundMessage, OutBoundMessage
from nestorbot.msgbus.queue import MessageBus
from nestorbot.providers.base import LLMProvider
from nestorbot.agent.context import ContextBuilder
from nestorbot.agent.tools.registry import ToolRegistry
from nestorbot.agent.tools.fs_tools import (
    ReadFileTool,
    WriteFileTool,
    EditFileTool,
    ListDirTool,
)
from nestorbot.session.manager import SessionManager
from nestorbot.xmemory.graph_store import GraphStore
from nestorbot.xmemory.manager import xMemoryManager
from nestorbot.xmemory.retriever import xMemoryRetriever


class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Receives messages from the bus
    2. Builds context with history, memory, skills
    3. Calls the LLM
    4. Executes tool calls
    5. Sends responses back
    """

    def __init__(
        self,
        bus: MessageBus,
        provider: LLMProvider,
        workspace: Path,
        model: str | None = None,
        max_iterations: int = 20,
        brave_api_key: str | None = None,
        exec_config: Any | None = None,
        restrict_to_workspace: bool = False,
        use_memory: bool = True,
    ):
        self.bus = bus
        self.provider = provider
        self.workspace = workspace
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.brave_api_key = brave_api_key
        self.exec_config = exec_config
        self.restrict_to_workspace = restrict_to_workspace
        self.use_memory = use_memory

        self.context = ContextBuilder(workspace)
        self.sessions = SessionManager(workspace)
        self.tools = ToolRegistry()

        # xMemory initialization
        self.xmem_store = None
        self.xmem_manager = None
        self.xmem_retriever = None

        if self.use_memory:
            try:
                self.xmem_store = GraphStore()  # Uses default config
                self.xmem_store.initialize_schema()
                self.xmem_manager = xMemoryManager(self.xmem_store, self.provider)
                self.xmem_retriever = xMemoryRetriever(self.xmem_store, self.provider)
            except Exception as e:
                logger.error(f"Failed to initialize xMemory: {e}")

        self._running = False
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the default set of tools."""
        # File tools (restrict to workspace if configured)
        allowed_dir = self.workspace if self.restrict_to_workspace else None
        self.tools.register(ReadFileTool(allowed_dir=allowed_dir))
        self.tools.register(WriteFileTool(allowed_dir=allowed_dir))
        self.tools.register(EditFileTool(allowed_dir=allowed_dir))
        self.tools.register(ListDirTool(allowed_dir=allowed_dir))

        # Shell tool
        # self.tools.register(
        #     ExecTool(
        #         working_dir=str(self.workspace),
        #         timeout=self.exec_config.timeout,
        #         restrict_to_workspace=self.restrict_to_workspace,
        #     )
        # )

        # # Web tools
        # self.tools.register(WebSearchTool(api_key=self.brave_api_key))
        # self.tools.register(WebFetchTool())

        # # Message tool
        # message_tool = MessageTool(send_callback=self.bus.publish_outbound)
        # self.tools.register(message_tool)

        # # Spawn tool (for subagents)
        # spawn_tool = SpawnTool(manager=self.subagents)
        # self.tools.register(spawn_tool)

        # # Cron tool (for scheduling)
        # if self.cron_service:
        #     self.tools.register(CronTool(self.cron_service))

    def _truncate_messages_preview(
        self, messages: list[dict], max_len: int = 200
    ) -> str:
        """Generate a truncated preview of messages for logging."""
        # Only show the last user message for brevity
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    # Handle multimodal content
                    text_parts = [
                        p.get("text", "") for p in content if p.get("type") == "text"
                    ]
                    content = " ".join(text_parts)
                if len(content) > max_len:
                    return content[:max_len] + "..."
                return content
        return f"[{len(messages)} messages]"

    def _save_iteration_debug(
        self,
        debug_dir: Path,
        iteration: int,
        messages: list[dict],
        response: Any,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Save full input/output of an iteration to a debug file."""
        try:
            file_path = debug_dir / f"round{iteration}.txt"

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"{'='*60}\n")
                f.write(f"ROUND {iteration}\n")
                f.write(
                    f"Tokens: prompt={prompt_tokens}, completion={completion_tokens}, total={prompt_tokens + completion_tokens}\n"
                )
                f.write(f"{'='*60}\n\n")

                # Write input messages
                f.write("--- INPUT MESSAGES ---\n\n")
                for i, msg in enumerate(messages):
                    role = msg.get("role", "unknown")
                    f.write(f"[{i}] Role: {role}\n")

                    content = msg.get("content")
                    if content:
                        if isinstance(content, list):
                            # Multimodal content
                            for part in content:
                                if part.get("type") == "text":
                                    f.write(f"Content (text): {part.get('text', '')}\n")
                                else:
                                    f.write(
                                        f"Content ({part.get('type')}): [binary data]\n"
                                    )
                        else:
                            f.write(f"Content: {content}\n")

                    # Tool calls in message
                    if msg.get("tool_calls"):
                        f.write(
                            f"Tool Calls: {json.dumps(msg['tool_calls'], ensure_ascii=False, indent=2)}\n"
                        )

                    # Tool result
                    if msg.get("tool_call_id"):
                        f.write(f"Tool Call ID: {msg['tool_call_id']}\n")
                        f.write(f"Tool Name: {msg.get('name', 'unknown')}\n")

                    f.write("\n")

                # Write output
                f.write("--- OUTPUT ---\n\n")
                f.write(f"Content: {response.content or '(none)'}\n\n")

                if response.has_tool_calls:
                    f.write("Tool Calls:\n")
                    for tc in response.tool_calls:
                        f.write(
                            f"  - {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})\n"
                        )

                f.write(f"\nFinish Reason: {response.finish_reason}\n")

        except Exception as e:
            logger.warning(f"Failed to save debug file: {e}")

    async def run(self) -> None:
        """Run the agent loop, processing messages from the bus."""
        self._running = True
        logger.info("Agent loop started")

        while self._running:
            try:
                # Wait for next message
                msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)

                # Process it
                try:
                    response = await self._process_message(msg)
                    if response:
                        await self.bus.publish_outbound(response)
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
                    # Send error response
                    await self.bus.publish_outbound(
                        OutBoundMessage(
                            channel=msg.channel,
                            chat_id=msg.chat_id,
                            content=f"Sorry, I encountered an error: {str(e)}",
                        )
                    )
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        """Stop the agent loop."""
        self._running = False
        logger.info("Agent loop stopping")

    async def _process_message(self, msg: InBoundMessage) -> OutBoundMessage | None:
        """
        Process a single inbound message.

        Args:
            msg: The inbound message to process.

        Returns:
            The response message, or None if no response needed.
        """
        # Handle system messages (subagent announces)
        # The chat_id contains the original "channel:chat_id" to route back to
        # if msg.channel == "system":
        #     return await self._process_system_message(msg)

        preview = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
        logger.info(f"Processing message from {msg.channel}:{msg.sender_id}: {preview}")

        # Get or create session
        session = self.sessions.get_or_create(msg.session_key)

        # TODO: 当实现更多工具后，可以在这里更新工具上下文
        # message_tool = self.tools.get("message")
        # if message_tool:
        #     message_tool.set_context(msg.channel, msg.chat_id)

        # spawn_tool = self.tools.get("spawn")
        # if isinstance(spawn_tool, SpawnTool):
        #     spawn_tool.set_context(msg.channel, msg.chat_id)

        # cron_tool = self.tools.get("cron")
        # if isinstance(cron_tool, CronTool):
        #     cron_tool.set_context(msg.channel, msg.chat_id)

        # xMemory Retrieval
        memory_context = ""
        if self.xmem_retriever:
            try:
                memory_context = await self.xmem_retriever.retrieve(msg.content)
            except Exception as e:
                logger.error(f"xMemory retrieval failed: {e}")

        # Build initial messages (use get_history for LLM-formatted messages)
        messages = self.context.build_messages(
            history=session.get_history(),
            current_message=msg.content,
            media=msg.media if msg.media else None,
            channel=msg.channel,
            chat_id=msg.chat_id,
            memory_context=memory_context,
            use_xmemory=bool(self.xmem_retriever),
        )

        # Agent loop
        iteration = 0
        final_content = None
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # Create debug directory for this session
        from datetime import datetime

        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_dir = self.workspace / "debug" / session_ts
        debug_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Debug logs will be saved to: {debug_dir}")

        while iteration < self.max_iterations:
            iteration += 1

            # Log input (truncated)
            input_preview = self._truncate_messages_preview(messages)
            logger.debug(f"[LLM #{iteration}] Input: {input_preview}")

            # Call LLM
            response = await self.provider.chat(
                messages=messages, tools=self.tools.get_definitions(), model=self.model
            )

            # Log token usage
            usage = response.usage
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens

            # Save full input/output to debug file
            self._save_iteration_debug(
                debug_dir,
                iteration,
                messages,
                response,
                prompt_tokens,
                completion_tokens,
            )

            # Log output (truncated)
            output_preview = (response.content or "")[:150]
            if len(response.content or "") > 150:
                output_preview += "..."
            tool_info = (
                f", tools: {len(response.tool_calls)}"
                if response.has_tool_calls
                else ""
            )
            logger.info(
                f"[LLM #Round{iteration}] tokens: {prompt_tokens}+{completion_tokens}={prompt_tokens + completion_tokens}{tool_info}"
            )
            if output_preview:
                logger.debug(f"[LLM #Round{iteration}] Output: {output_preview}")

            # Handle tool calls
            if response.has_tool_calls:
                # Add assistant message with tool calls
                tool_call_dicts = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(
                                tc.arguments
                            ),  # Must be JSON string
                        },
                    }
                    for tc in response.tool_calls
                ]
                messages = self.context.add_assistant_message(
                    messages, response.content, tool_call_dicts
                )

                # Execute tools
                for tool_call in response.tool_calls:
                    args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
                    logger.info(f"Tool call: {tool_call.name}({args_str[:200]})")
                    result = await self.tools.execute(
                        tool_call.name, tool_call.arguments
                    )
                    messages = self.context.add_tool_result(
                        messages, tool_call.id, tool_call.name, result
                    )
            else:
                # No tool calls, we're done
                final_content = response.content
                break

        # Log total token usage for this message
        logger.info(
            f"[Session] Total tokens: prompt={total_prompt_tokens}, completion={total_completion_tokens}, "
            f"sum={total_prompt_tokens + total_completion_tokens}, iterations={iteration}"
        )

        if final_content is None:
            final_content = "I've completed processing but have no response to give."

        # Log response preview
        preview = (
            final_content[:120] + "..." if len(final_content) > 120 else final_content
        )
        logger.info(f"Response to {msg.channel}:{msg.sender_id}: {preview}")

        # Save to session
        session.add_message("user", msg.content)
        time = session.add_message("assistant", final_content)
        self.sessions.save(session)

        # xMemory Addition (Background Task)
        if self.xmem_manager and final_content:
            try:
                # Capture interaction
                latest_interaction = [
                    {
                        "role": "user",
                        "content": msg.content,
                        "timestamp": time,
                    },
                    {"role": "assistant", "content": final_content, "timestamp": time},
                ]
                # Fire and forget
                asyncio.create_task(self.xmem_manager.add_memory(latest_interaction))
            except Exception as e:
                logger.error(f"xMemory addition failed: {e}")

        return OutBoundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content=final_content
        )

    # async def _process_system_message(
    #     self, msg: InBoundMessage
    # ) -> OutBoundMessage | None:
    #     """
    #     Process a system message (e.g., subagent announce).
    #
    #     The chat_id field contains "original_channel:original_chat_id" to route
    #     the response back to the correct destination.
    #     """
    #     logger.info(f"Processing system message from {msg.sender_id}")
    #
    #     # Parse origin from chat_id (format: "channel:chat_id")
    #     if ":" in msg.chat_id:
    #         parts = msg.chat_id.split(":", 1)
    #         origin_channel = parts[0]
    #         origin_chat_id = parts[1]
    #     else:
    #         # Fallback
    #         origin_channel = "cli"
    #         origin_chat_id = msg.chat_id
    #
    #     # Use the origin session for context
    #     session_key = f"{origin_channel}:{origin_chat_id}"
    #     session = self.sessions.get_or_create(session_key)
    #
    #     # Update tool contexts
    #     message_tool = self.tools.get("message")
    #     if isinstance(message_tool, MessageTool):
    #         message_tool.set_context(origin_channel, origin_chat_id)
    #
    #     spawn_tool = self.tools.get("spawn")
    #     if isinstance(spawn_tool, SpawnTool):
    #         spawn_tool.set_context(origin_channel, origin_chat_id)
    #
    #     cron_tool = self.tools.get("cron")
    #     if isinstance(cron_tool, CronTool):
    #         cron_tool.set_context(origin_channel, origin_chat_id)
    #
    #     # Build messages with the announce content
    #     messages = self.context.build_messages(
    #         history=session.get_history(),
    #         current_message=msg.content,
    #         channel=origin_channel,
    #         chat_id=origin_chat_id,
    #     )
    #
    #     # Agent loop (limited for announce handling)
    #     iteration = 0
    #     final_content = None
    #
    #     while iteration < self.max_iterations:
    #         iteration += 1
    #
    #         response = await self.provider.chat(
    #             messages=messages, tools=self.tools.get_definitions(), model=self.model
    #         )
    #
    #         if response.has_tool_calls:
    #             tool_call_dicts = [
    #                 {
    #                     "id": tc.id,
    #                     "type": "function",
    #                     "function": {
    #                         "name": tc.name,
    #                         "arguments": json.dumps(tc.arguments),
    #                     },
    #                 }
    #                 for tc in response.tool_calls
    #             ]
    #             messages = self.context.add_assistant_message(
    #                 messages, response.content, tool_call_dicts
    #             )
    #
    #             for tool_call in response.tool_calls:
    #                 args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
    #                 logger.info(f"Tool call: {tool_call.name}({args_str[:200]})")
    #                 result = await self.tools.execute(
    #                     tool_call.name, tool_call.arguments
    #                 )
    #                 messages = self.context.add_tool_result(
    #                     messages, tool_call.id, tool_call.name, result
    #                 )
    #         else:
    #             final_content = response.content
    #             break
    #
    #     if final_content is None:
    #         final_content = "Background task completed."
    #
    #     # Save to session (mark as system message in history)
    #     session.add_message("user", f"[System: {msg.sender_id}] {msg.content}")
    #     session.add_message("assistant", final_content)
    #     self.sessions.save(session)
    #
    #     return OutBoundMessage(
    #         channel=origin_channel, chat_id=origin_chat_id, content=final_content
    #     )
    #
    async def process_direct(
        self,
        content: str,
        session_id: str = "default",
        channel: str = "cli",
    ) -> str:
        """
        Process a message directly (for CLI or cron usage).

        Args:
            content: The message content.
            session_id: Session identifier (used as chat_id).
            channel: Source channel (for context).

        Returns:
            The agent's response.
        """
        msg = InBoundMessage(
            channel=channel,
            sender_id="user",
            chat_id=session_id,
            content=content,
        )

        response = await self._process_message(msg)
        return response.content if response else ""
    #
    #
