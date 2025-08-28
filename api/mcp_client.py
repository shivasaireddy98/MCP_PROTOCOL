import asyncio
import json
import os
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

class MCPClient:
    def __init__(self):
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.llm = OpenAI()
        self.tools: List[Dict[str, Any]] = []
        self.messages: List[Dict[str, Any]] = []

    async def connect_to_server(self, server_script_path: str) -> bool:
        """Connect to MCP server"""
        try:
            if not os.path.exists(server_script_path):
                raise FileNotFoundError(f"Server script not found: {server_script_path}")
            
            server_params = StdioServerParameters(
                command="python",
                args=[server_script_path],
                env=None,
            )

            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            self.stdio, self.write = stdio_transport
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(self.stdio, self.write)
            )
            
            await asyncio.wait_for(self.session.initialize(), timeout=30.0)

            # Get tools
            mcp_tools = await self.get_mcp_tools()
            self.tools = [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema or {"type": "object", "properties": {}},
                }
                for tool in mcp_tools
            ]

            return True

        except Exception as e:
            print(f"Error connecting to MCP server: {e}")
            try:
                await self.cleanup()
            except:
                pass
            raise

    async def get_mcp_tools(self):
        """Get available tools from MCP server"""
        if self.session is None:
            raise RuntimeError("MCP session not initialized")
        
        response = await self.session.list_tools()
        return response.tools

    def _openai_tools(self) -> List[Dict[str, Any]]:
        """Convert MCP tools to OpenAI format"""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            for t in self.tools
        ]

    async def call_llm(self):
        """Call OpenAI LLM"""
        def _do_call():
            return self.llm.chat.completions.create(
                model="gpt-4o-mini",
                max_tokens=1500,
                messages=self.messages,
                tools=self._openai_tools() if self.tools else None,
                tool_choice="auto" if self.tools else None,
            )

        return await asyncio.to_thread(_do_call)

    async def process_query(self, query: str) -> List[Dict[str, Any]]:
        """Process a query with tool calling"""
        self.messages = [{"role": "user", "content": query}]

        max_iterations = 5
        for iteration in range(max_iterations):
            resp = await self.call_llm()
            choice = resp.choices[0].message

            # Convert to dict
            choice_dict = choice.model_dump() if hasattr(choice, 'model_dump') else choice.dict()
            content = choice_dict.get("content") or ""
            tool_calls = choice_dict.get("tool_calls") or []

            # Add assistant message
            assistant_msg = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls

            self.messages.append(assistant_msg)

            if not tool_calls:
                break

            # Execute tools
            for tc in tool_calls:
                tc_dict = tc if isinstance(tc, dict) else tc.model_dump()
                tc_id = tc_dict.get("id")
                fn = tc_dict.get("function", {})
                tool_name = fn.get("name")
                raw_args = fn.get("arguments", "{}")

                try:
                    tool_args = json.loads(raw_args) if raw_args else {}
                    result = await self.session.call_tool(tool_name, tool_args)
                    
                    tool_result = getattr(result, "content", result)
                    if not isinstance(tool_result, str):
                        tool_result = json.dumps(tool_result, default=str)

                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tool_name,
                        "content": tool_result,
                    })

                except Exception as e:
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tool_name,
                        "content": f"Error: {str(e)}",
                    })

        return self.messages

    async def cleanup(self):
        """Clean up resources"""
        try:
            await self.exit_stack.aclose()
        except Exception as e:
            print(f"Cleanup error: {e}")