from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any, Dict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

from mcp_client import MCPClient  # ← OpenAI-based client

load_dotenv()


class Settings(BaseSettings):
    # Update this path to point to your actual main.py location
    server_script_path: str = Field(
        default="./main.py",
        description="Path to the MCP server script"
    )

    class Config:
        env_prefix = ""  # Allow environment variables without prefix
        case_sensitive = False


settings = Settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan manager for startup and shutdown."""
    client = None
    client_lock = asyncio.Lock()  # serialize access to shared client state
    
    try:
        # Startup
        print(f"[lifespan] Starting MCP client with server: {settings.server_script_path}")
        
        # Validate that the server script exists
        if not os.path.exists(settings.server_script_path):
            raise FileNotFoundError(f"MCP server script not found: {settings.server_script_path}")
        
        # Validate environment variables
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY environment variable is required")
        if not os.getenv("SERPER_API_KEY"):
            raise RuntimeError("SERPER_API_KEY environment variable is required")
        
        client = MCPClient()
        connected = await client.connect_to_server(settings.server_script_path)
        if not connected:
            raise RuntimeError("Failed to connect to MCP server")
            
        app.state.client = client
        app.state.client_lock = client_lock
        print("[lifespan] MCP client started successfully")
        
        yield
        
    except Exception as e:
        print(f"[lifespan] Startup error: {e}")
        # Clean up on startup failure
        if client:
            try:
                await client.cleanup()
            except Exception as cleanup_error:
                print(f"[lifespan] Cleanup after startup error failed: {cleanup_error}")
        raise
        
    finally:
        # Shutdown
        print("[lifespan] Shutting down MCP client...")
        if client:
            try:
                await client.cleanup()
                print("[lifespan] MCP client shutdown complete")
            except Exception as e:
                print(f"[lifespan] Cleanup error during shutdown: {e}")


app = FastAPI(
    title="MCP Client API",
    description="FastAPI wrapper for MCP (Model Context Protocol) client",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware - configure appropriately for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update for production - specify actual origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)


# -------- Request/response models --------
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The query to process")


class Message(BaseModel):
    role: str
    content: Any
    tool_calls: Any = None
    tool_call_id: str = None
    name: str = None


class ToolCall(BaseModel):
    name: str
    args: Dict[str, Any]


# --------------------------------- Routes ------------------------------------------

@app.get("/")
async def root():
    """Root endpoint with basic API information."""
    return {
        "name": "MCP Client API",
        "version": "1.0.0",
        "description": "FastAPI wrapper for MCP client",
        "docs_url": "/docs"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    try:
        mcp_connected = (
            hasattr(app.state, "client") and 
            app.state.client is not None and 
            app.state.client.session is not None
        )
        
        return {
            "status": "ok" if mcp_connected else "degraded",
            "mcp_connected": mcp_connected,
            "server_path": settings.server_script_path
        }
    except Exception as e:
        return {
            "status": "error",
            "mcp_connected": False,
            "server_path": settings.server_script_path,
            "error": str(e)
        }


@app.post("/query")
async def process_query(request: QueryRequest):
    """Process a query and return the complete message transcript."""
    try:
        # Validate client state
        if not hasattr(app.state, "client") or app.state.client is None:
            raise HTTPException(
                status_code=503, 
                detail="MCP client not initialized. Check server logs and restart if needed."
            )

        if not hasattr(app.state, "client_lock"):
            raise HTTPException(
                status_code=503,
                detail="Client lock not available. Server may be starting up."
            )

        # Serialize access so concurrent requests don't corrupt shared self.messages.
        async with app.state.client_lock:
            try:
                messages = await app.state.client.process_query(request.query)
                
                return {
                    "messages": messages,
                    "total_messages": len(messages)
                }
                
            except Exception as process_error:
                # Log the full error but return a sanitized message
                print(f"Query processing error: {process_error}")
                raise HTTPException(
                    status_code=500, 
                    detail=f"Query processing failed: {str(process_error)}"
                )

    except HTTPException:
        raise
    except Exception as e:
        # Catch-all for unexpected errors
        print(f"Unexpected error in process_query: {e}")
        raise HTTPException(
            status_code=500, 
            detail="An unexpected error occurred while processing your query"
        )


@app.get("/tools")
async def get_tools():
    """Get the list of available MCP tools (name/description/schema)."""
    try:
        if not hasattr(app.state, "client") or app.state.client is None:
            raise HTTPException(
                status_code=503, 
                detail="MCP client not initialized"
            )

        tools = await app.state.client.get_mcp_tools()
        return {
            "tools": [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "input_schema": t.inputSchema or {"type": "object", "properties": {}}
                }
                for t in tools
            ],
            "total_tools": len(tools)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error getting tools: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to retrieve tools: {str(e)}"
        )


@app.get("/settings")
async def get_settings():
    """Get current application settings (excluding sensitive data)."""
    return {
        "server_script_path": settings.server_script_path,
        "openai_api_key_configured": bool(os.getenv("OPENAI_API_KEY")),
        "serper_api_key_configured": bool(os.getenv("SERPER_API_KEY"))
    }


# ------------------------------- Entrypoint ----------------------------------------

if __name__ == "__main__":
    import uvicorn
    
    # Validate settings before starting
    try:
        print(f"Starting server with MCP script: {settings.server_script_path}")
        
        # Check required environment variables
        required_env_vars = ["OPENAI_API_KEY", "SERPER_API_KEY"]
        missing_vars = [var for var in required_env_vars if not os.getenv(var)]
        if missing_vars:
            print(f"ERROR: Missing required environment variables: {missing_vars}")
            print("Please set these in your .env file or environment")
            exit(1)
            
        # Check if server script exists
        if not os.path.exists(settings.server_script_path):
            print(f"ERROR: MCP server script not found: {settings.server_script_path}")
            print("Please update the server_script_path in your code or create the file")
            exit(1)
            
    except Exception as e:
        print(f"Configuration error: {e}")
        exit(1)
    
    # Run the server
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        reload=True  # Enable auto-reload for development
    )