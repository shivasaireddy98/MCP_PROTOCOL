import streamlit as st
import asyncio
import json
import os
from datetime import datetime
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from mcp_client import MCPClient

# Page config
st.set_page_config(
    page_title="MCP Docs Search",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
/* 🌑 Header */
.main-header {
    font-size: 2.5rem;
    color: #e6edf3; /* light text on dark */
    text-align: center;
    margin-bottom: 2rem;
}

/* 🌑 Chat containers */
.chat-message {
    padding: 1rem;
    border-radius: 0.6rem;
    margin: 0.75rem 0;
    color: #e6edf3;
}

/* 👤 User messages */
.user-message {
    background-color: #1e3a5f;  /* dark blue */
    border-left: 4px solid #1f6feb;
}

/* 🤖 Assistant messages */
.assistant-message {
    background-color: #42275a;  /* dark purple */
    border-left: 4px solid #a371f7;
}

/* 🔧 Tool calls */
.tool-call {
    background-color: #5a3212;  /* dark orange */
    border-left: 4px solid #f0883e;
    font-family: monospace;
    font-size: 0.9rem;
    color: #f5f5f5;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'client' not in st.session_state:
    st.session_state.client = None
if 'connected' not in st.session_state:
    st.session_state.connected = False

# Helper functions
def check_env_vars():
    """Check if required environment variables are set"""
    required_vars = ['OPENAI_API_KEY', 'SERPER_API_KEY']
    missing = [var for var in required_vars if not os.getenv(var)]
    return missing

async def initialize_client():
    """Initialize MCP client"""
    try:
        client = MCPClient()
        # Update path to your main.py location
        server_path = "./main.py"
        if not os.path.exists(server_path):
            st.error(f"MCP server script not found at: {server_path}")
            st.info("Please update the server_path in the code or create main.py")
            return None
            
        success = await client.connect_to_server(server_path)
        if success:
            return client
    except Exception as e:
        st.error(f"Failed to initialize client: {str(e)}")
    return None

def display_message(message, index):
    """Display a chat message with proper formatting"""
    role = message.get('role', '')
    content = message.get('content', '')
    
    if role == 'user':
        with st.container():
            st.markdown(f'<div class="chat-message user-message"><strong>🧑 You:</strong><br>{content}</div>', unsafe_allow_html=True)
    
    elif role == 'assistant':
        tool_calls = message.get('tool_calls', [])
        
        with st.container():
            if tool_calls:
                st.markdown(f'<div class="chat-message assistant-message"><strong>🤖 Assistant:</strong><br>I\'ll search the documentation for you...</div>', unsafe_allow_html=True)
                
                # Show tool calls
                for i, tool_call in enumerate(tool_calls):
                    if isinstance(tool_call, dict):
                        func = tool_call.get('function', {})
                        tool_name = func.get('name', 'Unknown')
                        tool_args = func.get('arguments', '{}')
                        try:
                            args_dict = json.loads(tool_args) if tool_args else {}
                            args_str = json.dumps(args_dict, indent=2)
                        except:
                            args_str = str(tool_args)
                        
                        st.markdown(f'''
                        <div class="chat-message tool-call">
                            <strong>🔧 Tool Call:</strong> {tool_name}<br>
                            <strong>Arguments:</strong><br>
                            <pre>{args_str}</pre>
                        </div>
                        ''', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-message assistant-message"><strong>🤖 Assistant:</strong><br>{content}</div>', unsafe_allow_html=True)
    
    elif role == 'tool':
        tool_name = message.get('name', 'Unknown Tool')
        with st.container():
            st.markdown(f'<div class="chat-message tool-call"><strong>📋 {tool_name} Result:</strong><br>{content[:1000]}{"..." if len(content) > 1000 else ""}</div>', unsafe_allow_html=True)

# Main app
def main():
    st.markdown('<h1 class="main-header">📚 MCP Documentation Search</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Environment check
        missing_vars = check_env_vars()
        if missing_vars:
            st.error(f"Missing environment variables: {', '.join(missing_vars)}")
            st.info("Please set these in your .env file")
        else:
            st.success("✅ Environment variables configured")
        
        # Connection status
        st.header("🔗 Connection Status")
        if st.session_state.connected:
            st.success("✅ Connected to MCP server")
        else:
            st.warning("⏳ Not connected")
        
        # Connect button
        if st.button("🔄 Connect to MCP Server", disabled=bool(missing_vars)):
            with st.spinner("Connecting to MCP server..."):
                try:
                    client = asyncio.run(initialize_client())
                    if client:
                        st.session_state.client = client
                        st.session_state.connected = True
                        st.success("Connected successfully!")
                        st.rerun()
                    else:
                        st.error("Failed to connect")
                except Exception as e:
                    st.error(f"Connection error: {str(e)}")
        
        # Clear chat
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        # Instructions
        st.header("📖 Instructions")
        st.markdown("""
        1. Set up your `.env` file with API keys
        2. Make sure `main.py` exists in the same folder
        3. Click "Connect to MCP Server"
        4. Ask questions about documentation!
        
        **Example queries:**
        - "Search for Chroma DB in langchain docs"
        - "Find vector store examples in llama-index"
        - "Show me OpenAI embedding documentation"
        """)
    
    # Main chat interface
    st.header("💬 Chat with Documentation")
    
    # Display chat history
    for i, message in enumerate(st.session_state.messages):
        display_message(message, i)
    
    # Query input
    if st.session_state.connected:
        query = st.text_input(
            "Ask about documentation:",
            placeholder="e.g., Search for Chroma DB in langchain docs",
            key="query_input"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            send_button = st.button("Send 📤", type="primary")
        
        if send_button and query:
            if not st.session_state.client:
                st.error("Client not initialized. Please reconnect.")
                return
            
            # Add user message
            st.session_state.messages.append({"role": "user", "content": query})
            
            # Process query
            with st.spinner("Processing your query..."):
                try:
                    # Run async function
                    messages = asyncio.run(st.session_state.client.process_query(query))
                    
                    # Add new messages (excluding the user message we already added)
                    new_messages = messages[1:]  # Skip the user message
                    st.session_state.messages.extend(new_messages)
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")
    
    else:
        st.info("👆 Please connect to the MCP server using the sidebar to start chatting.")

if __name__ == "__main__":
    main()