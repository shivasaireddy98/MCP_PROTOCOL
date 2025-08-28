from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import httpx
import json
import os
from bs4 import BeautifulSoup

load_dotenv()

mcp = FastMCP("docs")

USER_AGENT = "docs-app/1.0"
SERPER_URL = "https://google.serper.dev/search"

docs_urls = {
    "langchain": "python.langchain.com/docs",
    "llama-index": "docs.llamaindex.ai/en/stable", 
    "openai": "platform.openai.com/docs",
}

async def search_web(query: str) -> dict | None:
    payload = json.dumps({"q": query, "num": 2})
    headers = {
        "X-API-KEY": os.getenv("SERPER_API_KEY"),
        "Content-Type": "application/json",
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                SERPER_URL, headers=headers, data=payload, timeout=30.0
            )
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            return {"organic": []}
        except Exception as e:
            print(f"Search error: {e}")
            return {"organic": []}

async def fetch_url(url: str):
    headers = {
        "User-Agent": USER_AGENT
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, headers=headers, timeout=30.0)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.extract()
            
            text = soup.get_text()
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            # Limit text length to avoid overwhelming the LLM
            if len(text) > 10000:
                text = text[:10000] + "... [truncated]"
                
            return text
        except httpx.TimeoutException:
            return "Timeout error while fetching URL"
        except Exception as e:
            return f"Error fetching URL: {str(e)}"

@mcp.tool()
async def get_docs(query: str, library: str):
    """
    Search the latest docs for a given query and library.
    Supports langchain, openai, and llama-index.
    
    Args:
        query: The query to search for (e.g. "Chroma DB")
        library: The library to search in (e.g. "langchain")
        
    Returns:
        Text from the docs
    """
    if library not in docs_urls:
        available_libs = ", ".join(docs_urls.keys())
        return f"Library '{library}' not supported. Available libraries: {available_libs}"
    
    search_query = f"site:{docs_urls[library]} {query}"
    results = await search_web(search_query)
    
    if not results or len(results.get("organic", [])) == 0:
        return f"No results found for query '{query}' in {library} docs"
    
    text = f"Documentation results for '{query}' in {library}:\n\n"
    
    for i, result in enumerate(results["organic"], 1):
        url = result.get("link", "")
        title = result.get("title", "Untitled")
        
        text += f"Result {i}: {title}\nURL: {url}\n"
        
        content = await fetch_url(url)
        text += f"Content: {content}\n"
        text += "-" * 50 + "\n"
    
    return text

if __name__ == "__main__":
    mcp.run(transport="stdio")
