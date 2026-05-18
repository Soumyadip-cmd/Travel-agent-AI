import requests
from config.config import settings
from .base import BaseTool

class WebSearchTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="web_search",
            description="Search the web for current information. Input: search query"
        )
        self.api_key = settings.SERPER_API_KEY
        self.base_url = "https://google.serper.dev/search"
    
    def run(self, query: str) -> str:
        try:
            query = query.strip()
            
            headers = {
                "X-API-KEY": self.api_key,
                "Content-Type": "application/json"
            }
            
            payload = {
                "q": query,
                "num": 5
            }
            
            response = requests.post(
                self.base_url,
                json=payload,
                headers=headers,
                timeout=10
            )
            
            if response.status_code != 200:
                return f"Search API error: {response.status_code}"
            
            data = response.json()
            
            if "organic" not in data or len(data["organic"]) == 0:
                return f"No results found for: {query}"
            
            results = []
            for i, item in enumerate(data["organic"][:5], 1):
                title = item.get("title", "No title")
                snippet = item.get("snippet", "No description")
                link = item.get("link", "")
                
                results.append(f"{i}. {title}\n   {snippet}\n   Source: {link}")
            
            return f"Search results for '{query}':\n\n" + "\n\n".join(results)
            
        except requests.Timeout:
            return f"Search request timed out for: {query}"
        except Exception as e:
            return f"Error searching: {str(e)}"

# Test function
if __name__ == "__main__":
    tool = WebSearchTool()
    print(tool.run("best attractions in Tokyo"))