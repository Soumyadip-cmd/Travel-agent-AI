import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
    SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
    
    # LLM Config
    LLM_MODEL = "gpt-5.4-mini"
    LLM_TEMPERATURE = 0.7
    MAX_TOKENS = 2000
    
    # Paths
    DATA_DIR = Path("data")
    ATTRACTIONS_DB = DATA_DIR / "attractions" / "attractions_db.json"
    
    # Tool Config
    WEATHER_TIMEOUT = 5
    SEARCH_TIMEOUT = 10
    MAX_SEARCH_RESULTS = 5
    
    def validate(self):
        """Validate required settings"""
        errors = []
        
        if not self.OPENAI_API_KEY or not self.OPENAI_API_KEY.startswith("sk-"):
            errors.append("OPENAI_API_KEY is missing or invalid")
        
        if not self.OPENWEATHER_API_KEY:
            errors.append("OPENWEATHER_API_KEY is missing")
        
        if not self.SERPER_API_KEY:
            errors.append("SERPER_API_KEY is missing")

        if not self.PINECONE_API_KEY or not self.PINECONE_API_KEY.startswith("pcsk"):
            errors.append("PINECONE_API_KEY is missing or invalid")
        
        if errors:
            raise ValueError(f"Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))
        
        print("✅ Configuration validated successfully")

settings = Settings()