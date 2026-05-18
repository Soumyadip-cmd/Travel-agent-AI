import json
from pathlib import Path
from config.config import settings
from .base import BaseTool

class AttractionsTool(BaseTool):
    """Tool for getting tourist attractions"""
    
    def __init__(self):
        super().__init__(
            name="get_attractions",
            description="Get popular tourist attractions for a city. Input: city name"
        )
        self.db_path = settings.ATTRACTIONS_DB
        self.attractions_db = self._load_database()
    
    def _load_database(self):
        """Load attractions database from JSON"""
        try:
            if self.db_path.exists():
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                # Return default database
                return self._get_default_database()
        except Exception as e:
            print(f"Warning: Could not load attractions database: {e}")
            return self._get_default_database()
    
    def _get_default_database(self):
        """Default attractions database"""
        return {
            "tokyo": [
                {
                    "name": "Senso-ji Temple",
                    "type": "Religious Site",
                    "description": "Tokyo's oldest temple in Asakusa, famous for its giant red lantern and traditional atmosphere",
                    "estimated_time": "1-2 hours",
                    "best_time": "Early morning to avoid crowds"
                },
                {
                    "name": "Shibuya Crossing",
                    "type": "Landmark",
                    "description": "World's busiest pedestrian crossing, iconic Tokyo experience",
                    "estimated_time": "30 minutes",
                    "best_time": "Evening when it's most crowded"
                },
                {
                    "name": "Meiji Shrine",
                    "type": "Religious Site",
                    "description": "Peaceful Shinto shrine surrounded by forest in the heart of Tokyo",
                    "estimated_time": "1 hour",
                    "best_time": "Morning for tranquility"
                },
                {
                    "name": "teamLab Borderless",
                    "type": "Museum",
                    "description": "Immersive digital art museum with stunning interactive installations",
                    "estimated_time": "2-3 hours",
                    "best_time": "Weekday afternoons"
                },
                {
                    "name": "Tsukiji Outer Market",
                    "type": "Market",
                    "description": "Famous food market with fresh seafood and street food",
                    "estimated_time": "1-2 hours",
                    "best_time": "Morning (7-10 AM)"
                }
            ],
            "paris": [
                {
                    "name": "Eiffel Tower",
                    "type": "Landmark",
                    "description": "Iconic iron tower offering stunning views of Paris",
                    "estimated_time": "2-3 hours",
                    "best_time": "Sunset for best views"
                },
                {
                    "name": "Louvre Museum",
                    "type": "Museum",
                    "description": "World's largest art museum, home to the Mona Lisa",
                    "estimated_time": "3-4 hours minimum",
                    "best_time": "Wednesday or Friday evening"
                },
                {
                    "name": "Notre-Dame Cathedral",
                    "type": "Religious Site",
                    "description": "Gothic masterpiece (currently under restoration, exterior viewing)",
                    "estimated_time": "30-60 minutes",
                    "best_time": "Morning or late afternoon"
                },
                {
                    "name": "Montmartre & Sacré-Cœur",
                    "type": "Neighborhood",
                    "description": "Artistic hilltop neighborhood with beautiful basilica",
                    "estimated_time": "2-3 hours",
                    "best_time": "Morning to explore before crowds"
                },
                {
                    "name": "Champs-Élysées",
                    "type": "Shopping",
                    "description": "Famous avenue with shops, cafés, and Arc de Triomphe",
                    "estimated_time": "1-2 hours",
                    "best_time": "Afternoon for shopping"
                }
            ],
            "singapore": [
                {
                    "name": "Gardens by the Bay",
                    "type": "Garden",
                    "description": "Futuristic gardens with iconic Supertree Grove and Cloud Forest",
                    "estimated_time": "2-3 hours",
                    "best_time": "Evening for light show (7:45 PM & 8:45 PM)"
                },
                {
                    "name": "Marina Bay Sands",
                    "type": "Landmark",
                    "description": "Iconic hotel and entertainment complex with SkyPark observation deck",
                    "estimated_time": "1-2 hours",
                    "best_time": "Sunset for best views"
                },
                {
                    "name": "Chinatown",
                    "type": "Neighborhood",
                    "description": "Historic district with temples, street food, and traditional shops",
                    "estimated_time": "2-3 hours",
                    "best_time": "Late afternoon and evening"
                },
                {
                    "name": "Universal Studios Singapore",
                    "type": "Theme Park",
                    "description": "Southeast Asia's first Universal Studios theme park",
                    "estimated_time": "Full day",
                    "best_time": "Weekdays to avoid crowds"
                },
                {
                    "name": "Singapore Zoo",
                    "type": "Zoo",
                    "description": "Award-winning open-concept zoo with breakfast with orangutans",
                    "estimated_time": "4-5 hours",
                    "best_time": "Morning when animals are most active"
                }
            ]
        }
    
    def run(self, city: str) -> str:
        """Get attractions for a city"""
        try:
            # Normalize city name
            city_lower = city.strip().lower()
            
            # Check if we have data for this city
            if city_lower not in self.attractions_db:
                return f"""I don't have detailed attraction data for {city} in my database yet.

I recommend using the web search tool to find current information about popular attractions in {city}.

Try searching for: "top attractions in {city}" or "things to do in {city}" """
            
            # Format attractions
            attractions = self.attractions_db[city_lower]
            result = f"Popular attractions in {city}:\n\n"
            
            for i, attraction in enumerate(attractions, 1):
                result += f"{i}. {attraction['name']} ({attraction['type']})\n"
                result += f"   {attraction['description']}\n"
                result += f"   ⏱️  Time needed: {attraction['estimated_time']}\n"
                result += f"   🕐 Best time: {attraction['best_time']}\n\n"
            
            return result
            
        except Exception as e:
            return f"Error getting attractions: {str(e)}"

# Test function
if __name__ == "__main__":
    tool = AttractionsTool()
    print(tool.run("Tokyo"))