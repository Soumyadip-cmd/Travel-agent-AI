# src/tools/weather.py - SIMPLIFIED VERSION
import requests
from typing import Optional, Dict
from datetime import datetime
from config.config import settings
from .base import BaseTool

class WeatherTool(BaseTool):
    """Tool for getting weather forecast using OpenWeather APIs"""
    
    def __init__(self):
        super().__init__(
            name="weather",
            description="Get weather forecast for a city for trip planning. Input: city name"
        )
        self.api_key = settings.OPENWEATHER_API_KEY
        self.geocoding_url = "http://api.openweathermap.org/geo/1.0/direct"
        self.forecast_url = "https://api.openweathermap.org/data/2.5/forecast"
    
    def _geocode_city(self, city: str) -> Optional[Dict]:
        """Convert city name to coordinates"""
        try:
            params = {
                "q": city,
                "limit": 1,
                "appid": self.api_key
            }
            
            response = requests.get(
                self.geocoding_url,
                params=params,
                timeout=5
            )
            
            if response.status_code == 200:
                data = response.json()
                if data:
                    return {
                        "lat": data[0]['lat'],
                        "lon": data[0]['lon'],
                        "name": data[0].get('name', city),
                        "country": data[0].get('country', '')
                    }
            return None
        except Exception as e:
            print(f"Geocoding error: {e}")
            return None
    
    def run(self, city: str) -> str:
        """Get weather forecast for trip planning"""
        try:
            city = city.strip()
            
            # Geocode
            location = self._geocode_city(city)
            if not location:
                return f"Could not find location: {city}. Please check spelling."
            
            # Get forecast
            params = {
                "lat": location['lat'],
                "lon": location['lon'],
                "appid": self.api_key,
                "units": "metric"
            }
            
            response = requests.get(
                self.forecast_url,
                params=params,
                timeout=5
            )
            
            if response.status_code != 200:
                return f"Could not retrieve weather for {city}"
            
            data = response.json()
            
            # Build response
            location_str = f"{location['name']}, {location['country']}"
            result = f"Weather forecast for {location_str}:\n\n"
            
            # Today's weather (first forecast entry)
            today = data['list'][0]
            result += "Current conditions:\n"
            result += f"- {today['main']['temp']}°C, {today['weather'][0]['description']}\n"
            result += f"- Humidity: {today['main']['humidity']}%\n\n"
            
            # Next 3 days summary
            result += "Upcoming weather:\n"
            
            days = {}
            for item in data['list'][:32]:  # ~4 days of data
                date = item['dt_txt'].split()[0]
                if date not in days:
                    days[date] = {
                        'temps': [],
                        'conditions': [],
                        'rain': False
                    }
                
                days[date]['temps'].append(item['main']['temp'])
                days[date]['conditions'].append(item['weather'][0]['description'])
                
                if 'rain' in item['weather'][0]['description'].lower():
                    days[date]['rain'] = True
            
            for i, (date, data_day) in enumerate(list(days.items())[:3]):
                min_temp = min(data_day['temps'])
                max_temp = max(data_day['temps'])
                common_condition = max(set(data_day['conditions']), 
                                      key=data_day['conditions'].count)
                
                day_label = "Tomorrow" if i == 1 else date
                result += f"  {day_label}: {min_temp:.0f}-{max_temp:.0f}°C, {common_condition}"
                if data_day['rain']:
                    result += " ☔"
                result += "\n"
            
            # Packing recommendations
            result += "\nWhat to pack:\n"
            
            all_temps = [temp for day in days.values() for temp in day['temps']]
            avg_temp = sum(all_temps) / len(all_temps)
            
            if avg_temp < 10:
                result += "- Winter coat, warm layers, gloves\n"
            elif avg_temp < 20:
                result += "- Light jacket, long sleeves\n"
            elif avg_temp < 30:
                result += "- Light clothing, t-shirts\n"
            else:
                result += "- Very light clothing, sunscreen, hat\n"
            
            has_rain = any(day['rain'] for day in days.values())
            if has_rain:
                result += "- Umbrella or rain jacket\n"
            
            return result
            
        except Exception as e:
            return f"Error getting weather: {str(e)}"


# Test
if __name__ == "__main__":
    import sys
    import os
    from pathlib import Path
    
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from dotenv import load_dotenv
    load_dotenv()
    
    tool = WeatherTool()
    print(tool.run("Tokyo"))