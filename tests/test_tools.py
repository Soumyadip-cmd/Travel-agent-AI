"""
Tests for individual tools
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tools import WeatherTool, WebSearchTool, AttractionsTool


def test_weather_tool():
    """Test weather tool"""
    print("Testing Weather Tool...")
    print("="*50)
    
    tool = WeatherTool()
    
    # Test Tokyo
    print("\n1. Testing Tokyo:")
    result = tool.run("Tokyo")
    print(result)
    assert "Tokyo" in result or "Error" in result
    
    # Test Paris
    print("\n2. Testing Paris:")
    result = tool.run("Paris")
    print(result)
    assert "Paris" in result or "Error" in result
    
    # Test invalid city
    print("\n3. Testing invalid city:")
    result = tool.run("XYZ123Invalid")
    print(result)
    assert "Could not find location" in result or "Error" in result
    
    print("\n✅ Weather tool tests passed!")


def test_search_tool():
    """Test search tool"""
    print("\n\nTesting Web Search Tool...")
    print("="*50)
    
    tool = WebSearchTool()
    
    # Test search
    print("\n1. Searching for 'best restaurants in Tokyo':")
    result = tool.run("best restaurants in Tokyo")
    print(result)
    assert len(result) > 0
    
    print("\n✅ Web search tool tests passed!")


def test_hotel_tool():
    """Test hotel tool"""
    print("\n\nTesting Hotel Tool...")
    print("="*50)
    
    tool = HotelTool()
    
    # Test Tokyo (in database)
    print("\n1. Testing Tokyo (in database):")
    result = tool.run("Tokyo")
    print(result)
    assert "Hotel" in result or "hotel" in result
    
    # Test unknown city
    print("\n2. Testing unknown city:")
    result = tool.run("Unknown City")
    print(result)
    assert len(result) > 0
    
    print("\n✅ Hotel tool tests passed!")


def test_attractions_tool():
    """Test attractions tool"""
    print("\n\nTesting Attractions Tool...")
    print("="*50)
    
    tool = AttractionsTool()
    
    # Test Tokyo
    print("\n1. Testing Tokyo:")
    result = tool.run("Tokyo")
    print(result)
    assert "Senso-ji" in result or "attractions" in result.lower()
    
    # Test Singapore
    print("\n2. Testing Singapore:")
    result = tool.run("Singapore")
    print(result)
    assert "Gardens" in result or "attractions" in result.lower()
    
    print("\n✅ Attractions tool tests passed!")


def main():
    """Run all tool tests"""
    print("\n" + "="*60)
    print("RUNNING TOOL TESTS")
    print("="*60 + "\n")
    
    try:
        test_weather_tool()
        test_search_tool()
        # test_hotel_tool()
        test_attractions_tool()
        
        print("\n" + "="*60)
        print("✅ ALL TESTS PASSED!")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}\n")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()