from abc import ABC, abstractmethod
from typing import Any, Dict

class BaseTool(ABC):
    """Base class for all tools"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    def run(self, input_text: str) -> str:
        """Execute the tool with given input"""
        pass
    
    def __call__(self, input_text: str) -> str:
        """Allow tool to be called as a function"""
        try:
            result = self.run(input_text)
            return result
        except Exception as e:
            return f"Error executing {self.name}: {str(e)}"