"""
OpenAI API Client for HiPlan ALFWorld
A simplified client for interacting with OpenAI's API
"""

import logging
from typing import Optional
import openai

logger = logging.getLogger(__name__)


class OpenAIClient:
    """Simple OpenAI API client for the HiPlan method"""
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4",
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        """
        Initialize the OpenAI client
        
        Args:
            api_key: OpenAI API key
            base_url: API base URL (default: OpenAI endpoint)
            model: Model to use (default: gpt-4)
            temperature: Temperature for generation (default: 0.0)
            max_tokens: Maximum tokens for generation (default: 2048)
        """
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate text using the OpenAI API
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters to override defaults
            
        Returns:
            Generated text response
        """
        try:
            response = self.client.chat.completions.create(
                model=kwargs.get('model', self.model),
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get('temperature', self.temperature),
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    def __call__(self, prompt: str, **kwargs) -> str:
        """Allow the client to be called directly"""
        return self.generate(prompt, **kwargs)


class API:
    """Wrapper class for compatibility with existing code"""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Initialize with your OpenAI API key

        Args:
            api_key: OpenAI API key. If None, expects OPENAI_API_KEY environment variable
            model: Model to use
        """
        if api_key is None:
            import os
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Please provide api_key or set OPENAI_API_KEY environment variable")

        self.client = OpenAIClient(api_key=api_key, model=model)

    def __call__(self, prompt: str) -> str:
        return self.client.generate(prompt)