"""
LLM Client interface for OpenAI API
"""

import os
import openai
from typing import Optional
import logging


class OpenAIClient:
    """OpenAI API client for language model inference"""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        """
        Initialize OpenAI client
        
        Args:
            model_name: Name of the model to use
            api_key: OpenAI API key, if None will use environment variable
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        openai.api_key = self.api_key
        
    def __call__(self, prompt: str, max_tokens: int = 150, temperature: float = 0.0) -> str:
        """
        Generate response using OpenAI API
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated text response
        """
        try:
            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                stop=None
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logging.error(f"Error calling OpenAI API: {e}")
            # Return fallback response
            return "search[product]"
    
    def generate(self, prompt: str, max_tokens: int = 150, temperature: float = 0.0) -> str:
        """Alternative method name for generation"""
        return self.__call__(prompt, max_tokens, temperature)

