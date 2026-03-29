"""
============================================================
AI Agent MVP - Universal LLM Client
============================================================
Supports: Azure OpenAI, OpenAI, Ollama (local)
Configurable via config/settings.yaml
============================================================
"""

import os
import time
import logging
from typing import Optional, Dict, Any, List, Generator
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Standardized LLM response object"""
    content: str
    model: str
    tokens_used: int
    latency_ms: float
    finish_reason: str
    raw_response: Optional[Dict] = None


class BaseLLMProvider(ABC):
    """Base class for LLM providers"""
    
    @abstractmethod
    def generate(self, messages: List[Dict], **kwargs) -> LLMResponse:
        """Generate a response from the LLM"""
        pass
    
    @abstractmethod
    def stream(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        """Stream response from the LLM"""
        pass
    
    @abstractmethod
    def health_check(self) -> bool:
        """Check if the LLM provider is available"""
        pass


class AzureOpenAIProvider(BaseLLMProvider):
    """Azure OpenAI LLM Provider"""
    
    def __init__(self, config: Dict[str, Any]):
        self.api_key = config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = config.get("endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment = config.get("deployment_name", "gpt-4o")
        self.api_version = config.get("api_version", "2024-02-15-preview")
        
        if not self.api_key or not self.endpoint:
            raise ValueError("Azure OpenAI requires api_key and endpoint")
        
        # Lazy import
        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            api_version=self.api_version
        )
    
    def generate(self, messages: List[Dict], **kwargs) -> LLMResponse:
        """Generate response using Azure OpenAI"""
        start_time = time.time()
        
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2000),
            top_p=kwargs.get("top_p", 0.95),
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.deployment,
            tokens_used=response.usage.total_tokens if response.usage else 0,
            latency_ms=latency_ms,
            finish_reason=response.choices[0].finish_reason,
            raw_response=response.model_dump()
        )
    
    def stream(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        """Stream response using Azure OpenAI"""
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2000),
            top_p=kwargs.get("top_p", 0.95),
            stream=True
        )
        
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def health_check(self) -> bool:
        """Check Azure OpenAI availability"""
        try:
            self.generate([{"role": "user", "content": "test"}], max_tokens=5)
            return True
        except Exception as e:
            logger.error(f"Azure OpenAI health check failed: {e}")
            return False


class OpenAIProvider(BaseLLMProvider):
    """Standard OpenAI LLM Provider"""
    
    def __init__(self, config: Dict[str, Any]):
        self.api_key = config.get("api_key") or os.getenv("OPENAI_API_KEY")
        self.model = config.get("model", "gpt-4o")
        
        if not self.api_key:
            raise ValueError("OpenAI requires api_key")
        
        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key)
    
    def generate(self, messages: List[Dict], **kwargs) -> LLMResponse:
        """Generate response using OpenAI"""
        start_time = time.time()
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2000),
            top_p=kwargs.get("top_p", 0.95),
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            tokens_used=response.usage.total_tokens if response.usage else 0,
            latency_ms=latency_ms,
            finish_reason=response.choices[0].finish_reason,
            raw_response=response.model_dump()
        )
    
    def stream(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        """Stream response using OpenAI"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2000),
            top_p=kwargs.get("top_p", 0.95),
            stream=True
        )
        
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def health_check(self) -> bool:
        """Check OpenAI availability"""
        try:
            self.generate([{"role": "user", "content": "test"}], max_tokens=5)
            return True
        except Exception as e:
            logger.error(f"OpenAI health check failed: {e}")
            return False


class OllamaProvider(BaseLLMProvider):
    """Ollama Local LLM Provider"""
    
    def __init__(self, config: Dict[str, Any]):
        self.base_url = config.get("base_url", "http://localhost:11434")
        self.model = config.get("model", "llama3")
        
        import requests
        self.requests = requests
    
    def generate(self, messages: List[Dict], **kwargs) -> LLMResponse:
        """Generate response using Ollama"""
        start_time = time.time()
        
        # Convert messages to Ollama format
        prompt = "\n".join([
            f"{m['role'].upper()}: {m['content']}" 
            for m in messages
        ])
        
        response = self.requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": kwargs.get("temperature", 0.7),
                    "num_predict": kwargs.get("max_tokens", 2000),
                    "top_p": kwargs.get("top_p", 0.95),
                }
            }
        )
        response.raise_for_status()
        data = response.json()
        
        latency_ms = (time.time() - start_time) * 1000
        
        return LLMResponse(
            content=data.get("response", ""),
            model=self.model,
            tokens_used=data.get("eval_count", 0),
            latency_ms=latency_ms,
            finish_reason="stop",
            raw_response=data
        )
    
    def stream(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        """Stream response using Ollama"""
        prompt = "\n".join([
            f"{m['role'].upper()}: {m['content']}" 
            for m in messages
        ])
        
        response = self.requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": kwargs.get("temperature", 0.7),
                    "num_predict": kwargs.get("max_tokens", 2000),
                    "top_p": kwargs.get("top_p", 0.95),
                }
            },
            stream=True
        )
        
        for line in response.iter_lines():
            if line:
                import json
                data = json.loads(line)
                if "response" in data:
                    yield data["response"]
    
    def health_check(self) -> bool:
        """Check Ollama availability"""
        try:
            response = self.requests.get(f"{self.base_url}/api/tags")
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False


class LLMClient:
    """
    Universal LLM Client
    
    Automatically selects provider based on configuration.
    Supports Azure OpenAI, OpenAI, and Ollama.
    
    Usage:
        client = LLMClient(config)
        response = client.generate([
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello!"}
        ])
        print(response.content)
    """
    
    PROVIDERS = {
        "azure": AzureOpenAIProvider,
        "openai": OpenAIProvider,
        "ollama": OllamaProvider,
    }
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize LLM Client with configuration
        
        Args:
            config: LLM configuration dictionary with:
                - provider: "azure", "openai", or "ollama"
                - azure: Azure-specific config (api_key, endpoint, deployment_name)
                - openai: OpenAI-specific config (api_key, model)
                - ollama: Ollama-specific config (base_url, model)
                - parameters: Default generation parameters
        """
        self.config = config
        self.provider_name = config.get("provider", "azure")
        self.parameters = config.get("parameters", {})
        
        # Initialize the provider
        provider_class = self.PROVIDERS.get(self.provider_name)
        if not provider_class:
            raise ValueError(f"Unknown LLM provider: {self.provider_name}")
        
        provider_config = config.get(self.provider_name, {})
        self.provider = provider_class(provider_config)
        
        logger.info(f"Initialized LLM client with provider: {self.provider_name}")
    
    def generate(
        self, 
        messages: List[Dict[str, str]], 
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a response from the LLM
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Override default max tokens
            top_p: Override default top_p
            
        Returns:
            LLMResponse with content, tokens used, latency, etc.
        """
        # Merge default parameters with overrides
        params = {
            "temperature": temperature or self.parameters.get("temperature", 0.7),
            "max_tokens": max_tokens or self.parameters.get("max_tokens", 2000),
            "top_p": top_p or self.parameters.get("top_p", 0.95),
            **kwargs
        }
        
        return self.provider.generate(messages, **params)
    
    def stream(
        self, 
        messages: List[Dict[str, str]], 
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Stream a response from the LLM
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            
        Yields:
            String chunks of the response
        """
        params = {
            "temperature": kwargs.get("temperature", self.parameters.get("temperature", 0.7)),
            "max_tokens": kwargs.get("max_tokens", self.parameters.get("max_tokens", 2000)),
            "top_p": kwargs.get("top_p", self.parameters.get("top_p", 0.95)),
        }
        
        yield from self.provider.stream(messages, **params)
    
    def health_check(self) -> bool:
        """Check if the LLM provider is available"""
        return self.provider.health_check()
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about the current LLM configuration"""
        return {
            "provider": self.provider_name,
            "parameters": self.parameters,
            "healthy": self.health_check()
        }


# ============================================================
# Convenience Functions
# ============================================================

def create_llm_client_from_yaml(yaml_path: str) -> LLMClient:
    """
    Create LLM client from YAML configuration file
    
    Args:
        yaml_path: Path to settings.yaml file
        
    Returns:
        Configured LLMClient instance
    """
    import yaml
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return LLMClient(config.get("llm", {}))


def create_messages(
    user_input: str, 
    system_prompt: str = "You are a helpful assistant.",
    history: Optional[List[Dict]] = None
) -> List[Dict[str, str]]:
    """
    Create properly formatted messages list
    
    Args:
        user_input: The user's message
        system_prompt: System prompt for the AI
        history: Previous conversation history
        
    Returns:
        List of message dicts ready for LLM
    """
    messages = [{"role": "system", "content": system_prompt}]
    
    if history:
        messages.extend(history)
    
    messages.append({"role": "user", "content": user_input})
    
    return messages
