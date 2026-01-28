"""
Configuration module for LLM Service.

Centralizes all configuration using Pydantic Settings for environment variable support
and validation.
"""

from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    All settings can be overridden via environment variables with the same name
    (case-insensitive).
    """
    
    # Model Configuration
    model_id: str = Field(
        default="zai-org/GLM-4.7-Flash",
        description="Hugging Face model identifier"
    )
    model_revision: str = Field(
        default="main",
        description="Model revision/branch to use"
    )
    trust_remote_code: bool = Field(
        default=True,
        description="Whether to trust remote code in the model"
    )
    
    # Quantization Configuration
    use_4bit: bool = Field(
        default=False,
        description="Enable 4-bit quantization (requires bitsandbytes)"
    )
    bnb_4bit_compute_dtype: str = Field(
        default="auto",
        description="Compute dtype for 4-bit quantization (auto or float16)"
    )
    bnb_4bit_quant_type: str = Field(
        default="nf4",
        description="Quantization type: 'nf4' or 'fp4'"
    )
    bnb_4bit_use_double_quant: bool = Field(
        default=True,
        description="Use double quantization for additional memory savings"
    )
    
    # Generation Defaults
    default_max_new_tokens: int = Field(
        default=2048,
        ge=1,
        le=8192,
        description="Default maximum new tokens to generate"
    )
    default_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature"
    )
    default_top_p: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Default nucleus sampling probability"
    )
    default_top_k: int = Field(
        default=50,
        ge=1,
        description="Default top-k sampling parameter"
    )
    default_repetition_penalty: float = Field(
        default=1.1,
        ge=1.0,
        le=2.0,
        description="Default repetition penalty"
    )
    
    # Hardware Configuration
    device_map: str = Field(
        default="auto",
        description="Device mapping strategy for model loading"
    )
    torch_dtype: str = Field(
        default="auto",
        description="PyTorch dtype for model weights"
    )
    low_cpu_mem_usage: bool = Field(
        default=True,
        description="Enable low CPU memory usage during loading"
    )
    
    # Caching Configuration
    cache_dir: Optional[str] = Field(
        default=None,
        description="Directory for caching model weights"
    )
    
    # API Configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="API server host"
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="API server port"
    )
    api_workers: int = Field(
        default=1,
        ge=1,
        description="Number of API workers (keep at 1 for shared model)"
    )
    
    # Logging
    log_level: str = Field(
        default="INFO",
        description="Logging level"
    )
    
    # Request Limits
    max_input_length: int = Field(
        default=32768,
        ge=1,
        description="Maximum input length in tokens"
    )
    request_timeout: float = Field(
        default=300.0,
        ge=1.0,
        description="Request timeout in seconds"
    )
    
    # External Services
    compiler_base_url: str = Field(
        default="http://localhost:32358",
        description="Base URL for the compiler service"
    )
    
    class Config:
        env_prefix = "LLM_SERVICE_"
        case_sensitive = False
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Uses lru_cache to ensure settings are loaded only once.
    
    Returns:
        Settings: Application settings instance
    """
    return Settings()
