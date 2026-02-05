"""
Model Loader Module - Centralized model loading with vLLM.

This module ensures the vLLM engine is initialized exactly once and shared
across all tasks. Uses vLLM for production-quality inference with features like:
- Continuous batching for high throughput
- PagedAttention for efficient memory usage
- Tensor parallelism for multi-GPU
- Prefix caching for faster repeated prompts
"""

import logging
import threading
from typing import Optional, Tuple

from vllm import LLM
from transformers import AutoTokenizer, PreTrainedTokenizer

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Thread-safe singleton model loader for vLLM.
    
    Ensures the vLLM engine and tokenizer are loaded exactly once and provides
    thread-safe access to both. vLLM handles all quantization and memory 
    management internally.
    
    Attributes:
        llm: The vLLM LLM engine instance
        tokenizer: The loaded tokenizer
    """
    
    _instance: Optional["ModelLoader"] = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False
    
    def __new__(cls, settings: Optional[Settings] = None) -> "ModelLoader":
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, settings: Optional[Settings] = None) -> None:
        """
        Initialize the model loader.
        
        Args:
            settings: Application settings. If None, uses default settings.
        """
        # Skip if already initialized
        if ModelLoader._initialized:
            return
            
        with ModelLoader._lock:
            if ModelLoader._initialized:
                return
                
            self.settings = settings or get_settings()
            self._llm: Optional[LLM] = None
            self._tokenizer: Optional[PreTrainedTokenizer] = None
            self._model_loaded: bool = False
            self._load_lock: threading.Lock = threading.Lock()
            
            ModelLoader._initialized = True
    
    def load_model(self) -> Tuple[LLM, PreTrainedTokenizer]:
        """
        Load the vLLM engine and tokenizer.
        
        Thread-safe method that ensures the model is loaded exactly once.
        Subsequent calls return the cached engine and tokenizer.
        
        Returns:
            Tuple[LLM, PreTrainedTokenizer]: vLLM engine and tokenizer
            
        Raises:
            RuntimeError: If model loading fails
        """
        if self._model_loaded:
            return self._llm, self._tokenizer
        
        with self._load_lock:
            # Double-checked locking
            if self._model_loaded:
                return self._llm, self._tokenizer
            
            logger.info(f"Loading model with vLLM: {self.settings.model_id}")
            logger.info(f"Tensor parallel size: {self.settings.tensor_parallel_size}")
            logger.info(f"GPU memory utilization: {self.settings.gpu_memory_utilization}")
            logger.info(f"Max model length: {self.settings.max_model_len}")
            
            try:
                # Load tokenizer first (for chat template support)
                logger.info("Loading tokenizer...")
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.settings.model_id,
                    revision=self.settings.model_revision,
                    trust_remote_code=self.settings.trust_remote_code,
                    cache_dir=self.settings.cache_dir,
                )
                
                # Ensure pad token is set
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token
                    logger.info("Set pad_token to eos_token")
                
                # Build vLLM engine kwargs
                engine_kwargs = {
                    "model": self.settings.model_id,
                    "revision": self.settings.model_revision,
                    "trust_remote_code": self.settings.trust_remote_code,
                    "tensor_parallel_size": self.settings.tensor_parallel_size,
                    "gpu_memory_utilization": self.settings.gpu_memory_utilization,
                    "max_model_len": self.settings.max_model_len,
                    "dtype": self.settings.vllm_dtype,
                    "download_dir": self.settings.cache_dir,
                    "enforce_eager": self.settings.enforce_eager,
                }
                
                # Add quantization if specified
                if self.settings.quantization:
                    engine_kwargs["quantization"] = self.settings.quantization
                    logger.info(f"Quantization: {self.settings.quantization}")
                
                # Add prefix caching for repeated prompts (system prompts)
                if self.settings.enable_prefix_caching:
                    engine_kwargs["enable_prefix_caching"] = True
                    logger.info("Prefix caching: enabled")
                
                # Load vLLM engine
                logger.info("Loading vLLM engine (this may take a few minutes)...")
                self._llm = LLM(**engine_kwargs)
                
                logger.info(f"vLLM engine loaded successfully")
                logger.info(f"Model memory footprint: {self._get_memory_footprint()}")
                
                self._model_loaded = True
                return self._llm, self._tokenizer
                
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                raise RuntimeError(f"Model loading failed: {e}") from e
    
    def _get_memory_footprint(self) -> str:
        """Get human-readable GPU memory usage."""
        try:
            import torch
            if not torch.cuda.is_available():
                return "N/A (CPU mode)"
            
            total_memory = 0
            for i in range(torch.cuda.device_count()):
                total_memory += torch.cuda.memory_allocated(i)
            
            return f"{total_memory / (1024**3):.2f} GB"
        except Exception:
            return "N/A"
    
    @property
    def llm(self) -> LLM:
        """Get the vLLM engine, loading if necessary."""
        if not self._model_loaded:
            self.load_model()
        return self._llm
    
    @property
    def tokenizer(self) -> PreTrainedTokenizer:
        """Get the loaded tokenizer, loading if necessary."""
        if not self._model_loaded:
            self.load_model()
        return self._tokenizer
    
    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model_loaded
    
    def unload(self) -> None:
        """
        Unload the model and free GPU memory.
        
        Primarily used for testing or graceful shutdown.
        """
        with self._load_lock:
            if self._llm is not None:
                del self._llm
                self._llm = None
            
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
            
            self._model_loaded = False
            
            # Clear CUDA cache
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            
            logger.info("Model unloaded and memory cleared")


# Module-level singleton accessor
_model_loader: Optional[ModelLoader] = None


def get_model_loader(settings: Optional[Settings] = None) -> ModelLoader:
    """
    Get the global model loader instance.
    
    Args:
        settings: Optional settings override
        
    Returns:
        ModelLoader: Singleton model loader instance
    """
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader(settings)
    return _model_loader
