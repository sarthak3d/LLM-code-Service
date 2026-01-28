"""
Model Loader Module - Centralized model loading with singleton pattern.

This module ensures the large language model is loaded exactly once and shared
across all tasks. Uses the official Hugging Face pattern with device_map="auto"
and torch_dtype="auto". Supports 4-bit quantization for reduced VRAM usage.
"""

import logging
import threading
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Thread-safe singleton model loader for LLM.
    
    Ensures the model and tokenizer are loaded exactly once and provides
    thread-safe access to both. Supports 4-bit quantization via bitsandbytes.
    
    Attributes:
        model: The loaded causal language model
        tokenizer: The loaded tokenizer
        device: The primary device where the model resides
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
            self._model: Optional[PreTrainedModel] = None
            self._tokenizer: Optional[PreTrainedTokenizer] = None
            self._device: Optional[torch.device] = None
            self._model_loaded: bool = False
            self._load_lock: threading.Lock = threading.Lock()
            
            ModelLoader._initialized = True
    
    def _resolve_torch_dtype(self) -> torch.dtype:
        """
        Resolve the torch dtype from settings.
        
        Returns:
            torch.dtype: Resolved dtype
        """
        dtype_str = self.settings.torch_dtype.lower()
        
        if dtype_str == "auto":
            return "auto"
        
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        
        if dtype_str in dtype_map:
            return dtype_map[dtype_str]
        
        logger.warning(f"Unknown dtype '{dtype_str}', using auto")
        return "auto"
    
    def _get_compute_dtype(self) -> torch.dtype:
        """
        Get the compute dtype for 4-bit quantization.
        
        Returns:
            torch.dtype: Compute dtype
        """
        dtype_str = self.settings.bnb_4bit_compute_dtype.lower()
        
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        
        return dtype_map.get(dtype_str, torch.auto)
    
    def _get_quantization_config(self):
        """
        Get the BitsAndBytes quantization config if enabled.
        
        Returns:
            BitsAndBytesConfig or None
        """
        if not self.settings.use_4bit:
            return None
        
        try:
            from transformers import BitsAndBytesConfig
            
            logger.info("4-bit quantization enabled")
            logger.info(f"  Compute dtype: {self.settings.bnb_4bit_compute_dtype}")
            logger.info(f"  Quant type: {self.settings.bnb_4bit_quant_type}")
            logger.info(f"  Double quant: {self.settings.bnb_4bit_use_double_quant}")
            logger.info("  CPU offload: enabled for modules that don't fit in GPU")
            
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self._get_compute_dtype(),
                bnb_4bit_quant_type=self.settings.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.settings.bnb_4bit_use_double_quant,
                llm_int8_enable_fp32_cpu_offload=True,
            )
            
        except ImportError:
            logger.warning(
                "bitsandbytes not installed. Install with: pip install bitsandbytes\n"
                "Falling back to full precision loading."
            )
            return None
    
    def load_model(self) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        """
        Load the model and tokenizer.
        
        Thread-safe method that ensures the model is loaded exactly once.
        Subsequent calls return the cached model and tokenizer.
        
        Returns:
            Tuple[PreTrainedModel, PreTrainedTokenizer]: Model and tokenizer
            
        Raises:
            RuntimeError: If model loading fails
        """
        if self._model_loaded:
            return self._model, self._tokenizer
        
        with self._load_lock:
            # Double-checked locking
            if self._model_loaded:
                return self._model, self._tokenizer
            
            logger.info(f"Loading model: {self.settings.model_id}")
            logger.info(f"Device map: {self.settings.device_map}")
            logger.info(f"Torch dtype: {self.settings.torch_dtype}")
            logger.info(f"4-bit quantization: {self.settings.use_4bit}")
            
            try:
                # Load tokenizer first (faster, validates model exists)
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
                
                # Get quantization config if enabled
                quantization_config = self._get_quantization_config()
                
                # Load model with official HF pattern
                logger.info("Loading model weights...")
                torch_dtype = self._resolve_torch_dtype()
                
                # Calculate available GPU memory and set max_memory for CPU offload
                max_memory = None
                device_map = self.settings.device_map
                
                if torch.cuda.is_available():
                    # Clear GPU cache first to reclaim any fragmented memory
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()
                    
                    # Allow CPU offload for modules that don't fit in GPU
                    # Set max_memory based on AVAILABLE memory, not total
                    num_gpus = torch.cuda.device_count()
                    max_memory = {}
                    for i in range(num_gpus):
                        # Get available (free) memory instead of total
                        free_mem, total_mem = torch.cuda.mem_get_info(i)
                        # Use 70% of available memory to leave headroom for activation memory
                        # If quantization is disabled, we might need even more headroom for activations in high precision
                        max_memory[i] = int(free_mem * 0.7)
                        logger.info(f"GPU {i}: {free_mem / (1024**3):.2f}GB free, allocating {max_memory[i] / (1024**3):.2f}GB max")
                    max_memory["cpu"] = "100GB"  # Allow up to 100GB CPU offload
                    logger.info(f"Max memory config: {max_memory}")
                
                # Build model loading kwargs
                model_kwargs = {
                    "revision": self.settings.model_revision,
                    "device_map": device_map,
                    "trust_remote_code": self.settings.trust_remote_code,
                    "low_cpu_mem_usage": self.settings.low_cpu_mem_usage,
                    "cache_dir": self.settings.cache_dir,
                }
                
                if max_memory is not None:
                    model_kwargs["max_memory"] = max_memory
                
                # Add either quantization config or torch_dtype (not both)
                if quantization_config is not None:
                    model_kwargs["quantization_config"] = quantization_config
                else:
                    model_kwargs["torch_dtype"] = torch_dtype
                
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.settings.model_id,
                    **model_kwargs
                )
                
                # Set to evaluation mode
                self._model.eval()
                
                # Determine primary device
                if hasattr(self._model, "hf_device_map"):
                    # Model is distributed across devices
                    devices = set(self._model.hf_device_map.values())
                    logger.info(f"Model distributed across devices: {devices}")
                    self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                else:
                    self._device = next(self._model.parameters()).device
                
                logger.info(f"Model loaded successfully. Primary device: {self._device}")
                logger.info(f"Model memory footprint: {self._get_memory_footprint()}")
                
                self._model_loaded = True
                return self._model, self._tokenizer
                
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                raise RuntimeError(f"Model loading failed: {e}") from e
    
    def _get_memory_footprint(self) -> str:
        """Get human-readable memory footprint of the model."""
        if not torch.cuda.is_available():
            return "N/A (CPU mode)"
        
        total_memory = 0
        for i in range(torch.cuda.device_count()):
            total_memory += torch.cuda.memory_allocated(i)
        
        return f"{total_memory / (1024**3):.2f} GB"
    
    @property
    def model(self) -> PreTrainedModel:
        """Get the loaded model, loading if necessary."""
        if not self._model_loaded:
            self.load_model()
        return self._model
    
    @property
    def tokenizer(self) -> PreTrainedTokenizer:
        """Get the loaded tokenizer, loading if necessary."""
        if not self._model_loaded:
            self.load_model()
        return self._tokenizer
    
    @property
    def device(self) -> torch.device:
        """Get the primary device."""
        if not self._model_loaded:
            self.load_model()
        return self._device
    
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
            if self._model is not None:
                del self._model
                self._model = None
            
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
            
            self._model_loaded = False
            
            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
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
