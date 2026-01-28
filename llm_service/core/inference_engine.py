"""
Inference Engine Module - Shared inference logic for all tasks.

Provides a unified interface for text generation using the loaded model.
Handles tokenization, generation, and output slicing following the official
Hugging Face pattern.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .config import Settings, get_settings
from .model_loader import ModelLoader, get_model_loader

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """
    Configuration for text generation.
    
    Encapsulates all generation parameters with sensible defaults.
    """
    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_return_sequences: int = 1
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for model.generate()."""
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature if self.do_sample else None,
            "top_p": self.top_p if self.do_sample else None,
            "top_k": self.top_k if self.do_sample else None,
            "repetition_penalty": self.repetition_penalty,
            "do_sample": self.do_sample,
            "num_return_sequences": self.num_return_sequences,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.eos_token_id,
        }


@dataclass
class InferenceResult:
    """
    Result of an inference operation.
    
    Attributes:
        generated_text: The generated text (prompt removed)
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        total_tokens: Total tokens processed
    """
    generated_text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "generated_text": self.generated_text,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
            }
        }


class InferenceEngine:
    """
    Shared inference engine for all tasks.
    
    Provides thread-safe text generation using the shared model instance.
    Handles the complete generation pipeline:
    1. Build chat messages
    2. Apply chat template
    3. Tokenize
    4. Generate
    5. Slice output to remove prompt
    6. Return clean generated text
    """
    
    _instance: Optional["InferenceEngine"] = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False
    
    def __new__(cls, *args, **kwargs) -> "InferenceEngine":
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        model_loader: Optional[ModelLoader] = None,
        settings: Optional[Settings] = None
    ) -> None:
        """
        Initialize the inference engine.
        
        Args:
            model_loader: Model loader instance. If None, uses global instance.
            settings: Application settings. If None, uses default settings.
        """
        if InferenceEngine._initialized:
            return
            
        with InferenceEngine._lock:
            if InferenceEngine._initialized:
                return
            
            self.settings = settings or get_settings()
            self.model_loader = model_loader or get_model_loader()
            self._inference_lock = threading.Lock()
            
            InferenceEngine._initialized = True
    
    @property
    def model(self) -> PreTrainedModel:
        """Get the loaded model."""
        return self.model_loader.model
    
    @property
    def tokenizer(self) -> PreTrainedTokenizer:
        """Get the loaded tokenizer."""
        return self.model_loader.tokenizer
    
    def get_device(self) -> torch.device:
        """
        Get the device for input tensors.
        
        For quantized models with device_map="auto", the model may be 
        distributed across devices. This method reliably gets the 
        correct device for input tensors.
        
        Returns:
            torch.device: The device to use for inputs
        """
        # For distributed models, use the device of the input embeddings
        if hasattr(self.model, 'get_input_embeddings'):
            embed = self.model.get_input_embeddings()
            if embed is not None:
                return next(embed.parameters()).device
        
        # Fallback: Use model's device attribute if available
        if hasattr(self.model, 'device'):
            return self.model.device
        
        # Fallback: Use first parameter's device
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            pass
        
        # Final fallback: Use model_loader's device
        return self.model_loader.device
    
    def build_messages(
        self,
        system_message: str,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        Build chat messages in the standard format.
        
        Args:
            system_message: System instruction defining role and constraints
            user_message: User's task-specific input
            history: Optional conversation history
            
        Returns:
            List of message dictionaries in chat format
        """
        messages = [{"role": "system", "content": system_message}]
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": user_message})
        
        return messages
    
    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        **kwargs
    ) -> str:
        """
        Apply the tokenizer's chat template to messages.
        
        Args:
            messages: List of message dictionaries
            add_generation_prompt: Whether to add the generation prompt
            **kwargs: Additional arguments to pass to the template (e.g., enable_thinking)
            
        Returns:
            Formatted prompt string
        """
        # Use tokenizer.apply_chat_template as required
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs
        )
        return formatted
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        chat_template_params: Optional[Dict[str, Any]] = None
    ) -> InferenceResult:
        """
        Generate text from chat messages.
        
        This is the main entry point for text generation. It:
        1. Applies the chat template
        2. Tokenizes the input
        3. Generates new tokens
        4. Slices output to remove the prompt
        5. Returns clean generated text
        
        Args:
            messages: Chat messages in standard format
            config: Generation configuration
            chat_template_params: Optional parameters for chat template (e.g. enable_thinking)
            
        Returns:
            InferenceResult with generated text and token counts
            
        Raises:
            ValueError: If input exceeds maximum length
            RuntimeError: If generation fails
        """
        config = config or self._get_default_config()
        chat_template_params = chat_template_params or {}
        
        # Apply chat template
        prompt = self.apply_chat_template(messages, **chat_template_params)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.settings.max_input_length
        )
        
        input_length = inputs["input_ids"].shape[1]
        
        # Validate input length
        if input_length >= self.settings.max_input_length:
            raise ValueError(
                f"Input length ({input_length}) exceeds maximum "
                f"({self.settings.max_input_length})"
            )
        
        # Move to device
        device = self.get_device()
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Set token IDs in config
        config.pad_token_id = self.tokenizer.pad_token_id
        config.eos_token_id = self.tokenizer.eos_token_id
        
        logger.debug(f"Generating with input length: {input_length}")
        
        # Create transformers GenerationConfig to avoid deprecation warnings
        from transformers import GenerationConfig as HfGenerationConfig
        
        # Convert local config to transformer's GenerationConfig
        # Filter out None values to let HfGenerationConfig use its defaults or handle them
        gen_kwargs = {
            "max_new_tokens": config.max_new_tokens,
            "repetition_penalty": config.repetition_penalty,
            "do_sample": config.do_sample,
            "num_return_sequences": config.num_return_sequences,
            "pad_token_id": config.pad_token_id,
            "eos_token_id": config.eos_token_id,
        }
        
        if config.do_sample:
            gen_kwargs["temperature"] = config.temperature
            gen_kwargs["top_p"] = config.top_p
            gen_kwargs["top_k"] = config.top_k
            
        hf_gen_config = HfGenerationConfig(**gen_kwargs)
        
        # Generate with inference mode for efficiency
        # Use autocast to handle FP8 weights that need casting to bfloat16 during compute
        with torch.inference_mode():
            with self._inference_lock:  # Serialize GPU access
                with torch.autocast(device_type="cuda", dtype=self.model.dtype):
                    outputs = self.model.generate(
                        **inputs,
                        generation_config=hf_gen_config
                    )
        
        # Slice generated tokens to remove the prompt (official HF pattern)
        generated_ids = outputs[0][input_length:]
        output_length = len(generated_ids)
        
        # Decode only the new tokens
        generated_text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        logger.debug(f"Generated {output_length} new tokens")
        
        return InferenceResult(
            generated_text=generated_text.strip(),
            input_tokens=input_length,
            output_tokens=output_length,
            total_tokens=input_length + output_length
        )
    
    def generate_from_prompt(
        self,
        system_message: str,
        user_message: str,
        config: Optional[GenerationConfig] = None,
        history: Optional[List[Dict[str, str]]] = None,
        chat_template_params: Optional[Dict[str, Any]] = None
    ) -> InferenceResult:
        """
        Convenience method to generate from system and user messages.
        
        Args:
            system_message: System instruction
            user_message: User input
            config: Generation configuration
            history: Optional conversation history
            chat_template_params: Optional parameters for chat template
            
        Returns:
            InferenceResult with generated text
        """
        messages = self.build_messages(system_message, user_message, history)
        return self.generate(messages, config, chat_template_params)
    
    def _get_default_config(self) -> GenerationConfig:
        """Get default generation config from settings."""
        return GenerationConfig(
            max_new_tokens=self.settings.default_max_new_tokens,
            temperature=self.settings.default_temperature,
            top_p=self.settings.default_top_p,
            top_k=self.settings.default_top_k,
            repetition_penalty=self.settings.default_repetition_penalty,
        )
    
    # =========================================================================
    # GLM-4 Function Calling Support
    # =========================================================================
    
    def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: List["ToolDefinition"],
        config: Optional[GenerationConfig] = None,
        max_tool_calls: int = 5,
        chat_template_params: Optional[Dict[str, Any]] = None
    ) -> "ToolCallResult":
        """
        Generate with function calling support for GLM-4.
        
        GLM-4 can call multiple tools in sequence. This method:
        1. Adds tool definitions to system prompt
        2. Generates response
        3. Parses any function calls
        4. Returns structured result
        
        Args:
            messages: Chat messages (system prompt will have tools added)
            tools: List of ToolDefinition objects
            config: Generation configuration
            max_tool_calls: Maximum number of tool calls allowed
            chat_template_params: Optional parameters for chat template
            
        Returns:
            ToolCallResult with parsed response and any function calls
        """
        from .glm4_tools import (
            ToolDefinition, 
            build_tools_system_prompt,
            parse_multiple_function_calls,
            FunctionCall
        )
        
        config = config or self._get_default_config()
        
        # Modify system message to include tool definitions
        enhanced_messages = []
        for msg in messages:
            if msg["role"] == "system":
                enhanced_content = build_tools_system_prompt(
                    tools, 
                    msg.get("content", "")
                )
                enhanced_messages.append({
                    "role": "system",
                    "content": enhanced_content
                })
            else:
                enhanced_messages.append(msg)
        
        # Generate response
        result = self.generate(enhanced_messages, config, chat_template_params)
        
        # Parse any function calls from the response
        function_calls = parse_multiple_function_calls(result.generated_text)
        
        # Extract non-function-call text
        response_text = result.generated_text
        for fc in function_calls:
            # Remove function call from response text
            pattern = f"{fc.name}\n" + re.escape(json.dumps(fc.arguments))
            response_text = re.sub(pattern, "", response_text, count=1)
        response_text = response_text.strip()
        
        return ToolCallResult(
            text_response=response_text,
            function_calls=function_calls,
            raw_response=result.generated_text,
            usage={
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "total_tokens": result.total_tokens
            }
        )
    
    def add_observation(
        self,
        messages: List[Dict[str, Any]],
        function_name: str,
        result: Any
    ) -> List[Dict[str, Any]]:
        """
        Add a function result (observation) to the conversation.
        
        GLM-4 uses the "observation" role for function results.
        
        Args:
            messages: Current message list
            function_name: Name of the function that was called
            result: Result from the function execution
            
        Returns:
            Updated message list with observation added
        """
        messages = messages.copy()
        
        # First add the function call as assistant message
        if isinstance(result, str):
            content = result
        else:
            content = json.dumps(result, ensure_ascii=False)
        
        # Add observation
        messages.append({
            "role": "observation",
            "content": content
        })
        
        return messages


@dataclass
class ToolCallResult:
    """
    Result from a generation with tool calling.
    
    Attributes:
        text_response: Non-function-call text from the response
        function_calls: List of function calls made by the model
        raw_response: Original raw response text
        usage: Token usage statistics
    """
    text_response: str
    function_calls: List["FunctionCall"]
    raw_response: str
    usage: Dict[str, int]
    
    @property
    def has_function_calls(self) -> bool:
        """Check if the response contains function calls."""
        return len(self.function_calls) > 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text_response": self.text_response,
            "function_calls": [
                {"name": fc.name, "arguments": fc.arguments}
                for fc in self.function_calls
            ],
            "raw_response": self.raw_response,
            "usage": self.usage
        }


# Import json and re for the new methods
import json
import re


# Module-level singleton accessor
_inference_engine: Optional[InferenceEngine] = None


def get_inference_engine(
    model_loader: Optional[ModelLoader] = None,
    settings: Optional[Settings] = None
) -> InferenceEngine:
    """
    Get the global inference engine instance.
    
    Args:
        model_loader: Optional model loader override
        settings: Optional settings override
        
    Returns:
        InferenceEngine: Singleton inference engine instance
    """
    global _inference_engine
    if _inference_engine is None:
        _inference_engine = InferenceEngine(model_loader, settings)
    return _inference_engine
