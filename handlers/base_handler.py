"""
============================================================
AI Agent MVP - Base Handler
============================================================
Abstract base class for creating custom query handlers
============================================================
"""

import re
import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class HandlerPriority(Enum):
    """Handler priority levels"""
    LOW = 1
    NORMAL = 5
    HIGH = 10
    CRITICAL = 20


@dataclass
class HandlerResult:
    """Result from a handler"""
    handled: bool
    response: Optional[str] = None
    data: Optional[Any] = None
    handler_name: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    should_continue: bool = False  # Allow other handlers to also process


class BaseHandler(ABC):
    """
    Base class for query handlers
    
    Extend this class to create custom handlers for specific:
    - Query types (performance, QA, automation, etc.)
    - Data sources
    - Response formats
    
    Usage:
        class MyHandler(BaseHandler):
            name = "my_handler"
            patterns = [r"my query pattern"]
            
            def handle(self, query, context):
                return HandlerResult(handled=True, response="My response")
        
        registry = HandlerRegistry()
        registry.register(MyHandler())
    """
    
    # Handler identification
    name: str = "base_handler"
    description: str = "Base handler - extend this class"
    
    # Query patterns that trigger this handler (regex)
    patterns: List[str] = []
    
    # Keywords that trigger this handler
    keywords: List[str] = []
    
    # Handler priority
    priority: HandlerPriority = HandlerPriority.NORMAL
    
    # Is this handler enabled?
    enabled: bool = True
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize handler
        
        Args:
            config: Handler-specific configuration
        """
        self.config = config or {}
        self._compiled_patterns = [
            re.compile(p, re.IGNORECASE) 
            for p in self.patterns
        ]
    
    def matches(self, query: str) -> Tuple[bool, float]:
        """
        Check if this handler should process the query
        
        Args:
            query: User query
            
        Returns:
            Tuple of (matches, confidence)
        """
        if not self.enabled:
            return False, 0.0
        
        query_lower = query.lower()
        
        # Check patterns first (highest confidence)
        for pattern in self._compiled_patterns:
            if pattern.search(query):
                return True, 1.0
        
        # Check keywords (medium confidence)
        keyword_matches = sum(1 for kw in self.keywords if kw.lower() in query_lower)
        if keyword_matches > 0:
            confidence = min(keyword_matches / max(len(self.keywords), 1), 1.0)
            return True, confidence * 0.8
        
        return False, 0.0
    
    @abstractmethod
    def handle(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> HandlerResult:
        """
        Process the query
        
        Args:
            query: User query
            context: Additional context (chat history, user info, etc.)
            
        Returns:
            HandlerResult with response
        """
        pass
    
    def pre_process(self, query: str) -> str:
        """
        Pre-process query before handling
        Override for custom preprocessing
        
        Args:
            query: Raw query
            
        Returns:
            Processed query
        """
        return query.strip()
    
    def post_process(self, result: HandlerResult) -> HandlerResult:
        """
        Post-process result before returning
        Override for custom postprocessing
        
        Args:
            result: Handler result
            
        Returns:
            Processed result
        """
        return result
    
    def extract_entities(self, query: str) -> Dict[str, Any]:
        """
        Extract entities from query
        Override for custom entity extraction
        
        Args:
            query: User query
            
        Returns:
            Dict of extracted entities
        """
        return {}
    
    def get_info(self) -> Dict[str, Any]:
        """Get handler information"""
        return {
            "name": self.name,
            "description": self.description,
            "patterns": self.patterns,
            "keywords": self.keywords,
            "priority": self.priority.name,
            "enabled": self.enabled
        }


class HandlerRegistry:
    """
    Registry for managing multiple handlers
    
    Usage:
        registry = HandlerRegistry()
        registry.register(MyHandler1())
        registry.register(MyHandler2())
        
        result = registry.process("user query")
    """
    
    def __init__(self):
        """Initialize handler registry"""
        self._handlers: List[BaseHandler] = []
        self._handlers_by_name: Dict[str, BaseHandler] = {}
    
    def register(self, handler: BaseHandler):
        """
        Register a handler
        
        Args:
            handler: Handler instance to register
        """
        self._handlers.append(handler)
        self._handlers_by_name[handler.name] = handler
        
        # Sort by priority (highest first)
        self._handlers.sort(key=lambda h: h.priority.value, reverse=True)
        
        logger.info(f"Registered handler: {handler.name} (priority: {handler.priority.name})")
    
    def unregister(self, name: str):
        """
        Unregister a handler by name
        
        Args:
            name: Handler name
        """
        if name in self._handlers_by_name:
            handler = self._handlers_by_name[name]
            self._handlers.remove(handler)
            del self._handlers_by_name[name]
            logger.info(f"Unregistered handler: {name}")
    
    def get_handler(self, name: str) -> Optional[BaseHandler]:
        """Get handler by name"""
        return self._handlers_by_name.get(name)
    
    def enable_handler(self, name: str):
        """Enable a handler"""
        if name in self._handlers_by_name:
            self._handlers_by_name[name].enabled = True
    
    def disable_handler(self, name: str):
        """Disable a handler"""
        if name in self._handlers_by_name:
            self._handlers_by_name[name].enabled = False
    
    def process(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        allow_multiple: bool = False
    ) -> List[HandlerResult]:
        """
        Process query through registered handlers
        
        Args:
            query: User query
            context: Additional context
            allow_multiple: Allow multiple handlers to process
            
        Returns:
            List of HandlerResults (usually just one unless allow_multiple)
        """
        results = []
        
        # Find matching handlers
        matching = []
        for handler in self._handlers:
            matches, confidence = handler.matches(query)
            if matches:
                matching.append((handler, confidence))
        
        if not matching:
            logger.debug(f"No handlers matched query: {query[:50]}...")
            return results
        
        # Sort by confidence (highest first)
        matching.sort(key=lambda x: x[1], reverse=True)
        
        # Process through handlers
        for handler, confidence in matching:
            try:
                # Pre-process
                processed_query = handler.pre_process(query)
                
                # Handle
                result = handler.handle(processed_query, context)
                result.handler_name = handler.name
                result.confidence = confidence
                
                # Post-process
                result = handler.post_process(result)
                
                if result.handled:
                    results.append(result)
                    
                    # Stop if handler doesn't allow continuation
                    if not result.should_continue and not allow_multiple:
                        break
                        
            except Exception as e:
                logger.error(f"Handler {handler.name} failed: {e}")
                continue
        
        return results
    
    def list_handlers(self) -> List[Dict[str, Any]]:
        """List all registered handlers"""
        return [h.get_info() for h in self._handlers]
    
    def get_matching_handlers(self, query: str) -> List[Tuple[str, float]]:
        """
        Get handlers that would match a query
        
        Args:
            query: Test query
            
        Returns:
            List of (handler_name, confidence) tuples
        """
        matches = []
        for handler in self._handlers:
            is_match, confidence = handler.matches(query)
            if is_match:
                matches.append((handler.name, confidence))
        return matches


class CompositeHandler(BaseHandler):
    """
    Handler that combines multiple sub-handlers
    
    Useful for creating handler groups or fallback chains.
    """
    
    name = "composite_handler"
    description = "Composite handler combining multiple handlers"
    
    def __init__(
        self,
        handlers: List[BaseHandler],
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize composite handler
        
        Args:
            handlers: List of sub-handlers
            config: Configuration
        """
        super().__init__(config)
        self.sub_handlers = handlers
        self._registry = HandlerRegistry()
        
        for handler in handlers:
            self._registry.register(handler)
    
    def matches(self, query: str) -> Tuple[bool, float]:
        """Check if any sub-handler matches"""
        for handler in self.sub_handlers:
            is_match, confidence = handler.matches(query)
            if is_match:
                return True, confidence
        return False, 0.0
    
    def handle(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> HandlerResult:
        """Process through sub-handlers"""
        results = self._registry.process(query, context)
        
        if results:
            return results[0]
        
        return HandlerResult(handled=False)


class FallbackHandler(BaseHandler):
    """
    Default handler when no other handlers match
    
    Always matches with low confidence.
    Sets handled=False so the LLM/RAG pipeline will be used.
    """
    
    name = "fallback_handler"
    description = "Fallback handler for unmatched queries"
    priority = HandlerPriority.LOW
    
    def __init__(
        self,
        fallback_message: str = "I'm not sure how to help with that. Could you rephrase your question?",
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(config)
        self.fallback_message = fallback_message
    
    def matches(self, query: str) -> Tuple[bool, float]:
        """Always matches with low confidence"""
        return True, 0.1
    
    def handle(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> HandlerResult:
        """
        Return handled=False so the query goes to LLM/RAG.
        The fallback_message is only used if LLM is not available.
        """
        return HandlerResult(
            handled=False,  # Let LLM/RAG handle this
            response=self.fallback_message,  # Only used if LLM fails
            data={"use_llm": True},  # Indicate LLM should be used
            metadata={"fallback": True}
        )
