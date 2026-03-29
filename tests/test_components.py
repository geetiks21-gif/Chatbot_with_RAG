"""
============================================================
AI Agent MVP - Test Suite
============================================================
Basic tests for core components
============================================================
"""

import pytest
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================
# Test: Security Module
# ============================================================

class TestSecurity:
    """Test security components"""
    
    def test_rate_limiter_allows_initial_request(self):
        """Rate limiter should allow first request"""
        from core.security import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=10)
        result = limiter.check("test_user")
        
        assert result.allowed is True
        assert result.remaining == 9
    
    def test_rate_limiter_blocks_when_exceeded(self):
        """Rate limiter should block after limit exceeded"""
        from core.security import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=3)
        
        # Use up all requests
        for _ in range(3):
            limiter.check("test_user")
        
        # Next should be blocked
        result = limiter.check("test_user")
        
        assert result.allowed is False
        assert result.remaining == 0
    
    def test_input_validator_accepts_valid_input(self):
        """Validator should accept valid input"""
        from core.security import InputValidator
        
        validator = InputValidator(max_length=1000)
        result = validator.validate("Hello, how are you?")
        
        assert result.valid is True
        assert result.sanitized_input == "Hello, how are you?"
        assert len(result.violations) == 0
    
    def test_input_validator_rejects_long_input(self):
        """Validator should reject input that's too long"""
        from core.security import InputValidator
        
        validator = InputValidator(max_length=10)
        result = validator.validate("This is a very long input string")
        
        assert result.valid is False
        assert "too long" in result.violations[0].lower()
    
    def test_input_validator_sanitizes_html(self):
        """Validator should strip HTML by default"""
        from core.security import InputValidator
        
        validator = InputValidator()
        result = validator.validate("Hello <script>alert('xss')</script> world")
        
        # Script tag should be removed
        assert "<script>" not in result.sanitized_input


# ============================================================
# Test: Handlers
# ============================================================

class TestHandlers:
    """Test handler components"""
    
    def test_handler_registry_registers_handler(self):
        """Registry should register handlers"""
        from handlers.base_handler import HandlerRegistry, BaseHandler, HandlerResult
        
        class TestHandler(BaseHandler):
            name = "test_handler"
            keywords = ["test"]
            
            def handle(self, query, context=None):
                return HandlerResult(handled=True, response="Test response")
        
        registry = HandlerRegistry()
        registry.register(TestHandler())
        
        assert len(registry.list_handlers()) == 1
        assert registry.get_handler("test_handler") is not None
    
    def test_handler_matches_keywords(self):
        """Handler should match on keywords"""
        from handlers.example_handler import PerformanceHandler
        
        handler = PerformanceHandler()
        
        matches, confidence = handler.matches("show me performance metrics")
        
        assert matches is True
        assert confidence > 0
    
    def test_handler_matches_patterns(self):
        """Handler should match on regex patterns"""
        from handlers.example_handler import PerformanceHandler
        
        handler = PerformanceHandler()
        
        matches, confidence = handler.matches("what is the p95 response time?")
        
        assert matches is True
        assert confidence == 1.0  # Pattern matches have full confidence
    
    def test_fallback_handler_always_matches(self):
        """Fallback handler should match any query"""
        from handlers.base_handler import FallbackHandler
        
        handler = FallbackHandler()
        
        matches, confidence = handler.matches("random gibberish query")
        
        assert matches is True
        assert confidence < 0.5  # Low confidence


# ============================================================
# Test: Vector Store
# ============================================================

class TestVectorStore:
    """Test vector store components"""
    
    def test_chunk_text_splits_correctly(self):
        """Text chunker should split text into overlapping chunks"""
        from core.vector_store import chunk_text
        
        text = "A" * 500 + "\n\n" + "B" * 500 + "\n\n" + "C" * 500
        
        chunks = chunk_text(text, chunk_size=600, overlap=100)
        
        assert len(chunks) >= 2
        # Check overlap exists
        assert any(c for c in chunks if "A" in c and "B" in c) or len(chunks) > 2
    
    def test_chunk_text_handles_short_text(self):
        """Text chunker should handle text shorter than chunk size"""
        from core.vector_store import chunk_text
        
        text = "Short text"
        chunks = chunk_text(text, chunk_size=1000)
        
        assert len(chunks) == 1
        assert chunks[0] == "Short text"


# ============================================================
# Test: Data Loader
# ============================================================

class TestDataLoader:
    """Test data loader components"""
    
    def test_flatten_json(self):
        """JSON flattener should flatten nested structures"""
        from storage.data_loader import flatten_json
        
        nested = {
            "a": 1,
            "b": {
                "c": 2,
                "d": {
                    "e": 3
                }
            }
        }
        
        flat = flatten_json(nested)
        
        assert flat["a"] == 1
        assert flat["b.c"] == 2
        assert flat["b.d.e"] == 3
    
    def test_filter_data(self):
        """Data filter should filter correctly"""
        from storage.data_loader import filter_data
        
        data = [
            {"name": "Alice", "age": 30},
            {"name": "Bob", "age": 25},
            {"name": "Charlie", "age": 30},
        ]
        
        filtered = filter_data(data, {"age": 30})
        
        assert len(filtered) == 2
        assert all(item["age"] == 30 for item in filtered)


# ============================================================
# Test: LLM Client (Mock)
# ============================================================

class TestLLMClient:
    """Test LLM client components (without actual API calls)"""
    
    def test_create_messages_helper(self):
        """Message creation helper should format correctly"""
        from core.llm_client import create_messages
        
        messages = create_messages(
            user_input="Hello",
            system_prompt="You are helpful",
            history=[{"role": "user", "content": "Previous"}]
        )
        
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "Previous"
        assert messages[2]["role"] == "user"
        assert messages[2]["content"] == "Hello"


# ============================================================
# Run Tests
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
