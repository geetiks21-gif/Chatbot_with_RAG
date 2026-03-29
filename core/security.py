"""
============================================================
AI Agent MVP - Security Module
============================================================
Handles: Rate limiting, Input validation, Authentication
============================================================
"""

import re
import time
import hashlib
import logging
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from collections import defaultdict
from functools import wraps

logger = logging.getLogger(__name__)


@dataclass
class RateLimitResult:
    """Result of rate limit check"""
    allowed: bool
    remaining: int
    reset_time: float
    message: str = ""


@dataclass  
class ValidationResult:
    """Result of input validation"""
    valid: bool
    sanitized_input: str
    violations: List[str] = field(default_factory=list)


class RateLimiter:
    """
    Token bucket rate limiter
    
    Supports:
    - Per-user rate limiting
    - Global rate limiting
    - Sliding window algorithm
    
    Usage:
        limiter = RateLimiter(requests_per_minute=30)
        result = limiter.check("user_123")
        if result.allowed:
            # Process request
        else:
            # Rate limited
    """
    
    def __init__(
        self,
        requests_per_minute: int = 30,
        requests_per_hour: int = 500,
        burst_size: int = 10
    ):
        """
        Initialize rate limiter
        
        Args:
            requests_per_minute: Max requests per minute per user
            requests_per_hour: Max requests per hour per user
            burst_size: Allow burst of requests
        """
        self.rpm = requests_per_minute
        self.rph = requests_per_hour
        self.burst_size = burst_size
        
        # Track requests per user
        self._minute_buckets: Dict[str, List[float]] = defaultdict(list)
        self._hour_buckets: Dict[str, List[float]] = defaultdict(list)
    
    def check(self, user_id: str = "default") -> RateLimitResult:
        """
        Check if request is allowed for user
        
        Args:
            user_id: User identifier
            
        Returns:
            RateLimitResult with allowed status and info
        """
        now = time.time()
        minute_ago = now - 60
        hour_ago = now - 3600
        
        # Clean old entries
        self._minute_buckets[user_id] = [
            t for t in self._minute_buckets[user_id] if t > minute_ago
        ]
        self._hour_buckets[user_id] = [
            t for t in self._hour_buckets[user_id] if t > hour_ago
        ]
        
        # Check minute limit
        minute_count = len(self._minute_buckets[user_id])
        if minute_count >= self.rpm:
            oldest = min(self._minute_buckets[user_id]) if self._minute_buckets[user_id] else now
            reset_time = oldest + 60
            return RateLimitResult(
                allowed=False,
                remaining=0,
                reset_time=reset_time,
                message=f"Rate limit exceeded. Try again in {int(reset_time - now)} seconds."
            )
        
        # Check hour limit
        hour_count = len(self._hour_buckets[user_id])
        if hour_count >= self.rph:
            oldest = min(self._hour_buckets[user_id]) if self._hour_buckets[user_id] else now
            reset_time = oldest + 3600
            return RateLimitResult(
                allowed=False,
                remaining=0,
                reset_time=reset_time,
                message=f"Hourly limit exceeded. Try again in {int((reset_time - now) / 60)} minutes."
            )
        
        # Allow and record
        self._minute_buckets[user_id].append(now)
        self._hour_buckets[user_id].append(now)
        
        return RateLimitResult(
            allowed=True,
            remaining=self.rpm - minute_count - 1,
            reset_time=now + 60
        )
    
    def reset(self, user_id: str = None):
        """Reset rate limits for user or all users"""
        if user_id:
            self._minute_buckets[user_id] = []
            self._hour_buckets[user_id] = []
        else:
            self._minute_buckets.clear()
            self._hour_buckets.clear()


class InputValidator:
    """
    Input validation and sanitization
    
    Validates:
    - Input length
    - Prohibited patterns (SQL injection, XSS, etc.)
    - Content filtering
    
    Usage:
        validator = InputValidator(max_length=5000)
        result = validator.validate(user_input)
        if result.valid:
            safe_input = result.sanitized_input
    """
    
    # Common attack patterns
    DEFAULT_BLOCKED_PATTERNS = [
        # SQL Injection
        r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|UNION|ALTER|CREATE)\b.*\b(FROM|INTO|WHERE|TABLE)\b)",
        # Script injection
        r"<script[^>]*>.*?</script>",
        r"javascript:",
        r"on\w+\s*=",
        # Command injection
        r"[;&|`$]",
        r"\b(rm|del|format|shutdown|reboot)\b.*[-/]",
    ]
    
    def __init__(
        self,
        max_length: int = 5000,
        min_length: int = 1,
        blocked_patterns: Optional[List[str]] = None,
        allow_html: bool = False
    ):
        """
        Initialize validator
        
        Args:
            max_length: Maximum input length
            min_length: Minimum input length
            blocked_patterns: Custom regex patterns to block
            allow_html: Allow HTML in input
        """
        self.max_length = max_length
        self.min_length = min_length
        self.blocked_patterns = blocked_patterns or self.DEFAULT_BLOCKED_PATTERNS
        self.allow_html = allow_html
        
        # Compile patterns
        self._compiled_patterns = [
            re.compile(p, re.IGNORECASE | re.DOTALL)
            for p in self.blocked_patterns
        ]
    
    def validate(self, input_text: str) -> ValidationResult:
        """
        Validate and sanitize input
        
        Args:
            input_text: Raw user input
            
        Returns:
            ValidationResult with validation status and sanitized input
        """
        violations = []
        sanitized = input_text
        
        # Check length
        if len(input_text) < self.min_length:
            violations.append(f"Input too short (min: {self.min_length})")
        
        if len(input_text) > self.max_length:
            violations.append(f"Input too long (max: {self.max_length})")
            sanitized = input_text[:self.max_length]
        
        # Check blocked patterns
        for pattern in self._compiled_patterns:
            if pattern.search(sanitized):
                violations.append(f"Blocked pattern detected")
                # Remove matched content
                sanitized = pattern.sub("[REMOVED]", sanitized)
        
        # HTML sanitization
        if not self.allow_html:
            sanitized = self._strip_html(sanitized)
        
        # Normalize whitespace
        sanitized = " ".join(sanitized.split())
        
        return ValidationResult(
            valid=len(violations) == 0,
            sanitized_input=sanitized,
            violations=violations
        )
    
    def _strip_html(self, text: str) -> str:
        """Remove HTML tags from text"""
        clean = re.sub(r'<[^>]+>', '', text)
        return clean


class SecurityManager:
    """
    Central security manager combining rate limiting and validation
    
    Usage:
        security = SecurityManager(config)
        
        # Check rate limit
        if not security.check_rate_limit("user_123").allowed:
            return "Rate limited"
        
        # Validate input
        result = security.validate_input(user_input)
        if not result.valid:
            return f"Invalid: {result.violations}"
        
        # Process with sanitized input
        process(result.sanitized_input)
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize security manager
        
        Args:
            config: Security configuration with:
                - rate_limit: Rate limiting settings
                - validation: Input validation settings
                - authentication: Auth settings
        """
        config = config or {}
        
        # Initialize rate limiter
        rate_config = config.get("rate_limit", {})
        self.rate_limiter = RateLimiter(
            requests_per_minute=rate_config.get("requests_per_minute", 30),
            requests_per_hour=rate_config.get("requests_per_hour", 500),
            burst_size=rate_config.get("burst_size", 10)
        )
        
        # Initialize validator
        validation_config = config.get("validation", {})
        self.validator = InputValidator(
            max_length=validation_config.get("max_input_length", 5000),
            min_length=validation_config.get("min_input_length", 1),
            blocked_patterns=validation_config.get("blocked_patterns"),
            allow_html=validation_config.get("allow_html", False)
        )
        
        # API key validation
        self.api_keys = set(config.get("api_keys", []))
        self.require_auth = config.get("require_authentication", False)
        
        logger.info("Initialized SecurityManager")
    
    def check_rate_limit(self, user_id: str = "default") -> RateLimitResult:
        """Check rate limit for user"""
        return self.rate_limiter.check(user_id)
    
    def validate_input(self, input_text: str) -> ValidationResult:
        """Validate and sanitize input"""
        return self.validator.validate(input_text)
    
    def authenticate(self, api_key: Optional[str] = None) -> bool:
        """
        Authenticate request
        
        Args:
            api_key: API key to validate
            
        Returns:
            True if authenticated
        """
        if not self.require_auth:
            return True
        
        if not api_key:
            return False
        
        # Hash for comparison (in production, store hashed keys)
        return api_key in self.api_keys
    
    def add_api_key(self, api_key: str):
        """Add valid API key"""
        self.api_keys.add(api_key)
    
    def remove_api_key(self, api_key: str):
        """Remove API key"""
        self.api_keys.discard(api_key)
    
    def secure_process(
        self,
        func: Callable,
        input_text: str,
        user_id: str = "default",
        api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Securely process a function with all checks
        
        Args:
            func: Function to execute
            input_text: User input
            user_id: User identifier
            api_key: Optional API key
            
        Returns:
            Dict with result or error
        """
        # Check authentication
        if not self.authenticate(api_key):
            return {"error": "Authentication failed", "code": 401}
        
        # Check rate limit
        rate_result = self.check_rate_limit(user_id)
        if not rate_result.allowed:
            return {
                "error": rate_result.message,
                "code": 429,
                "retry_after": rate_result.reset_time - time.time()
            }
        
        # Validate input
        validation = self.validate_input(input_text)
        if not validation.valid:
            return {
                "error": f"Invalid input: {', '.join(validation.violations)}",
                "code": 400
            }
        
        # Execute function with sanitized input
        try:
            result = func(validation.sanitized_input)
            return {"result": result, "code": 200}
        except Exception as e:
            logger.error(f"Error in secure_process: {e}")
            return {"error": "Internal error", "code": 500}


def rate_limited(requests_per_minute: int = 30):
    """
    Decorator for rate limiting functions
    
    Usage:
        @rate_limited(requests_per_minute=10)
        def my_function(user_id, data):
            ...
    """
    limiter = RateLimiter(requests_per_minute=requests_per_minute)
    
    def decorator(func):
        @wraps(func)
        def wrapper(user_id: str = "default", *args, **kwargs):
            result = limiter.check(user_id)
            if not result.allowed:
                raise Exception(result.message)
            return func(user_id, *args, **kwargs)
        return wrapper
    return decorator


def validated(max_length: int = 5000):
    """
    Decorator for input validation
    
    Usage:
        @validated(max_length=1000)
        def my_function(input_text):
            ...
    """
    validator = InputValidator(max_length=max_length)
    
    def decorator(func):
        @wraps(func)
        def wrapper(input_text: str, *args, **kwargs):
            result = validator.validate(input_text)
            if not result.valid:
                raise ValueError(f"Invalid input: {', '.join(result.violations)}")
            return func(result.sanitized_input, *args, **kwargs)
        return wrapper
    return decorator


# ============================================================
# Convenience Functions
# ============================================================

def create_security_manager_from_yaml(yaml_path: str) -> SecurityManager:
    """
    Create SecurityManager from YAML configuration file
    
    Args:
        yaml_path: Path to settings.yaml file
        
    Returns:
        Configured SecurityManager instance
    """
    import yaml
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return SecurityManager(config.get("security", {}))


def generate_api_key(prefix: str = "ak") -> str:
    """Generate a random API key"""
    import secrets
    random_bytes = secrets.token_hex(16)
    return f"{prefix}_{random_bytes}"


def hash_api_key(api_key: str) -> str:
    """Hash an API key for storage"""
    return hashlib.sha256(api_key.encode()).hexdigest()
