"""Quick test of LLM client"""
import sys
import yaml
sys.path.insert(0, '.')

from core.llm_client import LLMClient


def load_config(config_path: str = "config/settings.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

print("=" * 50)
print("LLM CLIENT TEST")
print("=" * 50)

# Load config
config = load_config()
llm_config = config.get('llm', {})

print(f"\n[1] LLM Config:")
print(f"    Provider: {llm_config.get('provider')}")
print(f"    Enabled: {llm_config.get('enabled')}")

# Initialize client
print(f"\n[2] Initializing LLM Client...")
try:
    client = LLMClient(llm_config)
    print(f"    ✅ Client initialized with provider: {client.provider_name}")
except Exception as e:
    print(f"    ❌ Failed to initialize: {e}")
    sys.exit(1)

# Test generate
print(f"\n[3] Testing generate()...")
try:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say 'Hello World' and nothing else."}
    ]
    response = client.generate(messages)
    print(f"    ✅ Response received!")
    print(f"    Content: {response.content}")
    print(f"    Model: {response.model}")
    print(f"    Tokens: {response.tokens_used}")
    print(f"    Latency: {response.latency_ms:.0f}ms")
except Exception as e:
    print(f"    ❌ Generate failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 50)
print("TEST COMPLETE")
print("=" * 50)
