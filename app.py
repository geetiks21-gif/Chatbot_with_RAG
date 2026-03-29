"""
============================================================
AI Agent MVP - Main Application
============================================================
Streamlit-based chatbot interface with customizable features
============================================================

Usage:
    streamlit run app.py
    
    Or with custom config:
    streamlit run app.py -- --config config/custom_settings.yaml
"""

import os
import sys
import time
import yaml
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

import streamlit as st

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from core import LLMClient, VectorStore, RAGEngine, SecurityManager
from storage import DataLoader
from handlers import HandlerRegistry
from handlers.base_handler import FallbackHandler

# ============================================================
# Configuration
# ============================================================

def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_prompts(prompts_path: str = "config/prompts.yaml") -> Dict[str, Any]:
    """Load prompts from YAML file"""
    with open(prompts_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ============================================================
# Logging Setup
# ============================================================

def setup_logging(config: Dict[str, Any]):
    """Configure logging"""
    log_level = config.get("logging", {}).get("level", "INFO")
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format=log_format
    )
    
    return logging.getLogger(__name__)


# ============================================================
# Session State Initialization
# ============================================================

def init_session_state(config: Dict[str, Any], prompts: Dict[str, Any]):
    """Initialize Streamlit session state"""
    
    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # User session
    if "user_id" not in st.session_state:
        st.session_state.user_id = f"user_{int(time.time())}"
    
    # Configuration
    if "config" not in st.session_state:
        st.session_state.config = config
    
    if "prompts" not in st.session_state:
        st.session_state.prompts = prompts
    
    # Components (lazy initialization)
    if "components_initialized" not in st.session_state:
        st.session_state.components_initialized = False


@st.cache_resource
def init_components(config: Dict[str, Any]):
    """Initialize AI components (cached)"""
    components = {}
    
    try:
        # Initialize LLM Client
        if config.get("llm", {}).get("enabled", True):
            components["llm"] = LLMClient(config.get("llm", {}))
            logging.info("✅ LLM Client initialized")
        
        # Initialize Vector Store (optional - requires chromadb)
        if config.get("vector_db", {}).get("enabled", True):
            try:
                components["vector_store"] = VectorStore(config.get("vector_db", {}))
                logging.info("✅ Vector Store initialized")
            except ImportError as e:
                logging.warning(f"⚠️ Vector Store skipped (ChromaDB not installed): {e}")
            except Exception as e:
                logging.warning(f"⚠️ Vector Store initialization failed: {e}")
        
        # Initialize RAG Engine (only if both LLM and vector store are available)
        if "llm" in components and "vector_store" in components:
            components["rag"] = RAGEngine(
                components["llm"],
                components["vector_store"],
                config.get("rag", {})
            )
            logging.info("✅ RAG Engine initialized")
        
        # Initialize Security Manager
        components["security"] = SecurityManager(config.get("security", {}))
        logging.info("✅ Security Manager initialized")
        
        # Initialize Handler Registry
        components["handlers"] = init_handlers(config.get("handlers", {}))
        logging.info("✅ Handler Registry initialized")
        
        # Initialize Data Loader
        components["data_loader"] = DataLoader(config.get("storage", {}))
        logging.info("✅ Data Loader initialized")
        
    except Exception as e:
        st.error(f"Failed to initialize components: {e}")
        logging.error(f"Component initialization failed: {e}")
    
    return components


def init_handlers(handler_config: Dict[str, Any]) -> HandlerRegistry:
    """Initialize query handlers"""
    registry = HandlerRegistry()
    
    # Always register fallback handler
    registry.register(FallbackHandler())
    
    return registry


# ============================================================
# UI Components
# ============================================================

def render_sidebar(config: Dict[str, Any]):
    """Render sidebar with settings and info"""
    agent_config = config.get("agent", {})
    
    with st.sidebar:
        # Agent info
        st.title(f"🤖 {agent_config.get('name', 'AI Agent')}")
        st.caption(agent_config.get('description', 'Your intelligent assistant'))
        
        st.divider()
        
        # Model settings
        with st.expander("⚙️ Model Settings", expanded=False):
            llm_config = config.get("llm", {}).get("parameters", {})
            
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=llm_config.get("temperature", 0.7),
                step=0.1,
                help="Higher = more creative, Lower = more focused"
            )
            
            max_tokens = st.slider(
                "Max Tokens",
                min_value=100,
                max_value=4000,
                value=llm_config.get("max_tokens", 2000),
                step=100,
                help="Maximum response length"
            )
            
            # Store in session state
            st.session_state.temperature = temperature
            st.session_state.max_tokens = max_tokens
        
        # Handler info
        with st.expander("🔧 Active Handlers", expanded=False):
            handler_config = config.get("handlers", {})
            
            # Handle both dict and list formats
            if isinstance(handler_config, dict):
                for name, hconfig in handler_config.items():
                    if isinstance(hconfig, dict):
                        enabled = hconfig.get("enabled", True)
                        st.checkbox(
                            f"{name.replace('_', ' ').title()}",
                            value=enabled,
                            disabled=True
                        )
            elif isinstance(handler_config, list):
                for handler in handler_config:
                    if isinstance(handler, dict):
                        name = handler.get("name", "unknown")
                        enabled = handler.get("enabled", True)
                        st.checkbox(
                            f"{name.replace('_', ' ').title()}",
                            value=enabled,
                            disabled=True
                        )
        
        st.divider()
        
        # Actions
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        # Footer
        st.divider()
        st.caption(f"Version {agent_config.get('version', '1.0.0')}")
        st.caption(f"Session: {st.session_state.get('user_id', 'unknown')[:8]}...")


def render_chat_history():
    """Render chat message history"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show metadata if available
            if message.get("metadata"):
                with st.expander("ℹ️ Details", expanded=False):
                    st.json(message["metadata"])


def render_welcome_message(prompts: Dict[str, Any], config: Dict[str, Any]):
    """Render welcome message if chat is empty"""
    if not st.session_state.messages:
        agent_name = config.get("agent", {}).get("name", "AI Agent")
        welcome = prompts.get("welcome_messages", {}).get("default", "")
        
        if welcome:
            welcome = welcome.format(agent_name=agent_name)
            st.info(welcome)
        
        # Show conversation starters
        starters = prompts.get("conversation_starters", [])
        if starters:
            st.write("**Try asking:**")
            cols = st.columns(min(len(starters), 4))
            for i, starter in enumerate(starters[:4]):
                with cols[i]:
                    if st.button(starter, key=f"starter_{i}", use_container_width=True):
                        return starter
    return None


# ============================================================
# Query Processing
# ============================================================

def process_query(
    query: str,
    components: Dict[str, Any],
    config: Dict[str, Any],
    prompts: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Process user query through the AI pipeline
    
    Returns:
        Dict with response, metadata, etc.
    """
    start_time = time.time()
    result = {
        "response": "",
        "metadata": {},
        "error": None
    }
    
    try:
        # 1. Security checks
        security = components.get("security")
        if security:
            # Rate limit check
            rate_result = security.check_rate_limit(st.session_state.user_id)
            if not rate_result.allowed:
                return {
                    "response": prompts.get("error_prompts", {}).get("rate_limit", "Rate limited"),
                    "metadata": {"rate_limited": True},
                    "error": "rate_limit"
                }
            
            # Input validation
            validation = security.validate_input(query)
            if not validation.valid:
                return {
                    "response": prompts.get("error_prompts", {}).get("invalid_input", "Invalid input"),
                    "metadata": {"violations": validation.violations},
                    "error": "validation"
                }
            query = validation.sanitized_input
        
        # 2. Try handlers first
        handlers = components.get("handlers")
        if handlers:
            handler_results = handlers.process(query, context={
                "user_id": st.session_state.user_id,
                "chat_history": st.session_state.messages[-10:]  # Last 10 messages
            })
            
            if handler_results and handler_results[0].handled:
                handler_result = handler_results[0]
                
                # If handler provides complete response
                if handler_result.response:
                    result["response"] = handler_result.response
                    result["metadata"] = {
                        "handler": handler_result.handler_name,
                        "confidence": handler_result.confidence,
                        **handler_result.metadata
                    }
                    
                    # Check if we should also use RAG (safely check data dict)
                    handler_data = handler_result.data or {}
                    skip_rag = handler_data.get("skip_rag", False) if isinstance(handler_data, dict) else False
                    
                    if not skip_rag:
                        # Enhance with RAG
                        rag = components.get("rag")
                        if rag:
                            rag_response = rag.query(
                                query,
                                chat_history=_convert_chat_history(st.session_state.messages[-6:]),
                                temperature=st.session_state.get("temperature", 0.7),
                                max_tokens=st.session_state.get("max_tokens", 2000)
                            )
                            
                            # Combine handler response with RAG
                            result["response"] = f"{handler_result.response}\n\n{rag_response.answer}"
                            result["metadata"]["rag_confidence"] = rag_response.confidence
                            result["metadata"]["sources_count"] = len(rag_response.sources)
                    
                    # Calculate timing
                    result["metadata"]["latency_ms"] = (time.time() - start_time) * 1000
                    return result
        
        # 3. Use RAG if available
        rag = components.get("rag")
        if rag:
            rag_response = rag.query(
                query,
                chat_history=_convert_chat_history(st.session_state.messages[-6:]),
                temperature=st.session_state.get("temperature", 0.7),
                max_tokens=st.session_state.get("max_tokens", 2000)
            )
            
            result["response"] = rag_response.answer
            result["metadata"] = {
                "confidence": rag_response.confidence,
                "sources_count": len(rag_response.sources),
                "tokens_used": rag_response.llm_response.tokens_used,
                "llm_latency_ms": rag_response.llm_response.latency_ms
            }
        
        # 4. Fallback to direct LLM
        elif "llm" in components:
            llm = components["llm"]
            
            system_prompt = prompts.get("system_prompt", "You are a helpful assistant.")
            agent_name = config.get("agent", {}).get("name", "AI Agent")
            system_prompt = system_prompt.format(agent_name=agent_name)
            
            messages = [
                {"role": "system", "content": system_prompt}
            ]
            
            # Add chat history
            for msg in st.session_state.messages[-6:]:
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
            
            messages.append({"role": "user", "content": query})
            
            llm_response = llm.generate(
                messages,
                temperature=st.session_state.get("temperature", 0.7),
                max_tokens=st.session_state.get("max_tokens", 2000)
            )
            
            result["response"] = llm_response.content
            result["metadata"] = {
                "tokens_used": llm_response.tokens_used,
                "llm_latency_ms": llm_response.latency_ms
            }
        
        else:
            result["response"] = "No AI backend configured. Please check settings."
            result["error"] = "no_backend"
        
    except Exception as e:
        logging.error(f"Query processing error: {e}")
        result["response"] = prompts.get("error_prompts", {}).get("general", "An error occurred")
        result["error"] = str(e)
        result["metadata"]["error_details"] = str(e)
    
    # Add timing
    result["metadata"]["latency_ms"] = (time.time() - start_time) * 1000
    
    return result


def _convert_chat_history(messages: List[Dict]) -> List[Dict[str, str]]:
    """Convert session messages to LLM format"""
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m["role"] in ["user", "assistant"]
    ]


# ============================================================
# Main Application
# ============================================================

def main():
    """Main application entry point"""
    
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml", help="Config file path")
    parser.add_argument("--prompts", default="config/prompts.yaml", help="Prompts file path")
    
    # Handle Streamlit's argument passing
    if "--" in sys.argv:
        args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    else:
        args = parser.parse_args([])
    
    # Load configuration
    config_path = Path(__file__).parent / args.config
    prompts_path = Path(__file__).parent / args.prompts
    
    try:
        config = load_config(str(config_path))
        prompts = load_prompts(str(prompts_path))
    except FileNotFoundError as e:
        st.error(f"Configuration file not found: {e}")
        st.info("Please create config/settings.yaml and config/prompts.yaml")
        return
    
    # Setup logging
    logger = setup_logging(config)
    
    # Page configuration
    ui_config = config.get("ui", {})
    st.set_page_config(
        page_title=ui_config.get("page_title", "AI Agent"),
        page_icon=ui_config.get("page_icon", "🤖"),
        layout=ui_config.get("layout", "wide"),
        initial_sidebar_state=ui_config.get("sidebar_state", "expanded")
    )
    
    # Initialize session state
    init_session_state(config, prompts)
    
    # Initialize components
    components = init_components(config)
    
    # Render sidebar
    render_sidebar(config)
    
    # Main chat area
    st.title(f"💬 {config.get('agent', {}).get('name', 'AI Agent')}")
    
    # Welcome message or chat history
    starter_query = render_welcome_message(prompts, config)
    render_chat_history()
    
    # Process starter query if clicked
    if starter_query:
        st.session_state.messages.append({"role": "user", "content": starter_query})
        st.rerun()
    
    # Chat input
    if prompt := st.chat_input("Type your message..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Process and display response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = process_query(prompt, components, config, prompts)
            
            st.markdown(result["response"])
            
            # Show metadata in expander
            if result.get("metadata") and not result.get("error"):
                with st.expander("ℹ️ Response Details", expanded=False):
                    st.json(result["metadata"])
        
        # Add assistant message to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "metadata": result.get("metadata", {})
        })


if __name__ == "__main__":
    main()
