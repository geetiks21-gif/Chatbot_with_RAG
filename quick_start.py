#!/usr/bin/env python
"""
============================================================
AI Agent MVP - Quick Start Script
============================================================
Run this to set up and launch the AI Agent
============================================================
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python():
    """Check Python version"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("❌ Python 3.9+ is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
    return True


def check_venv():
    """Check if virtual environment exists"""
    venv_path = Path(__file__).parent / "venv"
    if venv_path.exists():
        print(f"✅ Virtual environment exists at: {venv_path}")
        return True
    return False


def create_venv():
    """Create virtual environment"""
    print("📦 Creating virtual environment...")
    venv_path = Path(__file__).parent / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
    print(f"✅ Virtual environment created at: {venv_path}")
    return True


def get_pip_path():
    """Get pip path based on OS"""
    venv_path = Path(__file__).parent / "venv"
    if os.name == 'nt':  # Windows
        return venv_path / "Scripts" / "pip.exe"
    return venv_path / "bin" / "pip"


def get_python_path():
    """Get python path based on OS"""
    venv_path = Path(__file__).parent / "venv"
    if os.name == 'nt':  # Windows
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def install_dependencies():
    """Install required packages"""
    print("📦 Installing dependencies...")
    pip_path = get_pip_path()
    requirements = Path(__file__).parent / "requirements.txt"
    
    subprocess.run([str(pip_path), "install", "-r", str(requirements)], check=True)
    print("✅ Dependencies installed")
    return True


def check_config():
    """Check if configuration files exist"""
    config_path = Path(__file__).parent / "config" / "settings.yaml"
    prompts_path = Path(__file__).parent / "config" / "prompts.yaml"
    
    if not config_path.exists():
        print(f"❌ Configuration file not found: {config_path}")
        return False
    
    if not prompts_path.exists():
        print(f"❌ Prompts file not found: {prompts_path}")
        return False
    
    print("✅ Configuration files exist")
    return True


def check_env_vars():
    """Check required environment variables"""
    required_vars = []
    warnings = []
    
    # Check Azure OpenAI
    if not os.getenv("AZURE_OPENAI_API_KEY"):
        warnings.append("AZURE_OPENAI_API_KEY not set")
    if not os.getenv("AZURE_OPENAI_ENDPOINT"):
        warnings.append("AZURE_OPENAI_ENDPOINT not set")
    
    if warnings:
        print("⚠️  Environment variables warnings:")
        for warning in warnings:
            print(f"   - {warning}")
        print("   Set these in your environment or config/settings.yaml")
    else:
        print("✅ Environment variables configured")
    
    return True  # Don't fail, just warn


def run_app():
    """Run the Streamlit app"""
    print("\n🚀 Starting AI Agent MVP...")
    python_path = get_python_path()
    app_path = Path(__file__).parent / "app.py"
    
    # Run streamlit
    subprocess.run([
        str(python_path), "-m", "streamlit", "run",
        str(app_path),
        "--server.port=8501",
        "--server.headless=true"
    ])


def main():
    """Main setup and run function"""
    print("=" * 60)
    print("🤖 AI Agent MVP - Quick Start")
    print("=" * 60)
    print()
    
    # Check Python
    if not check_python():
        return
    
    # Check/create virtual environment
    if not check_venv():
        if input("Create virtual environment? (y/n): ").lower() == 'y':
            create_venv()
            install_dependencies()
        else:
            print("Using system Python (not recommended)")
    
    # Check configuration
    if not check_config():
        print("\n❌ Please create configuration files first")
        print("   See README.md for instructions")
        return
    
    # Check environment variables
    check_env_vars()
    
    # Ask to run
    print()
    if input("Start the AI Agent? (y/n): ").lower() == 'y':
        run_app()
    else:
        print("\nTo start manually, run:")
        print(f"  cd {Path(__file__).parent}")
        print("  streamlit run app.py")


if __name__ == "__main__":
    main()
