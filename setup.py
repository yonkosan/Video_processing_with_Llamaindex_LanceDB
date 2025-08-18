#!/usr/bin/env python3
"""
Setup script for Video Processing with LlamaIndex and LanceDB.
This script helps set up the environment and install dependencies.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required.")
        print(f"Current version: {sys.version}")
        return False
    else:
        print(f"✅ Python version: {sys.version.split()[0]}")
        return True

def check_pip():
    """Check if pip is available."""
    try:
        import pip
        print("✅ pip is available")
        return True
    except ImportError:
        print("❌ pip is not available")
        return False

def install_requirements():
    """Install requirements from requirements.txt."""
    if not Path("requirements.txt").exists():
        print("❌ requirements.txt not found")
        return False
    
    print("📦 Installing requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def check_ffmpeg():
    """Check if FFmpeg is installed."""
    try:
        result = subprocess.run(["ffmpeg", "-version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ FFmpeg is installed")
            return True
        else:
            print("❌ FFmpeg is not working properly")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("❌ FFmpeg is not installed")
        return False

def install_ffmpeg_windows():
    """Install FFmpeg on Windows using chocolatey."""
    print("🔧 Installing FFmpeg on Windows...")
    try:
        # Check if chocolatey is available
        result = subprocess.run(["choco", "--version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("📦 Installing FFmpeg using Chocolatey...")
            subprocess.check_call(["choco", "install", "ffmpeg", "-y"])
            print("✅ FFmpeg installed successfully")
            return True
        else:
            print("❌ Chocolatey not available. Please install FFmpeg manually:")
            print("   Download from: https://ffmpeg.org/download.html")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("❌ Chocolatey not available. Please install FFmpeg manually:")
        print("   Download from: https://ffmpeg.org/download.html")
        return False

def install_ffmpeg_macos():
    """Install FFmpeg on macOS using Homebrew."""
    print("🔧 Installing FFmpeg on macOS...")
    try:
        # Check if Homebrew is available
        result = subprocess.run(["brew", "--version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("📦 Installing FFmpeg using Homebrew...")
            subprocess.check_call(["brew", "install", "ffmpeg"])
            print("✅ FFmpeg installed successfully")
            return True
        else:
            print("❌ Homebrew not available. Please install FFmpeg manually:")
            print("   Run: brew install ffmpeg")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("❌ Homebrew not available. Please install FFmpeg manually:")
        print("   Run: brew install ffmpeg")
        return False

def install_ffmpeg_linux():
    """Install FFmpeg on Linux using apt."""
    print("🔧 Installing FFmpeg on Linux...")
    try:
        print("📦 Installing FFmpeg using apt...")
        subprocess.check_call(["sudo", "apt", "update"])
        subprocess.check_call(["sudo", "apt", "install", "-y", "ffmpeg"])
        print("✅ FFmpeg installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install FFmpeg: {e}")
        print("   Please install manually: sudo apt install ffmpeg")
        return False

def install_ffmpeg():
    """Install FFmpeg based on the operating system."""
    system = platform.system().lower()
    
    if system == "windows":
        return install_ffmpeg_windows()
    elif system == "darwin":  # macOS
        return install_ffmpeg_macos()
    elif system == "linux":
        return install_ffmpeg_linux()
    else:
        print(f"❌ Unsupported operating system: {system}")
        print("   Please install FFmpeg manually")
        return False

def check_ollama():
    """Check if Ollama is available."""
    try:
        result = subprocess.run(["ollama", "--version"], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ Ollama is installed")
            return True
        else:
            print("❌ Ollama is not working properly")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("❌ Ollama is not installed (optional)")
        return False

def install_ollama():
    """Install Ollama."""
    print("🔧 Installing Ollama...")
    system = platform.system().lower()
    
    if system == "windows":
        print("📥 Download Ollama from: https://ollama.ai/download")
        print("   After installation, run: ollama run llama2")
        return False
    elif system == "darwin":  # macOS
        try:
            subprocess.check_call(["brew", "install", "ollama"])
            print("✅ Ollama installed successfully")
            print("   Run: ollama run llama2")
            return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            print("❌ Homebrew not available")
            print("📥 Download Ollama from: https://ollama.ai/download")
            return False
    elif system == "linux":
        try:
            subprocess.check_call(["curl", "-fsSL", "https://ollama.ai/install.sh", "|", "sh"])
            print("✅ Ollama installed successfully")
            print("   Run: ollama run llama2")
            return True
        except subprocess.CalledProcessError:
            print("❌ Failed to install Ollama")
            print("📥 Download from: https://ollama.ai/download")
            return False
    else:
        print(f"❌ Unsupported operating system: {system}")
        return False

def create_directories():
    """Create necessary directories."""
    directories = ["output", "mixed_data", "lancedb"]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")

def run_tests():
    """Run the test script to verify installation."""
    print("\n🧪 Running installation tests...")
    try:
        subprocess.check_call([sys.executable, "test_installation.py"])
        return True
    except subprocess.CalledProcessError:
        print("❌ Tests failed")
        return False

def main():
    """Main setup function."""
    print("🚀 Video Processing Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check pip
    if not check_pip():
        print("Please install pip first")
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        print("Failed to install requirements")
        sys.exit(1)
    
    # Check/Install FFmpeg
    if not check_ffmpeg():
        print("\nFFmpeg is required for video processing.")
        install_choice = input("Would you like to install FFmpeg now? (y/n): ").lower().strip()
        if install_choice == 'y':
            if not install_ffmpeg():
                print("Please install FFmpeg manually and restart the setup")
        else:
            print("Please install FFmpeg manually before proceeding")
    
    # Check/Install Ollama (optional)
    if not check_ollama():
        print("\nOllama is optional but recommended for local LLM processing.")
        install_choice = input("Would you like to install Ollama now? (y/n): ").lower().strip()
        if install_choice == 'y':
            install_ollama()
    
    # Create directories
    print("\n📁 Creating directories...")
    create_directories()
    
    # Run tests
    print("\n🧪 Verifying installation...")
    if run_tests():
        print("\n🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Make sure FFmpeg is in your PATH")
        print("2. If using Ollama, run: ollama run llama2")
        print("3. Run: python main.py")
    else:
        print("\n⚠️  Setup completed with warnings. Some components may not work properly.")
        print("Please check the error messages above.")

if __name__ == "__main__":
    main()