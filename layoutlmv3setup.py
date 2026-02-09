import os
import subprocess
import sys
from pathlib import Path

def run_command(command, env=None):
    """Utility to run shell commands and stream output."""
    try:
        subprocess.run(command, shell=True, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print(f"Error executing: {command}\n{e}")
        sys.exit(1)

def check_gpu():
    """Checks for an NVIDIA GPU using Windows Management Instrumentation."""
    print("--- Checking Hardware ---")
    try:
        # Query WMI for video controllers containing 'NVIDIA'
        cmd = 'powershell "Get-CimInstance Win32_VideoController | Where-Object {$_.Name -like \'*NVIDIA*\'}"'
        result = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT).decode()
        
        if "NVIDIA" in result:
            print("✅ NVIDIA GPU detected. Setting up for GPU acceleration (CUDA).")
            return True
    except Exception:
        pass
    
    print("ℹ️ No NVIDIA GPU detected or driver missing. Setting up for CPU training.")
    return False

def setup_project():
    project_name = "layoutlmv3_classification"
    has_gpu = check_gpu()
    
    # 1. Create Directory Structure
    folders = ["data/train", "data/test", "models/checkpoints", "scripts"]
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
    
    # 2. Initialize uv project
    if not Path("pyproject.toml").exists():
        run_command("uv init")

    # 3. Setup venv
    run_command("uv python install 3.9")
    run_command("uv venv --python 3.9")
    
    # 4. Install PyTorch based on Hardware
    if has_gpu:
        print("--- Installing PyTorch with CUDA 12.4 support ---")
        # cu124 is the most common stable target for modern UV/Windows setups
        run_command("uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
    else:
        print("--- Installing PyTorch CPU version ---")
        run_command("uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")
    
    # 5. Install Remaining Dependencies
    print("--- Installing LayoutLMv3 dependencies ---")
    run_command("uv add transformers datasets pytesseract pillow")

    # 6. Verify Tesseract
    tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if Path(tesseract_path).exists():
        print(f"✅ Tesseract found at {tesseract_path}")
    else:
        print("⚠️ WARNING: Tesseract-OCR not found at default Windows path.")
        print("Please install it from: https://github.com/UB-Mannheim/tesseract/wiki")

    print(f"\n🚀 Setup Complete! Activate your environment with:\n.venv\\Scripts\\activate")

if __name__ == "__main__":
    setup_project()