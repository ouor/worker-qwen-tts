import torch
import os
import hf_transfer
from qwen_tts import Qwen3TTSModel

def download_model():
    """
    Downloads the Qwen3-TTS-12Hz-1.7B-Base model from Hugging Face.
    """
    model_name = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    print(f"Starting download for {model_name}...")
    
    # This will trigger the download and caching
    Qwen3TTSModel.from_pretrained(
        model_name,
        device_map="cpu", # Use CPU for download to save VRAM during build if needed
        dtype=torch.bfloat16,
    )
    print(f"Successfully downloaded {model_name}")

if __name__ == "__main__":
    download_model()
