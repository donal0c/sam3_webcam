import os
import sys
from huggingface_hub import snapshot_download

def download_sam3_weights(token=None):
    """
    Downloads SAM 3 checkpoints from Hugging Face.
    Requires a valid HF token with access to the gated repo.
    """
    repo_id = "facebook/sam3"
    local_dir = "checkpoints"
    
    print(f"Attempting to download {repo_id} to {local_dir}...")
    
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            token=token,
            ignore_patterns=["*.md", "*.gitattributes"]
        )
        print("Download complete!")
    except Exception as e:
        print(f"\nError downloading weights: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure you have accepted the license at https://huggingface.co/facebook/sam3")
        print("2. Ensure you have a valid access token (https://huggingface.co/settings/tokens)")
        print("3. Run this script with your token: python download_weights.py <YOUR_HF_TOKEN>")

if __name__ == "__main__":
    token = sys.argv[1] if len(sys.argv) > 1 else None
    if not token:
        print("No token provided. Attempting anonymous download (likely to fail for gated repo)...")
        # Try finding token in env var
        token = os.environ.get("HF_TOKEN")
    
    download_sam3_weights(token)
