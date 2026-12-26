from pathlib import Path

from huggingface_hub import snapshot_download

from reliable_tool_calling_lora.inference import MODEL_ID, MODEL_REVISION


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=root / "models/huggingface",
        token=False,
        ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.gguf"],
    )
    print(f"Pinned model downloaded to {path}. Base weights are Git-ignored.")


if __name__ == "__main__":
    main()
