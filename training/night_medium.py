from pathlib import Path
from common.paths import digest
MED='abdf7c39ab9d0397620ccaea8974cc764cd0953e'
SHA='62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28'
def medium():
    directory=Path('models/training/openai--whisper-medium')/MED
    weights=directory/'model.safetensors'
    if not (directory/'READY').exists():
        from huggingface_hub import snapshot_download
        snapshot_download('openai/whisper-medium',revision=MED,local_dir=directory,
            allow_patterns=['*.json','*.txt','model.safetensors'],max_workers=3)
        if digest(weights)!=SHA:raise RuntimeError('Medium checksum mismatch')
        (directory/'READY').write_text(SHA)
    return directory
if __name__=='__main__':print(medium())