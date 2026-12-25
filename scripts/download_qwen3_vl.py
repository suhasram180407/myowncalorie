"""Pin Qwen3-VL-2B official Apache-2.0 checkpoint for comparison with SmolVLM2.

Reuses the checksum-verified selective downloader; every original file is
isolated, then hard-linked into prepared model directory. No remote code.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(__file__).resolve().parent))
import download_smolvlm2 as downloader

downloader.REPO='Qwen/Qwen3-VL-2B-Instruct'
downloader.REVISION='89644892e4d85e24eaac8bacfd4f463576704203'
downloader.BASE=ROOT/'models/pretrained/qwen3_vl_2b'
downloader.RAW=downloader.BASE/'source_files'
downloader.PREPARED=downloader.BASE/'prepared'
downloader.MANIFEST=ROOT/'models/registry/qwen3_vl_2b_source.json'
downloader.FILES=('chat_template.json','config.json','generation_config.json','merges.txt',
                  'model.safetensors','preprocessor_config.json','tokenizer.json',
                  'tokenizer_config.json','video_preprocessor_config.json','vocab.json')
downloader.MAX_PLAN_BYTES=4_500_000_000

if __name__=='__main__':
    downloader.main()
