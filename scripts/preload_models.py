"""Build-time helper: download the embedding model into /models and reuse its
tokenizer for token-based chunking (no second download)."""
import glob
import shutil
import sys

from fastembed import TextEmbedding

name = sys.argv[1]
TextEmbedding(name, cache_dir="/models")
tok = sorted(glob.glob("/models/**/tokenizer.json", recursive=True))
if tok:
    shutil.copy(tok[0], "/models/tokenizer.json")
else:
    from tokenizers import Tokenizer

    Tokenizer.from_pretrained(name).save("/models/tokenizer.json")
print("models ready:", name)
