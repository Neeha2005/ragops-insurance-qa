import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "services", "ingestion"))
sys.path.insert(0, os.path.join(ROOT, "common"))
os.environ.setdefault("TOKENIZER_PATH", "/nonexistent")  # use the fallback tokenizer in unit tests
