# Written with help from Claude (Anthropic), a generative AI assistant.
"""RWKV-7 World 0.4B (RWKV/RWKV7-Goose-World2.9-0.4B-HF, Apache-2.0) loaded with the installed fla library (no remote model code),
and the RWKV World tokenizer re-implemented here: greedy longest byte match, as in the repository's hf_rwkv_tokenizer.py, but the
vocabulary is parsed with ast.literal_eval instead of eval."""
import ast
from pathlib import Path
from huggingface_hub import snapshot_download

REPO, REVISION = "RWKV/RWKV7-Goose-World2.9-0.4B-HF", "e94655a9fad2c8da9f25aba575d8f0fdedc05931"   # pinned

def model_dir():
    return Path(snapshot_download(REPO, revision=REVISION))

class WorldTokenizer:
    def __init__(self, vocab_path):
        self.idx2tok, self.root = {}, {}
        for line in Path(vocab_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            idx = int(line[:line.index(" ")])
            tok = ast.literal_eval(line[line.index(" "):line.rindex(" ")].strip())
            tok = tok.encode("utf-8") if isinstance(tok, str) else tok
            assert isinstance(tok, bytes) and len(tok) == int(line[line.rindex(" "):])
            self.idx2tok[idx] = tok
            node = self.root
            for b in tok:
                node = node.setdefault(b, {})
            node[-1] = idx
    def encode(self, text):
        src, out, i = text.encode("utf-8"), [], 0
        while i < len(src):
            node, j, last = self.root, i, None
            while j < len(src) and src[j] in node:
                node = node[src[j]]; j += 1
                if -1 in node:
                    last = (j, node[-1])
            assert last is not None, src[i:i + 10]
            out.append(last[1]); i = last[0]
        return out
    def decode(self, ids):
        return b"".join(self.idx2tok.get(i, b"<eot>") for i in ids).decode("utf-8", errors="replace")
