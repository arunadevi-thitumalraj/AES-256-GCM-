"""Verify dataset counts, report structure, and authentication behavior."""
from html.parser import HTMLParser
from pathlib import Path
import json

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pandas as pd

class ResultsParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.table_count = self.figure_count = 0
        self.discussions = []
        self.collect = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "table":
            self.table_count += 1
        if tag == "img":
            assert attr["src"].startswith("data:image/png;base64,") and attr["alt"]
            self.figure_count += 1
        if tag == "p" and attr.get("class") == "discussion":
            self.collect = True
            self.discussions.append("")

    def handle_endtag(self, tag):
        if tag == "p":
            self.collect = False

    def handle_data(self, data):
        if self.collect:
            self.discussions[-1] += data

def verify_tag_rejection():
    aes = AESGCM.generate_key(bit_length=256)
    gcm = AESGCM(aes)
    nonce = bytes(12)
    message = b"offline verification message"
    aad = b"header"
    sealed = gcm.encrypt(nonce, message, aad)
    assert gcm.decrypt(nonce, sealed, aad) == message
    for ciphertext, metadata in ((sealed[:-1] + bytes([sealed[-1] ^ 1]), aad),
                                 (sealed, b"changed header")):
        try:
            gcm.decrypt(nonce, ciphertext, metadata)
        except InvalidTag:
            continue
        raise AssertionError("Tampered frame passed authentication")

def main():
    verify_tag_rejection()
    obs = pd.read_json("work/trials.jsonl", lines=True, dtype={"profile":str, "image":str})
    assert len(obs) == 30672
    assert not obs.duplicated(["dataset","image","variant","length","seed","profile"]).any()
    assert obs[obs.dataset == "valid"].image.nunique() == 100
    assert obs[obs.dataset == "kodak"].image.nunique() == 24
    assert obs.success.eq(obs.stage.eq("success").astype(int)).all()
    assert int(obs.stage.eq("identity").sum()) == 0
    assert len(pd.read_json("work/threshold.jsonl",lines=True)) == 124*3*5
    p = ResultsParser()
    p.feed(Path("section_4_results.html").read_text())
    assert (p.table_count, p.figure_count, len(p.discussions)) == (15, 15, 30)
    words = [len(para.split()) for para in p.discussions]
    assert all(75 <= n <= 90 for n in words), words
    print("Verified 30,672 rows, authentication rejection checks, 15 tables, "
          f"15 figures, and all explanation lengths ({min(words)}–{max(words)} words).")

if __name__ == "__main__":
    main()
