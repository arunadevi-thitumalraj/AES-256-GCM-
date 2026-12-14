"""Download the two source datasets and unpack only the required image files."""
import concurrent.futures
import shutil
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT = Path("data")
ETH = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
KODAK = "https://r0k.us/graphics/kodak/kodak/"

def fetch(url, path, end=None):
    if path.exists():
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{end}"} if end else {})
    temp = path.with_suffix(".partial")
    with urllib.request.urlopen(req, timeout=90) as response, temp.open("wb") as output:
        if end and response.status != 206:
            raise RuntimeError("Training source did not honor the range request")
        shutil.copyfileobj(response, output)
    temp.replace(path)

def unpack_training_prefix(path):
    """Read intact local ZIP entries from the official archive's byte prefix."""
    with path.open("rb") as stream:
        count = 0
        while count < 12:
            header = stream.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Unexpected ZIP local header")
            flags, method, _, _, crc, size, _, name_len, extra_len = struct.unpack_from(
                "<HHHHIIIHH", header, 6)
            if flags & 8:
                raise ValueError("ZIP data descriptors are unsupported by this prefix reader")
            name = Path(stream.read(name_len).decode()).name
            stream.read(extra_len)
            data = stream.read(size)
            if name.lower().endswith(".png"):
                if method not in (0, 8) or len(data) != size:
                    raise ValueError("Incomplete or unsupported archived image")
                image = zlib.decompress(data, -15) if method == 8 else data
                if zlib.crc32(image) != crc:
                    raise ValueError("Training image CRC mismatch")
                (ROOT / "dev" / name).write_bytes(image)
                count += 1

def main():
    for name in ("kodak", "dev", "valid"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as workers:
        jobs = [workers.submit(fetch, KODAK + f"kodim{i:02}.png",
                              ROOT / "kodak" / f"kodim{i:02}.png") for i in range(1, 25)]
        jobs.append(workers.submit(fetch, ETH + "DIV2K_valid_HR.zip", ROOT / "valid.zip"))
        jobs.append(workers.submit(fetch, ETH + "DIV2K_train_HR.zip",
                                   ROOT / "train-part.bin", 84999999))
        for job in jobs:
            job.result()
    unpack_training_prefix(ROOT / "train-part.bin")
    with zipfile.ZipFile(ROOT / "valid.zip") as archive:
        for name in archive.namelist():
            if name.startswith("DIV2K_valid_HR/") and name.endswith(".png"):
                with archive.open(name) as source, (ROOT / "valid" / Path(name).name).open("wb") as out:
                    shutil.copyfileobj(source, out)
    sizes = {name: len(list((ROOT / name).glob("*.png"))) for name in ("kodak", "dev", "valid")}
    if sizes != {"kodak": 24, "dev": 12, "valid": 100}:
        raise ValueError(f"Unexpected dataset sizes: {sizes}")
    print(sizes, flush=True)

if __name__ == "__main__":
    main()
