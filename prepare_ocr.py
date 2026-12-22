"""Download only the pinned Russian OCR data. No user content is sent."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/rus.traineddata"
SHA256 = "b617eb6830ffabaaa795dd87ea7fd251adfe9cf0efe05eb9a2e8128b7728d6b6"


def main():
    path = Path(__file__).resolve().parent / ".ocr_deps" / "rus.traineddata"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read(16_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("OCR data checksum mismatch. Refusing to install.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    print("Russian Tesseract model verified.")


if __name__ == "__main__":
    main()
