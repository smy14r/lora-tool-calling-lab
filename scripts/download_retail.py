import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ZIP_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
XLSX_SHA256 = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"


def main() -> None:
    source = Path(__file__).resolve().parents[1] / "data/uci-retail-v1/source"
    source.mkdir(parents=True, exist_ok=True)
    archive = source / "online-retail.zip"
    workbook = source / "Online Retail.xlsx"
    if archive.exists() or workbook.exists():
        raise FileExistsError("Raw source already exists; refusing to overwrite.")
    with urlopen(URL, timeout=120) as response, archive.open("xb") as target:
        shutil.copyfileobj(response, target)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("UCI archive checksum mismatch; do not use the downloaded file.")
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("UCI archive CRC failed")
        with bundle.open("Online Retail.xlsx") as source_file, workbook.open("xb") as target:
            shutil.copyfileobj(source_file, target)
    if hashlib.sha256(workbook.read_bytes()).hexdigest() != XLSX_SHA256:
        raise ValueError("UCI workbook checksum mismatch; do not use the downloaded file.")
    print("Verified local UCI source. Keep raw customer-containing files out of Git.")


if __name__ == "__main__":
    main()
