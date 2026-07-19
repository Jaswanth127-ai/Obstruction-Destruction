"""Downloads the MobileNet-SSD (Caffe) weights used by the POC DogDetector.

This is a small (~23MB), well-known public model (Pascal VOC classes,
includes "dog") loaded via OpenCV's cv2.dnn module - no torch dependency,
which keeps the dog-localization stage lightweight.

Run with:  python models/download_models.py
"""

from __future__ import annotations

import os
import sys
import urllib.request

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Public mirror that hosts both the prototxt and the caffemodel directly
# (the original chuanqi305/MobileNet-SSD repo stores the weights via a
# Baidu/Google Drive link rather than in-repo, so we use a well-known
# GitHub mirror that re-hosts the same weights as plain files).
_FILES = {
    "MobileNetSSD_deploy.prototxt": (
        "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/"
        "MobileNetSSD_deploy.prototxt"
    ),
    "MobileNetSSD_deploy.caffemodel": (
        "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/"
        "MobileNetSSD_deploy.caffemodel"
    ),
}

_MIN_EXPECTED_SIZE_BYTES = {
    "MobileNetSSD_deploy.prototxt": 1_000,
    "MobileNetSSD_deploy.caffemodel": 5_000_000,
}


def _report_progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    pct = min(100.0, downloaded / total_size * 100.0)
    sys.stdout.write(f"\r  {pct:5.1f}%")
    sys.stdout.flush()


def download_all(force: bool = False) -> None:
    os.makedirs(_THIS_DIR, exist_ok=True)
    for filename, url in _FILES.items():
        dest = os.path.join(_THIS_DIR, filename)
        if os.path.isfile(dest) and not force:
            size = os.path.getsize(dest)
            if size >= _MIN_EXPECTED_SIZE_BYTES.get(filename, 1):
                print(f"[skip] {filename} already present ({size} bytes)")
                continue
            print(f"[warn] {filename} present but suspiciously small ({size} bytes); re-downloading")

        print(f"Downloading {filename} ...")
        try:
            urllib.request.urlretrieve(url, dest, reporthook=_report_progress)
            print()
        except Exception as exc:  # noqa: BLE001 - want to keep going / report clearly
            print(f"\n[error] Failed to download {filename} from {url}: {exc}")
            print(
                "You can also download it manually and place it at:\n"
                f"  {dest}\n"
                "Known source: https://github.com/djmv/MobilNet_SSD_opencv"
            )
            continue

        size = os.path.getsize(dest)
        min_size = _MIN_EXPECTED_SIZE_BYTES.get(filename, 1)
        if size < min_size:
            print(
                f"[warn] Downloaded {filename} is only {size} bytes "
                f"(expected at least {min_size}); the file may be corrupt or the "
                "mirror may have changed. Please verify manually."
            )
        else:
            print(f"[ok] {filename} ({size} bytes)")


if __name__ == "__main__":
    download_all(force="--force" in sys.argv)
