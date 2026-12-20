"""Smoke-test the current segmentation HTTP endpoint with a user-supplied image."""

import argparse
import json
import mimetypes
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to an image to upload")
    parser.add_argument("--url", default="http://127.0.0.1:8000/detect_shape")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    content_type = mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
    try:
        with args.image.open("rb") as image_file:
            response = requests.post(
                args.url,
                files={"file": (args.image.name, image_file, content_type)},
                timeout=120,
            )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        parser.exit(1, f"Server request failed: {exc}\n")

    print(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"Detections: {len(data.get('detections', []))}")


if __name__ == "__main__":
    main()
