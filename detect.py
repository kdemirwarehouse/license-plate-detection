"""Shortcut kept for the original usage: python detect.py <image> [output]"""

import sys

from platelens import PlateReader, draw_plates
from platelens.imaging import read_image, write_image


def main() -> int:
    if not 2 <= len(sys.argv) <= 3:
        print("Usage: python detect.py <image_path> [output_path]")
        return 1
    output = sys.argv[2] if len(sys.argv) == 3 else "output.jpg"
    image = read_image(sys.argv[1])
    plates = PlateReader().read(image)
    for plate in plates:
        print(plate.display or "(unreadable)")
    write_image(output, draw_plates(image, plates))
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
