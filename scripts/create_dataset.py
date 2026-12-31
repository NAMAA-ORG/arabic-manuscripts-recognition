import re
import csv
import unicodedata
from pathlib import Path
from typing import Optional


# ================= CONFIGURATION =================
REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = REPO_ROOT / "data" / "pages"
OUTPUT_CSV = REPO_ROOT / "data" / "dataset_relative.csv"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"
}

# <MAIN> placeholder written by sampler.py; a page that still has it was never transcribed
TEMPLATE_MAIN = "النص الأساسي"
# =================================================


# Arabic diacritics, Quranic marks, and superscript alef
DIACRITICS = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)

def normalize_arabic(text: str) -> str:
    """Normalize Arabic text and remove diacritics."""
    text = unicodedata.normalize("NFC", text)

    # Remove Arabic diacritics and Quranic annotation marks
    text = DIACRITICS.sub("", text)

    # Remove tatweel (ـ)
    text = text.replace("\u0640", "")

    # Normalize alef variants
    text = re.sub(r"[أإآٱ]", "ا", text)

    # Normalize Arabic/Persian character variants
    text = text.replace("ى", "ي")
    text = text.replace("ی", "ي")
    text = text.replace("ک", "ك")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def extract_main_text(txt_path: Path) -> Optional[str]:
    """Extract the content enclosed by <MAIN> and </MAIN>."""
    try:
        content = txt_path.read_text(encoding="utf-8-sig", errors="ignore")
    except (OSError, UnicodeError) as exc:
        print(f"[WARNING] Cannot read {txt_path}: {exc}")
        return None

    match = re.search(
        r"<MAIN>(.*?)</MAIN>",
        content,
        flags=re.DOTALL | re.IGNORECASE
    )

    if not match:
        print(f"[WARNING] No MAIN section in {txt_path}")
        return None

    text = normalize_arabic(match.group(1))

    if not text:
        print(f"[WARNING] Empty MAIN section in {txt_path}")
        return None

    if text == normalize_arabic(TEMPLATE_MAIN):
        print(f"[WARNING] Template not filled in, page skipped: {txt_path}")
        return None

    return text


def find_paired_images(txt_path: Path) -> list[Path]:
    """Find the corresponding image in the same directory."""
    folder = txt_path.parent

    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        return []

    # Prefer an image with the same filename stem
    matching = [p for p in images if p.stem == txt_path.stem]

    if matching:
        return matching

    # If there is exactly one image in the folder, use it
    if len(images) == 1:
        return images

    print(f"[WARNING] Ambiguous image pairing: {txt_path}")
    return []


def check_duplicate_texts(rows: list[dict]) -> None:
    """Stop if several pages have the same text: at least one has the wrong transcription.

    The script cannot tell which page is right, and a copy shared by a training page and a
    validation page leaks the answer, so nothing is written until someone fixes it.
    """
    pages_by_text = {}
    for row in rows:
        pages_by_text.setdefault(row["main_text"], []).append(row["path"])

    duplicates = [pages for pages in pages_by_text.values() if len(pages) > 1]
    if not duplicates:
        return

    lines = ["[ERROR] These pages have identical MAIN text:"]
    for pages in duplicates:
        lines.append("  - " + "  ==  ".join(pages))
    lines.append(f"Correct the wrong annotation or move the page out of {INPUT_DIR}, then run again.")
    lines.append(f"{OUTPUT_CSV.name} was not changed.")
    raise SystemExit("\n".join(lines))


def prepare_dataset():
    if not INPUT_DIR.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {INPUT_DIR}"
        )

    txt_files = sorted(INPUT_DIR.rglob("*.txt"))
    rows = []
    seen_images = set()

    for txt_path in txt_files:
        main_text = extract_main_text(txt_path)

        if not main_text:
            continue

        images = find_paired_images(txt_path)

        if not images:
            print(f"[WARNING] No paired image for {txt_path}")
            continue

        for image_path in images:
            # Relative to the repo root, always with Windows-style separators
            # whatever OS builds the CSV (readers convert "\" to "/").
            resolved_path = "\\".join(image_path.relative_to(REPO_ROOT).parts)

            if resolved_path in seen_images:
                print(f"[WARNING] Duplicate image skipped: {image_path}")
                continue

            seen_images.add(resolved_path)

            rows.append({
                "path": resolved_path,
                "main_text": main_text,
            })

    check_duplicate_texts(rows)

    with OUTPUT_CSV.open(
        "w", encoding="utf-8-sig", newline=""
    ) as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["path", "main_text"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done! Saved {len(rows)} samples to {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    prepare_dataset()
