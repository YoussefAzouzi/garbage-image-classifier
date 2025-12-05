import shutil
from pathlib import Path

# -------- CONFIG --------
# Folder that contains ALL JPG images (your flat Kaggle images)
DATA_ROOT = Path("Garbage classification")

# Txt files (same folder as this script)
TRAIN_TXT = Path("one-indexed-files-notrash_train.txt")
VAL_TXT   = Path("one-indexed-files-notrash_val.txt")
TEST_TXT  = Path("one-indexed-files-notrash_test.txt")

OUT_ROOT  = Path("garbage_imagefolder")
TRAIN_ROOT = OUT_ROOT / "train"
VAL_ROOT   = OUT_ROOT / "val"
TEST_ROOT  = OUT_ROOT / "test"

CLASSMAP = {
    1: "cardboard",
    2: "glass",
    3: "metal",
    4: "paper",
    5: "plastic",
    6: "trash",
}
# ------------------------


def ensure_dirs():
    for split_root in [TRAIN_ROOT, VAL_ROOT, TEST_ROOT]:
        for cls in CLASSMAP.values():
            (split_root / cls).mkdir(parents=True, exist_ok=True)


def parse_line(line):
    line = line.strip()
    if not line or line.startswith("#"):
        return None, None
    parts = line.split()
    if len(parts) < 2:
        return None, None
    fname = parts[0]
    try:
        idx = int(parts[1])
    except ValueError:
        return None, None
    return fname, idx


def process_split(txt_path: Path, dest_root: Path):
    print(f"\nUsing label file: {txt_path.resolve()}")
    missing = 0
    moved = 0
    with txt_path.open("r") as f:
        for line in f:
            fname, idx = parse_line(line)
            if fname is None:
                continue

            cls_name = CLASSMAP.get(idx)
            if cls_name is None:
                print(f"Warning: unknown class index {idx} in line: {line.strip()}")
                continue

            src = DATA_ROOT / fname
            dst = dest_root / cls_name / Path(fname).name

            if not src.is_file():
                missing += 1
                # show a few missing files for debugging
                if missing <= 5:
                    print(f"Missing file: {src}")
                continue

            shutil.copy2(src, dst)
            moved += 1

    print(f"{txt_path.name}: copied {moved} images, {missing} missing.")


def main():
    print("CWD:", Path.cwd())
    print("DATA_ROOT exists:", DATA_ROOT.is_dir())
    print("TRAIN_TXT exists:", TRAIN_TXT.is_file())
    print("VAL_TXT exists:",   VAL_TXT.is_file())
    print("TEST_TXT exists:",  TEST_TXT.is_file())

    ensure_dirs()
    process_split(TRAIN_TXT, TRAIN_ROOT)
    process_split(VAL_TXT,   VAL_ROOT)
    process_split(TEST_TXT,  TEST_ROOT)
    print(f"\nDone. ImageFolder dataset created at: {OUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
