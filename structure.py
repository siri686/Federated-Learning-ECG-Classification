import os
import csv

MAX_DEPTH = 4                 # ⬅️ IMPORTANT
MAX_ITEMS_PER_FOLDER = 5      # folders/files shown
MAX_TEXT_LINES = 3

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")
TEXT_EXT = (".txt",)
CSV_EXT = (".csv",)

def summarize_file(path):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in TEXT_EXT:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.readlines()[:MAX_TEXT_LINES]
        elif ext in CSV_EXT:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.readlines()[:MAX_TEXT_LINES]
    except:
        return []
    return None


def print_tree(path, depth=0, indent=""):
    if depth > MAX_DEPTH:
        print(indent + "└── ... (max depth reached)")
        return

    items = sorted(os.listdir(path))
    files = [i for i in items if os.path.isfile(os.path.join(path, i))]
    folders = [i for i in items if os.path.isdir(os.path.join(path, i))]

    print(f"{indent}📁 {os.path.basename(path)}/")

    # ---- FILES ----
    for f in files[:MAX_ITEMS_PER_FOLDER]:
        file_path = os.path.join(path, f)
        print(f"{indent}  ├── {f}")
        preview = summarize_file(file_path)
        if preview:
            for line in preview:
                print(f"{indent}  │     {line.strip()}")

    if len(files) > MAX_ITEMS_PER_FOLDER:
        print(f"{indent}  └── ... {len(files) - MAX_ITEMS_PER_FOLDER} more files")

    # ---- FOLDERS ----
    for folder in folders[:MAX_ITEMS_PER_FOLDER]:
        print_tree(
            os.path.join(path, folder),
            depth + 1,
            indent + "    "
        )

    if len(folders) > MAX_ITEMS_PER_FOLDER:
        print(indent + f"    └── ... {len(folders) - MAX_ITEMS_PER_FOLDER} more folders")


# 🔽 CHANGE THIS
DATASET_PATH = "C:/Users/DELL/Desktop/SOURCE CODE"

print_tree(DATASET_PATH)
