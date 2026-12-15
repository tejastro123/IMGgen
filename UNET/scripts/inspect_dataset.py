"""Audit real/generated class-folder datasets without modifying files."""
import argparse
from pathlib import Path
from PIL import Image
from _evaluation import CLASSES, image_files, folder_counts, write_json

def verify_images(paths):
    unreadable = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            unreadable.append({"file": str(path), "error": str(exc)})
    return unreadable

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-dir", required=True, type=Path)
    parser.add_argument("--generated-dir", required=True, type=Path)
    parser.add_argument("--output", default="outputs/dataset_audit.json", type=Path)
    args = parser.parse_args()
    real_counts, gen_counts = folder_counts(args.real_dir), folder_counts(args.generated_dir)
    result = {"classes": {}, "unreadable": {"real": [], "generated": []}}
    for name in CLASSES:
        rp, gp = image_files(args.real_dir / name), image_files(args.generated_dir / name)
        result["classes"][name] = {"real": len(rp), "generated": len(gp)}
        result["unreadable"]["real"].extend(verify_images(rp))
        result["unreadable"]["generated"].extend(verify_images(gp))
    result["coverage"] = {"real": sum(v > 0 for v in real_counts.values()), "generated": sum(v > 0 for v in gen_counts.values()), "total": len(CLASSES)}
    result["balanced_generated_counts"] = len(set(gen_counts.values())) == 1
    result["balanced_real_counts"] = len(set(real_counts.values())) == 1
    result["warning"] = "Folder presence and image readability do not prove that images depict their assigned class."
    write_json(args.output, result)
    print(f"Wrote audit: {args.output}")

if __name__ == "__main__":
    main()
