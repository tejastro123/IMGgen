"""Compute per-class FID using clean-fid on matching class folders."""
import argparse
from pathlib import Path
from cleanfid import fid
from _evaluation import CLASSES, folder_counts, write_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-dir", required=True, type=Path)
    parser.add_argument("--generated-dir", required=True, type=Path)
    parser.add_argument("--output", default="outputs/class_fid.json", type=Path)
    parser.add_argument("--mode", default="clean", choices=["clean", "legacy", "legacy_tensorflow"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rc, gc = folder_counts(args.real_dir), folder_counts(args.generated_dir)
    results, scores = {}, []
    for name in CLASSES:
        if rc[name] == 0 or gc[name] == 0:
            results[name] = {"fid": None, "real_count": rc[name], "generated_count": gc[name], "status": "skipped_empty_class"}
            continue
        score = float(fid.compute_fid(str(args.real_dir / name), str(args.generated_dir / name), mode=args.mode, num_workers=0, batch_size=args.batch_size, device=args.device))
        results[name] = {"fid": score, "real_count": rc[name], "generated_count": gc[name], "status": "computed"}
        scores.append(score)
    payload = {"metric": "class_conditional_fid", "mode": args.mode, "per_class": results,
               "macro_fid": sum(scores) / len(scores) if scores else None,
               "classes_scored": len(scores), "classes_total": len(CLASSES),
               "warning": "FID is sample-size and preprocessing sensitive; inspect counts and use a sufficiently large evaluation set."}
    write_json(args.output, payload)
    print(f"Wrote FID results: {args.output}")

if __name__ == "__main__":
    main()
