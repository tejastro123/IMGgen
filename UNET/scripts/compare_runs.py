"""Compare class-wise FID across run folders using one shared real reference."""
import argparse, csv, json
from pathlib import Path
from cleanfid import fid
from _evaluation import CLASSES, folder_counts, image_files

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--real-dir", required=True, type=Path)
    parser.add_argument("--output", default="outputs/run_comparison.csv", type=Path)
    parser.add_argument("--mode", default="clean", choices=["clean", "legacy", "legacy_tensorflow"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        meta_path, gen_root = run_dir / "metadata.json", run_dir / "generated"
        if not meta_path.exists() or not gen_root.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        row = {"run_id": meta.get("run_id", run_dir.name)}
        for key in ("checkpoint", "weights", "sampler", "sampling_steps", "cfg_scale", "eta", "seed", "images_per_class", "resolution"):
            row[key] = meta.get(key, "")
        counts, scores = folder_counts(gen_root), []
        for name in CLASSES:
            real_dir, fake_dir = args.real_dir / name, gen_root / name
            if counts[name] == 0 or not image_files(real_dir):
                score = None
            else:
                score = float(fid.compute_fid(str(real_dir), str(fake_dir), mode=args.mode, num_workers=0, batch_size=args.batch_size, device=args.device))
                scores.append(score)
            row[f"fid_{name}"] = score
        row["macro_fid"] = sum(scores) / len(scores) if scores else None
        row["classes_scored"] = len(scores)
        rows.append(row)
    if not rows:
        raise SystemExit("No valid run folders found. See README metadata/folder schema.")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote comparison: {args.output}")

if __name__ == "__main__":
    main()
