"""
Builds hema_pretrain.zip from the datasets in Pretrain_data/.

Filters each dataset to only blade-relevant classes and remaps them all
to class 0 "blade". The fencing dataset is repeated 3x so the model
sees the correct context (two fencers, HEMA gear, sport fencing) more often.

Dataset sources and what gets kept:
  Fencing detection.yolov8.zip  -> Weapon (class 3)           x 3 copies
  sword.yolov8.zip              -> blunt (2), knife (5)
  Weapon detector.yolov8.zip    -> Sword (5)
  melee-weapon.yolov8.zip       -> melee-weapon (0)  - keep all
  weapon detection.yolov8.zip   -> Sword (8)

Run from the project folder:
    python make_pretrain_zip.py
"""

import re, zipfile, shutil, tempfile
from pathlib import Path

ROOT         = Path(__file__).parent
PRETRAIN_DIR = ROOT / "Pretrain_data"
OUT          = ROOT / "hema_pretrain.zip"

# Each entry: zip filename, {class_index_to_keep, ...}, repeat count, friendly label
# repeat=3 for fencing -> those images appear 3x in the combined dataset
SOURCES = [
    {
        "zip":    "Fencing detection.yolov8.zip",
        # names: ['Left Fencer','Mid line','Right Fencer','Weapon','scoreboard']
        "keep":   {3},          # Weapon only
        "repeat": 3,            # highest priority - correct sport context
        "label":  "fencing",
    },
    {
        "zip":    "sword.yolov8.zip",
        # names: ['0','ball','blunt','bottle','gun','knife','scissor']
        "keep":   {2, 5},       # blunt, knife - most blade-like
        "repeat": 1,
        "label":  "sword",
    },
    {
        "zip":    "Weapon detector.yolov8.zip",
        # names: ['HandGun','Knife','Rifle','SMG','ShotGun','Sword']
        "keep":   {5},          # Sword only
        "repeat": 1,
        "label":  "weapon_detector",
    },
    {
        "zip":    "melee-weapon.yolov8.zip",
        # names: ['melee-weapon'] - single class, all melee weapons
        "keep":   {0},
        "repeat": 1,
        "label":  "melee",
    },
    {
        "zip":    "weapon detection.yolov8.zip",
        # names: ['Automatic Rifle','Bazooka','Grenade Launcher','Handgun',
        #         'Knife','SMG','Shotgun','Sniper','Sword']
        "keep":   {8},          # Sword only - skip all guns
        "repeat": 1,
        "label":  "weapon_detection",
    },
]

DATA_YAML = (
    "train: train/images\n"
    "val:   val/images\n"
    "nc: 1\n"
    "names:\n"
    "  0: blade\n"
)


def process_zip(src_zip: Path, keep_classes: set, label: str,
                repeat: int, tmp: Path) -> list[tuple[Path, Path]]:
    """Extract, filter, and optionally repeat one source zip.
    Returns list of (img_path, lbl_path) pairs."""
    pairs = []
    kept = skipped_no_lbl = skipped_no_blade = 0

    with zipfile.ZipFile(src_zip) as zf:
        all_names = set(zf.namelist())
        imgs = [n for n in all_names
                if n.lower().endswith(('.jpg', '.jpeg', '.png'))]

        for img_arc in imgs:
            parts    = Path(img_arc).parts   # e.g. ('train','images','abc.jpg')
            split    = parts[0]              # train / valid / test
            img_name = parts[-1]
            lbl_arc  = f"{split}/labels/{Path(img_name).stem}.txt"

            if lbl_arc not in all_names:
                skipped_no_lbl += 1
                continue

            raw   = zf.read(lbl_arc).decode("utf-8").strip()
            lines = [l for l in raw.splitlines() if l.strip()]

            new_lines = []
            for line in lines:
                parts_l = line.split()
                if not parts_l:
                    continue
                if int(parts_l[0]) in keep_classes:
                    new_lines.append("0 " + " ".join(parts_l[1:]))

            if not new_lines:
                skipped_no_blade += 1
                continue

            out_split = "valid" if split == "valid" else "train"

            for copy_n in range(repeat):
                suffix   = f"_x{copy_n}" if copy_n > 0 else ""
                stem     = Path(img_name).stem
                ext      = Path(img_name).suffix
                # Sanitize: replace chars Kaggle forbids in zip entry names
                safe_stem = re.sub(r'[&%#@!\'\" ]', '_', stem)
                out_name = f"{label}_{safe_stem}{suffix}{ext}"

                img_dst = tmp / out_split / "images" / out_name
                lbl_dst = tmp / out_split / "labels" / (f"{label}_{safe_stem}{suffix}.txt")
                img_dst.parent.mkdir(parents=True, exist_ok=True)
                lbl_dst.parent.mkdir(parents=True, exist_ok=True)

                img_dst.write_bytes(zf.read(img_arc))
                lbl_dst.write_text("\n".join(new_lines))
                pairs.append((img_dst, lbl_dst))
            kept += 1

    total = kept * repeat
    print(f"  {src_zip.name[:40]:40s}  {kept} images x {repeat} = {total:4d}  "
          f"| skipped: {skipped_no_blade} no blade, {skipped_no_lbl} no label")
    return pairs


def main():
    if OUT.exists():
        OUT.unlink()
        print(f"Deleted old {OUT.name}")

    tmp = Path(tempfile.mkdtemp(prefix="hema_pretrain_"))
    all_pairs: list[tuple[Path, Path]] = []

    print("Filtering and merging datasets...\n")
    for src in SOURCES:
        zip_path = PRETRAIN_DIR / src["zip"]
        if not zip_path.exists():
            print(f"  WARNING: {src['zip']} not found in Pretrain_data/ - skipping")
            continue
        pairs = process_zip(
            zip_path, src["keep"], src["label"], src["repeat"], tmp
        )
        all_pairs.extend(pairs)

    if not all_pairs:
        print("ERROR: No pairs found. Check that zips are in Pretrain_data/")
        shutil.rmtree(tmp, ignore_errors=True)
        return

    print(f"\nTotal images in combined dataset: {len(all_pairs)}")

    # Count per source for summary
    fencing_count = sum(1 for p, _ in all_pairs if "fencing" in p.stem)
    print(f"  Fencing (x3 priority): {fencing_count}")
    print(f"  Other sources        : {len(all_pairs) - fencing_count}")

    print("\nBuilding zip...")
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.yaml", DATA_YAML)
        for img, lbl in all_pairs:
            zf.write(img, img.relative_to(tmp).as_posix())
            zf.write(lbl, lbl.relative_to(tmp).as_posix())
            count += 2
            if count % 200 == 0:
                print(f"  {count // 2} pairs zipped...")

    shutil.rmtree(tmp, ignore_errors=True)
    size_mb = OUT.stat().st_size / 1024 / 1024
    print(f"\nDone -- {len(all_pairs)} pairs -> {OUT.name}  ({size_mb:.1f} MB)")
    print("\nNext steps:")
    print("  1. Upload hema_pretrain.zip to Kaggle as dataset 'hema-pretrain'")
    print("  2. Run kaggle_pretrain_script.py  (Run 1) -> download pretrain_best.pt")
    print("  3. Rename pretrain_best.pt -> blade_pretrained.pt -> drop in models/")
    print("  4. Run kaggle_training_script.py  (Run 2) -- picks it up automatically")


if __name__ == "__main__":
    main()
