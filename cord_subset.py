import hashlib
import json
import os
from pathlib import Path
from datasets import load_dataset

repo = "naver-clova-ix/cord-v2"
revision = os.environ["DOCPILOT_CORD_REVISION"]
root = Path("data") / "cord_sample"
root.mkdir(parents=True, exist_ok=False)  # refuses to overwrite a prior run
(root / "images").mkdir()
(root / "evaluator_gold").mkdir()

rows = load_dataset(repo, revision=revision, split="train", streaming=True)
manifest = {
    "dataset": repo, "revision": revision, "split": "train",
    "license": "CC BY 4.0",
    "source": "https://github.com/clovaai/cord",
    "attribution": "CORD dataset, Clova AI / NAVER Clova; see original paper and dataset license.",
    "changes": "First three training images saved as PNG; annotations unchanged.",
    "items": [],
}
for ordinal, row in enumerate(rows.take(3)):
    local_id = f"train-ordinal-{ordinal:04d}"
    image_path = root / "images" / f"{local_id}.png"
    row["image"].save(image_path)
    gold = json.loads(row["ground_truth"])
    (root / "evaluator_gold" / f"{local_id}.json").write_text(
        json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["items"].append({
        "local_id": local_id, "source_ordinal": ordinal,
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "image": str(image_path), "annotation_keys": sorted(gold),
    })
(root / "manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8")
print("Downloaded", len(manifest["items"]), "TRAIN examples to", root)
print("Labels are evaluator-only; no agent was run.")