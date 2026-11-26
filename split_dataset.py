"""Create deterministic 60/20/20 COCO annotation splits without copying images."""
import argparse, json, random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--annotations", required=True, help="Original COCO instances JSON")
p.add_argument("--output", default="data/splits"); p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
data = json.loads(Path(a.annotations).read_text(encoding="utf-8"))
images = list(data["images"]); random.Random(a.seed).shuffle(images)
n = len(images); n_train = int(n * .6); n_val = int(n * .2)
parts = {"train": images[:n_train], "val": images[n_train:n_train+n_val], "test": images[n_train+n_val:]}
out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
for name, ims in parts.items():
    ids = {im["id"] for im in ims}
    result = {"info": data.get("info", {}), "licenses": data.get("licenses", []),
              "images": ims, "annotations": [x for x in data.get("annotations", []) if x["image_id"] in ids],
              "categories": data["categories"]}
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(name, len(ims), "images")
