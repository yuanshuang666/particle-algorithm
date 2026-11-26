"""COCO-style dataset loader (bbox format [x,y,w,h], category ids remapped to 0..C-1)."""
import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class CocoWearDataset(Dataset):
    def __init__(self, annotation_file, image_root, image_size=640, augment=False):
        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root)
        self.image_size = image_size
        self.augment = augment
        data = json.loads(self.annotation_file.read_text(encoding="utf-8"))
        self.images = data["images"]
        self.categories = sorted(data["categories"], key=lambda x: x["id"])
        self.cat_to_label = {c["id"]: i for i, c in enumerate(self.categories)}
        self.label_to_name = [c["name"] for c in self.categories]
        self.ann_by_image = {im["id"]: [] for im in self.images}
        for ann in data.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            self.ann_by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        path = self.image_root / info["file_name"]
        image = Image.open(path).convert("RGB")
        ow, oh = image.size
        boxes, labels = [], []
        for ann in self.ann_by_image.get(info["id"], []):
            x, y, w, h = ann["bbox"]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(ow, x + w), min(oh, y + h)
            if x2 > x1 and y2 > y1 and ann["category_id"] in self.cat_to_label:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.cat_to_label[ann["category_id"]])
        if self.augment:
            # Random crop (training only); clipped boxes are retained if enough area remains.
            import random
            crop_w = random.uniform(0.8, 1.0) * ow
            crop_h = random.uniform(0.8, 1.0) * oh
            left = random.uniform(0, max(0, ow - crop_w))
            top = random.uniform(0, max(0, oh - crop_h))
            right, bottom = left + crop_w, top + crop_h
            image = image.crop((int(left), int(top), int(right), int(bottom)))
            cropped_boxes, cropped_labels = [], []
            for b, label in zip(boxes, labels):
                x1, y1 = max(b[0], left), max(b[1], top)
                x2, y2 = min(b[2], right), min(b[3], bottom)
                if (x2 - x1) * (y2 - y1) >= 0.25 * max((b[2]-b[0])*(b[3]-b[1]), 1):
                    cropped_boxes.append([x1-left, y1-top, x2-left, y2-top])
                    cropped_labels.append(label)
            boxes, labels = cropped_boxes, cropped_labels
            cw, ch = image.size
            sx, sy = self.image_size / cw, self.image_size / ch
            boxes = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes]
            image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
            if random.random() < 0.5:
                image = TF.hflip(image)
                boxes = [[self.image_size - b[2], b[1], self.image_size - b[0], b[3]] for b in boxes]
            if random.random() < 0.25:
                image = TF.rotate(image, 90)
                boxes = [[b[1], self.image_size - b[2], b[3], self.image_size - b[0]] for b in boxes]
        else:
            sx, sy = self.image_size / ow, self.image_size / oh
            boxes = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes]
            image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image = TF.to_tensor(image)
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(labels, dtype=torch.long),
                  "image_id": torch.tensor([info["id"]]),
                  "orig_size": torch.tensor([oh, ow])}
        return image, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
