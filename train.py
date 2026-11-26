import argparse, json, random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from srafnet.model import SRAFNet
from srafnet.data import CocoWearDataset, collate_fn
from srafnet.loss import detection_loss


def run_epoch(model, loader, optimizer, device, image_size, num_classes, train=True):
    model.train(train)
    sums = {"loss": 0., "box": 0., "obj": 0., "cls": 0.}
    for images, targets in loader:
        images = images.to(device)
        with torch.set_grad_enabled(train):
            outputs, _ = model(images)
            loss, parts = detection_loss(outputs, targets, image_size, num_classes)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
        sums["loss"] += float(loss.detach())
        for k in ("box", "obj", "cls"): sums[k] += parts[k]
    n = max(len(loader), 1)
    return {k: v/n for k,v in sums.items()}


def main():
    p = argparse.ArgumentParser(description="Train SRAF-Net on COCO-format ferrographic images")
    p.add_argument("--train-json", required=True); p.add_argument("--val-json", required=True)
    p.add_argument("--images", required=True); p.add_argument("--output", default="runs/srafnet")
    p.add_argument("--epochs", type=int, default=200); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=640); p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CocoWearDataset(args.train_json, args.images, args.img_size, augment=True)
    val_ds = CocoWearDataset(args.val_json, args.images, args.img_size, augment=False)
    if train_ds.label_to_name != val_ds.label_to_name:
        raise ValueError("Train/validation category definitions do not match")
    names = train_ds.label_to_name; nc = len(names)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda", collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda", collate_fn=collate_fn)
    model = SRAFNet(num_classes=nc).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.937, weight_decay=0.0005, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, args.img_size, nc, True)
        va = run_epoch(model, val_loader, optimizer, device, args.img_size, nc, False)
        scheduler.step()
        record = {"epoch": epoch, "train": tr, "val": va, "lr": optimizer.param_groups[0]["lr"]}
        print(json.dumps(record))
        torch.save({"epoch": epoch, "model": model.state_dict(), "classes": names,
                    "img_size": args.img_size, "model_name": "SRAF-Net"}, out / "last.pt")
        if va["loss"] < best:
            best = va["loss"]
            torch.save({"epoch": epoch, "model": model.state_dict(), "classes": names,
                        "img_size": args.img_size, "model_name": "SRAF-Net"}, out / "best.pt")
        with (out / "history.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps(record)+"\n")
    print(f"Training complete. Best validation loss: {best:.5f}")

if __name__ == "__main__": main()
