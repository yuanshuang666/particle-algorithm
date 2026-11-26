import argparse
from pathlib import Path
import torch
from PIL import Image, ImageDraw
import torchvision.transforms.functional as TF
from srafnet.model import SRAFNet
from srafnet.inference import decode_predictions


def main():
    p = argparse.ArgumentParser(description="Run SRAF-Net inference on one image or a folder")
    p.add_argument("--weights", required=True); p.add_argument("--source", required=True)
    p.add_argument("--output", default="runs/predict"); p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5); p.add_argument("--img-size", type=int, default=640)
    a = p.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.weights, map_location=device, weights_only=False)
    names = ckpt["classes"]; size = a.img_size or ckpt.get("img_size", 640)
    model = SRAFNet(len(names)).to(device); model.load_state_dict(ckpt["model"]); model.eval()
    src = Path(a.source); files = [src] if src.is_file() else sorted(x for x in src.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    for path in files:
        im = Image.open(path).convert("RGB"); ow, oh = im.size
        tensor = TF.to_tensor(im.resize((size, size), Image.BILINEAR)).unsqueeze(0).to(device)
        with torch.no_grad(): outputs, _ = model(tensor)
        pred = decode_predictions(outputs, size, a.conf, a.iou)[0]
        draw = ImageDraw.Draw(im)
        for box, score, label in zip(pred["boxes"].cpu(), pred["scores"].cpu(), pred["labels"].cpu()):
            x1,y1,x2,y2 = box.tolist(); x1*=ow/size; x2*=ow/size; y1*=oh/size; y2*=oh/size
            draw.rectangle([x1,y1,x2,y2], outline="red", width=3)
            draw.text((x1, max(0,y1-14)), f"{names[int(label)]} {float(score):.2f}", fill="red")
        im.save(out / f"{path.stem}_pred.jpg", quality=95)
        print(f"{path.name}: {len(pred['boxes'])} detections")

if __name__ == "__main__": main()
