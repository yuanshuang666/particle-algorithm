"""YOLO-style grid loss used for this runnable engineering implementation."""
import torch
import torch.nn.functional as F

STRIDES = (8, 16, 32)


def build_targets(targets, feature_shapes, image_size, num_classes, device):
    packed = []
    for stride, (h, w) in zip(STRIDES, feature_shapes):
        obj = torch.zeros((len(targets), 1, h, w), device=device)
        box = torch.zeros((len(targets), 4, h, w), device=device)
        cls = torch.zeros((len(targets), num_classes, h, w), device=device)
        pos = torch.zeros((len(targets), 1, h, w), dtype=torch.bool, device=device)
        for bi, target in enumerate(targets):
            boxes = target["boxes"].to(device) / image_size
            labels = target["labels"].to(device)
            for b, label in zip(boxes, labels):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                bw, bh = b[2] - b[0], b[3] - b[1]
                size = (bw * bh).sqrt() * image_size
                # Size-aware assignment to P3/P4/P5; thresholds are implementation defaults.
                level = 0 if size < 64 else (1 if size < 160 else 2)
                if STRIDES[level] != stride:
                    continue
                gx, gy = cx * w, cy * h
                ix, iy = min(int(gx), w - 1), min(int(gy), h - 1)
                if pos[bi, 0, iy, ix]:
                    continue
                pos[bi, 0, iy, ix] = True
                obj[bi, 0, iy, ix] = 1.
                box[bi, :, iy, ix] = torch.tensor([gx - ix, gy - iy, bw, bh], device=device)
                cls[bi, int(label), iy, ix] = 1.
        packed.append((obj, box, cls, pos))
    return packed


def detection_loss(outputs, targets, image_size, num_classes):
    device = outputs[0].device
    shapes = [x.shape[-2:] for x in outputs]
    built = build_targets(targets, shapes, image_size, num_classes, device)
    total_box = torch.zeros((), device=device)
    total_obj = torch.zeros((), device=device)
    total_cls = torch.zeros((), device=device)
    for pred, (obj_t, box_t, cls_t, pos) in zip(outputs, built):
        box_p, obj_p, cls_p = pred[:, :4], pred[:, 4:5], pred[:, 5:]
        total_obj = total_obj + F.binary_cross_entropy_with_logits(obj_p, obj_t)
        if pos.any():
            decoded_xy = box_p[:, :2].sigmoid()
            decoded_wh = box_p[:, 2:4].sigmoid()
            pred_box = torch.cat([decoded_xy, decoded_wh], dim=1)
            target_box = box_t
            total_box = total_box + F.smooth_l1_loss(pred_box.permute(0,2,3,1)[pos[:,0]],
                                                      target_box.permute(0,2,3,1)[pos[:,0]])
            total_cls = total_cls + F.binary_cross_entropy_with_logits(
                cls_p.permute(0,2,3,1)[pos[:,0]], cls_t.permute(0,2,3,1)[pos[:,0]])
    total = 5.0 * total_box + 1.0 * total_obj + 1.0 * total_cls
    return total, {"box": float(total_box.detach()), "obj": float(total_obj.detach()),
                   "cls": float(total_cls.detach())}
