import torch

STRIDES = (8, 16, 32)


def box_iou_one_to_many(box, boxes):
    x1 = torch.maximum(box[0], boxes[:, 0]); y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2]); y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    a = (box[2]-box[0]).clamp(min=0) * (box[3]-box[1]).clamp(min=0)
    b = (boxes[:,2]-boxes[:,0]).clamp(min=0) * (boxes[:,3]-boxes[:,1]).clamp(min=0)
    return inter / (a + b - inter + 1e-7)


def nms(boxes, scores, iou_threshold=0.5):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i)
        if order.numel() == 1: break
        rest = order[1:]
        order = rest[box_iou_one_to_many(boxes[i], boxes[rest]) <= iou_threshold]
    return torch.stack(keep) if keep else torch.empty(0, dtype=torch.long, device=boxes.device)


def decode_predictions(outputs, image_size=640, conf_threshold=0.25, iou_threshold=0.5, max_det=300):
    batch = outputs[0].shape[0]
    num_classes = outputs[0].shape[1] - 5
    results = []
    for bi in range(batch):
        all_boxes, all_scores, all_labels = [], [], []
        for pred, stride in zip(outputs, STRIDES):
            _, _, h, w = pred.shape
            p = pred[bi].permute(1, 2, 0)
            yy, xx = torch.meshgrid(torch.arange(h, device=p.device), torch.arange(w, device=p.device), indexing="ij")
            cx = (p[..., 0].sigmoid() + xx) * stride
            cy = (p[..., 1].sigmoid() + yy) * stride
            bw = p[..., 2].sigmoid() * image_size
            bh = p[..., 3].sigmoid() * image_size
            obj = p[..., 4].sigmoid()
            cls_prob = p[..., 5:].sigmoid()
            scores, labels = (obj[..., None] * cls_prob).max(dim=-1)
            mask = scores > conf_threshold
            if mask.any():
                boxes = torch.stack([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2], dim=-1)[mask]
                boxes[:, [0,2]] = boxes[:, [0,2]].clamp(0, image_size)
                boxes[:, [1,3]] = boxes[:, [1,3]].clamp(0, image_size)
                all_boxes.append(boxes); all_scores.append(scores[mask]); all_labels.append(labels[mask])
        if not all_boxes:
            results.append({"boxes": torch.empty((0,4)), "scores": torch.empty(0), "labels": torch.empty(0,dtype=torch.long)})
            continue
        boxes, scores, labels = torch.cat(all_boxes), torch.cat(all_scores), torch.cat(all_labels)
        keep_all = []
        for label in labels.unique():
            idx = torch.where(labels == label)[0]
            keep_all.append(idx[nms(boxes[idx], scores[idx], iou_threshold)])
        keep = torch.cat(keep_all)
        keep = keep[scores[keep].argsort(descending=True)[:max_det]]
        results.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
    return results
