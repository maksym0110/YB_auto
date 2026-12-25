"""(v1.0 MVP) Things that are not people, on a few frames: the detector that is installed anyway (Mask R-CNN v2, COCO classes), read once.

Runs in the vision interpreter: python -I -B detect.py JOB.json. The job names the picture files, the weights, the device and the report. It downloads
nothing and decides nothing about the scene; envpropose.py turns its boxes into proposals."""
import json
import sys
import time
from pathlib import Path


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.mask_rcnn import MaskRCNN_ResNet50_FPN_V2_Weights
    names = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta["categories"]
    t = time.time()
    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91, box_score_thresh=job["min_score"])
    model.load_state_dict(torch.load(job["weights"], map_location="cpu", weights_only=True))
    model.eval().to(job["device"])
    torch.set_grad_enabled(False)
    out = {}
    for frame, path in job["frames"].items():
        rgb = np.asarray(Image.open(path).convert("RGB")).copy()
        r = model([torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(job["device"])])[0]
        out[frame] = {"size": [rgb.shape[1], rgb.shape[0]],
                      "things": [{"label": names[int(k)], "score": round(float(s), 4), "box": [round(float(v), 1) for v in b]} for b, k, s in zip(r["boxes"].cpu(), r["labels"].cpu(), r["scores"].cpu())]}
    rep = {"schema": "yb.object-detections/1", "device": job["device"], "seconds": round(time.time() - t, 1), "weights_sha256": job["weights_sha256"], "min_score": job["min_score"], "frames": out}
    with open(job["report"], "x", encoding="utf-8") as fh:
        json.dump(rep, fh)


main()
