import argparse
import glob
import os
import shutil

import yaml
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets", "lanyard")
OUT_PT = os.path.join(BASE_DIR, "lanyard.pt")


def fixed_yaml():
    found = glob.glob(os.path.join(DATA_DIR, "**", "data.yaml"), recursive=True)
    if not found:
        raise SystemExit(f"no data.yaml under {DATA_DIR}, unzip the Roboflow download there")
    src = found[0]
    root = os.path.dirname(src)
    with open(src) as f:
        data = yaml.safe_load(f)
    data["path"] = root
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        if os.path.isdir(os.path.join(root, name, "images")):
            data[split] = f"{name}/images"
        else:
            data.pop(split, None)
    if "val" not in data:
        data["val"] = data["train"]
    out = os.path.join(root, "data_fixed.yaml")
    with open(out, "w") as f:
        yaml.safe_dump(data, f)
    print(f"[train] classes: {data.get('names')}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()

    if not args.export:
        model = YOLO(args.model)
        res = model.train(data=fixed_yaml(), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                          device=args.device, project=os.path.join(BASE_DIR, "runs"), name="lanyard",
                          exist_ok=True, patience=25, fliplr=0.5, degrees=10, hsv_v=0.5)
        shutil.copy(os.path.join(res.save_dir, "weights", "best.pt"), OUT_PT)
        print(f"[train] saved {OUT_PT}")
    else:
        YOLO(OUT_PT).export(format="ncnn", imgsz=args.imgsz)
        print(f"[train] ncnn model in {os.path.join(BASE_DIR, 'lanyard_ncnn_model')}")


if __name__ == "__main__":
    main()
