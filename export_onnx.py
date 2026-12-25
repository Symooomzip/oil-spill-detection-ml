"""Export a trained segmentation checkpoint so the website in docs/ can run it.

    python export_onnx.py --model VMUNet --weights OilSpillProject/VMUNet_best.pth

Writes docs/models/<model>.onnx and lists it in docs/models/manifest.json.
The graph takes a normalised 1x3x224x224 image and returns 1x1x224x224 oil
probabilities. Weights are stored as float16 to halve the download and are cast
back to float32 when the model loads.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
from onnx import TensorProto, helper, numpy_helper

# Same networks as oil_spill_gradio_app.py. Later encoders are its fallbacks.
MODELS = {
    "VMUNet": (smp.Unet, ["mit_b2", "resnet50"]),
    "UNetPlusPlus": (smp.UnetPlusPlus, ["efficientnet-b7"]),
    "TransUNet": (smp.DeepLabV3Plus, ["mit_b3", "resnet101"]),
    "UMamba": (smp.Unet, ["efficientnet-b3"]),
    "MultiCBAM": (smp.UnetPlusPlus, ["efficientnet-b4"]),
}
SITE = Path(__file__).resolve().parent / "docs" / "models"
SERVER = Path(__file__).resolve().parent / "deploy" / "aws" / "models"
GITHUB_LIMIT_MB = 100


class OilProbability(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        # The networks end in a softmax, so channel 1 is already the oil probability.
        return self.net(image)[:, 1:2]


def load(name, weights):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state.get("state_dict", state))
    state = {k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
    arch, encoders = MODELS[name]
    errors = []
    for encoder in encoders:
        try:
            net = arch(encoder_name=encoder, encoder_weights=None, classes=2, activation="softmax")
            net.load_state_dict(state)  # strict: a partial match would give silent nonsense
            print(f"Loaded {weights} into {arch.__name__} with {encoder}")
            return OilProbability(net).eval()
        except (RuntimeError, ValueError, KeyError) as e:
            errors.append(f"{encoder}: {str(e)[:400]}")
    raise SystemExit(f"{weights} does not match {name}.\n" + "\n".join(errors))


def store_as_float16(path):
    model = onnx.load(path)
    casts = []
    for init in model.graph.initializer:
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1024:
            continue
        name, small = init.name, init.name + "_f16"
        limit = np.finfo(np.float16).max
        half = np.clip(numpy_helper.to_array(init), -limit, limit).astype(np.float16)
        init.CopyFrom(numpy_helper.from_array(half, small))
        casts.append(helper.make_node("Cast", [small], [name], to=TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--server", action="store_true",
                    help="full-precision copy for the AWS server only, without adding it to the site")
    args = ap.parse_args()
    if not args.weights.is_file():
        raise SystemExit(f"No checkpoint at {args.weights}")

    net = load(args.model, args.weights)
    folder = SERVER if args.server else SITE
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{args.model}.onnx"
    image = torch.randn(1, 3, 224, 224)
    torch.onnx.export(net, (image,), str(out), input_names=["image"], output_names=["oil"],
                      opset_version=17, dynamo=False)
    if not args.server:
        store_as_float16(str(out))

    with torch.no_grad():
        want = net(image).numpy()
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"image": image.numpy()})[0]
    diff = float(np.abs(want - got).max())
    if diff > 0.02:
        out.unlink()
        raise SystemExit(f"Exported network disagrees with PyTorch by {diff:.3f}. Nothing was added to the site.")

    size = out.stat().st_size / 1e6
    print(f"Wrote {out} ({size:.0f} MB), largest difference from PyTorch {diff:.5f}")
    if args.server:
        return
    if size >= GITHUB_LIMIT_MB:
        print("GitHub refuses files over 100 MB, so this one was not added to the site list.\n"
              "Open it with 'Load ONNX model' on the page, or export a smaller network such as VMUNet.")
        return

    manifest = SITE / "manifest.json"
    site = json.loads(manifest.read_text()) if manifest.exists() else {"models": []}
    listed = site["models"]
    listed = [m for m in listed if m["id"] != args.model]
    listed.append({"id": args.model, "name": args.model, "file": out.name, "megabytes": round(size), "size": 224})
    order = list(MODELS)  # best validation IoU first
    listed.sort(key=lambda m: order.index(m["id"]))
    manifest.write_text(json.dumps({**site, "models": listed}, indent=2) + "\n")
    print(f"Added to {manifest}")


if __name__ == "__main__":
    main()
