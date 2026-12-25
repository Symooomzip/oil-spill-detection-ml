# Oil spill detection

**[Open the live demo](https://symooomzip.github.io/oil-spill-detection-ml/)**

[![The website: a boat cutting through an oil slick under the headline "Find oil spills from above"](docs/preview.jpg)](https://symooomzip.github.io/oil-spill-detection-ml/)

[![Tests](https://github.com/Symooomzip/oil-spill-detection-ml/actions/workflows/test.yml/badge.svg)](https://github.com/Symooomzip/oil-spill-detection-ml/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-0c2629)
![AWS Lambda](https://img.shields.io/badge/AWS-Lambda-ff5c1f)

Deep learning models that outline oil spills in aerial and satellite images, and a website to try them. Visitors install and download nothing: the models run on AWS.

## What the website does

- **Detects and measures.** Open a photo, paste one, or pick a sample. The page outlines the slick, measures its area and exports the image or mask.
- **Runs real networks.** All five segmentation models run on AWS Lambda. Radar-style samples use a classical dark-spot detector, because the networks learned from colour photos.
- **Forecasts the drift.** Set the wind and current, and watch where the detected slick goes next.
- **Shows its work.** The four steps from image to area play live on whatever image is loaded.
- **Has a live ocean.** The hero is a WebGL fluid simulation with thin-film colours. Steer the boat through the oil, and watch the film stain the headline.

## Screenshots

**Detector:** five slicks outlined and measured in an aerial photo by U-Mamba.

![The detector: orange outlines around five oil slicks near a boat, with the measured area beside them](docs/screenshots/detector.jpg)

**Drift forecast:** where the same slicks go over the next minutes.

![The drift forecast: the slicks move right and spread out, with a line showing the path](docs/screenshots/drift.jpg)

**Results:** every network's score and training curve.

![The results section: a ranked list of the five networks beside their validation curves](docs/screenshots/results.jpg)

## Frontend

The website code is in [`docs/`](docs): the page ([`index.html`](docs/index.html)), its styles ([`style.css`](docs/style.css)) and the scripts ([`js/`](docs/js)).

The site is plain HTML, CSS and JavaScript with no build step. It works on phones and respects reduced-motion settings.

## Results

Five segmentation networks were trained for 30 epochs. IoU is the overlap between the predicted slick and the hand-drawn one, from 0 to 1.

| Network | Built from | Test IoU | Best validation IoU |
| --- | --- | --- | --- |
| MultiCBAM | UNet++, EfficientNet-B4 | **0.823** | 0.844 |
| U-Mamba | U-Net, EfficientNet-B3 | 0.822 | 0.844 |
| UNet++ | UNet++, EfficientNet-B7 | 0.810 | 0.866 |
| VMUNet | U-Net, MiT-B2 | 0.762 | **0.877** |
| TransUNet | DeepLabV3+, MiT-B3 | 0.676 | 0.845 |

Test IoU is the average per image over the 65 test photos that have an oil outline. The names come from the papers that inspired each model; the "Built from" column says what the code actually uses.

![Training curves of the segmentation models](segmentation_results.png)

### Known limits

- **The test set is easier than it looks.** 53 of the 72 test photos come from a source photo that is also in the training set, and validation has only 8 images. Expect lower scores on new places.
- **The classifiers' 100% accuracy is not meaningful.** The label code counts only category 1 as oil, so all 8 validation images were labelled "no oil" although all of them contain oil.
- **The Dice loss applies a second softmax.** The networks already end in one, so even a perfect mask scores about 0.47 on the validation set. This explains why the loss curves flatten there.
- **The drift forecast is a first estimate.** It adds the current to 3% of the wind and spreads the oil with Okubo's scale-dependent mixing. It leaves out tides, coastlines, evaporation and the Earth's rotation.

This is a research demo. Do not use it to direct a spill response.

## How it works

```
browser (GitHub Pages)                      AWS Lambda (container, CPU)
  shrinks the photo to 224 x 224   ----->     runs the chosen network
  draws, measures, forecasts       <-----     returns one oil score per pixel
```

- Only the 224-pixel copy is sent. The server keeps it in memory while it works and stores nothing.
- A photo takes about one second from upload to outline, measured on the live site with the server awake.
- The page wakes the server when it opens. After a quiet period, waking up and loading a network takes longer than usual.
- If the server is down, the page offers to run U-Mamba, MultiCBAM or TransUNet in the browser. That download (25 to 91 MB) only starts if the visitor picks it.

## Run the website locally

```bash
git clone https://github.com/Symooomzip/oil-spill-detection-ml.git
cd oil-spill-detection-ml
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. On localhost the page looks for the model server on port 9000. Start it in a second terminal:

```bash
pip install onnxruntime numpy
python deploy/aws/server.py
```

Tests need Node.js 22 or newer:

```bash
npm test
python -m unittest discover tests
```

### Add your own network

```bash
pip install -r requirements.txt
python export_onnx.py --model VMUNet --weights OilSpillProject/VMUNet_best.pth
```

The script checks the exported network against PyTorch, writes it to `docs/models/` and adds it to the site. You can also open any `.onnx` file directly on the page.

Add `--server` to export a full-precision copy for AWS only, for networks that are too big for GitHub.

### Deploy

**Site:** GitHub Pages serves the `/docs` folder (Settings > Pages > Deploy from a branch).

**Models:** the server uses its own full-precision copies, which load faster. Create them by running `export_onnx.py --server` once per network. Then, with Docker running and the AWS CLI signed in:

```bash
docker build --platform linux/amd64 --provenance=false --sbom=false -t oil-spill-api:latest -f deploy/aws/Dockerfile .
python deploy/aws/deploy.py
```

Put the printed address in `docs/models/manifest.json` as `api`. The endpoint is public. It answers only requests that name this site as their origin, and it limits each visitor per hour, but neither is real authentication. To pause it:

```bash
aws lambda put-function-concurrency --region eu-north-1 --function-name oil-spill-api --reserved-concurrent-executions 0
```

## Train the models

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a GPU, install PyTorch first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

The dataset downloads by itself and needs a free Roboflow API key:

```bash
# Windows (PowerShell)
$env:ROBOFLOW_API_KEY="your_key"
# Linux and macOS
export ROBOFLOW_API_KEY=your_key
```

Then train, or open the Gradio app on the trained weights:

```bash
python run_training.py
python oil_spill_gradio_app.py   # http://localhost:7860
```

Weights are saved in `OilSpillProject/` as `*_best.pth` and `*_final.pth`. They are too large for this repository.

## Project structure

```
├── docs/                      The website (GitHub Pages)
│   ├── index.html, style.css
│   ├── js/
│   │   ├── app.js             Starts every section
│   │   ├── ocean.js           Hero: oil simulation, floating headline, boat
│   │   ├── detector.js        Detector interface
│   │   ├── detect.js          Dark-spot baseline, AWS and ONNX runners, outlines
│   │   ├── drift.js           Drift forecast
│   │   ├── pipeline.js        The four live steps
│   │   ├── chart.js           Training curves
│   │   └── scenes.js          Synthetic radar samples
│   ├── models/                Exported networks and their manifest
│   └── screenshots/           Images for this README
├── deploy/aws/                Model server for AWS Lambda and its deploy script
├── tests/                     Website and server tests
├── main.py                    Datasets, models and training loops
├── run_training.py            Full training run and report
├── helper_functions.py        Evaluation and report helpers
├── oil_spill_gradio_app.py    Local app for all trained models
├── export_onnx.py             Converts a checkpoint for the website
└── REPORT.md                  Training report
```

## Dataset

[Oil Spill Detection](https://universe.roboflow.com/mon-ehjb6/oil-spill-detection-gajxc) on Roboflow, licensed CC BY 4.0. It has 2,487 training, 8 validation and 72 test images in COCO format.

## Credits

Built by Fakir Mohammed ([@Symooomzip](https://github.com/Symooomzip)) with [PyTorch](https://pytorch.org/), [timm](https://github.com/huggingface/pytorch-image-models), [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch), [ONNX Runtime](https://onnxruntime.ai/) and [Gradio](https://gradio.app/).

Released under the MIT License.
