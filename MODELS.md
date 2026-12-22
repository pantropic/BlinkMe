# BlinkMe Models & Datasets (`MODELS.md`)

All model weights are stored in `%LOCALAPPDATA%\BlinkMe\models` (outside the repository and never bundled in the installer). All datasets are stored in `%USERPROFILE%\BlinkMeData` (outside the repository and never committed or redistributed).

## 1. Models (Official Sources, Exact Sizes, SHA-256, and Licences)

| Role | Model | Official Source | Exact Size | SHA-256 | Licence (Exact Wording / Summary) |
|---|---|---|---|---|---|
| **Detector** | YuNet (`yunet_2023mar.onnx`) | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) | `232,589` B (`0.22 MB`) | `8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4` | `MIT License` (`Copyright (c) 2020 Shiqi Yu`) |
| **Full 1 / Light 1** | FaceNet (`facenet_vggface2.pt`, InceptionResnetV1) | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt) | `111,898,327` B (`106.71 MB`) | `281CEBCA8662831ADB987A874BDCB36E73F5B1C6DC5EE5878F305E985625D99B` | `MIT License` (`Copyright (c) 2019 Timothy Esler`); VGGFace2 training data non-commercial research |
| **Light 2** | AdaFace IR-18 (`adaface_ir18_webface4m.safetensors`) | [minchul/cvlface_adaface_ir18_webface4m](https://huggingface.co/minchul/cvlface_adaface_ir18_webface4m/resolve/main/model.safetensors) | `96,158,576` B (`91.70 MB`) | `3A416518B11ECE107B43385FC3678AAD1D4F2405FDE9F58F0BE7F530230E368B` | See AdaFace LICENSE below + WebFace4M data terms |
| **Full 2** | ArcFace (`arcface_w600k_r50.onnx`, from `buffalo_l.zip`) | [deepinsight/insightface](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) | `174,383,860` B (`166.31 MB`) | `4C06341C33C2CA1F86781DAB0E829F88AD5B64BE9FBA56E56BC9EBDEFC619E43` | MIT code; InsightFace pre-trained weights strictly non-commercial research only |
| **Full 3** | AdaFace IR-50 (`adaface_ir50_webface4m.safetensors`) | [minchul/cvlface_adaface_ir50_webface4m](https://huggingface.co/minchul/cvlface_adaface_ir50_webface4m/resolve/main/model.safetensors) | `174,544,600` B (`166.46 MB`) | `DA82E6E1DBE98CE23AFB78283B858AD65E32484A2BAC82E9ADAE298D04FF845D` | See AdaFace LICENSE below + WebFace4M data terms |
| **Validation / Scoring** | CurricularFace IR-101 (`curricularface_ir101.pth`) | [HuangYG123/CurricularFace](https://drive.google.com/open?id=1upOyrPzZ5OI3p6WkA5D5JFYCeiZuaPcp) | `260,837,256` B (`248.75 MB`) | `031EA0F7BA5F46905980CC446F0BBF9539E361246BFF95F7077EFFFE2F110E04` | `MIT License` (`Copyright (c) 2020 HuangYG123`); MS1MV2 data terms |
| **Checkpoint** | SFace (`sface_2021dec.onnx`) | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) | `38,696,353` B (`36.90 MB`) | `0BA9FBFA01B5270C96627C4EF784DA859931E02F04419C829E83484087C34E79` | `Apache License Version 2.0, January 2004`; training dataset: **UNVERIFIED** |
| **Perceptual Loss** | LPIPS (`v0.1/alex.pth` + `torchvision` AlexNet `alexnet-owt-7be5be79.pth`) | `lpips==0.1.4` / PyTorch Hub | `6 KB` bundled + `244,408,911` B (`233.09 MB`) PyTorch Hub cache | Managed by `lpips` / `torchvision` | `BSD-2-Clause` code; ImageNet-derived backbone caveats |

### Download Totals
- **Light Cloaking Set (`YuNet` + `FaceNet` + `AdaFace IR-18`):** `0.22 + 106.71 + 91.70` = **198.63 MB** (under 400 MB target; note first cloaking run also caches `torchvision` AlexNet `233.09 MB` in PyTorch Hub if not already present, bringing total one-time download to **431.72 MB**).
- **Full Cloaking Set (`YuNet` + `FaceNet` + `ArcFace R50` + `AdaFace IR-50`):** `0.22 + 106.71 + 166.31 + 166.46` = **439.70 MB** (+ `233.09 MB` AlexNet cache on first run if missing).
- **Validation / Scoring (`CurricularFace IR-101`, separate optional download):** **248.75 MB**.

### Exact AdaFace `LICENSE` Text (`mk-minchul/AdaFace/LICENSE`)
> Pretrained models
> -----------------
> The pretrained AdaFace models are free to use for non-commercial research.
>
> Commercial use of the models requires a license from Michigan State University.
> Contact MSU Technologies:
>   - Email: msut@msu.edu
>   - Web:   https://innovationcenter.msu.edu/contact/
>            (Area of Interest: Technology Commercialization/Licensing)
>
> Code
> ----
> The source code in this repository is released under the MIT License below.

---

## 2. Development Datasets (Never Bundled or Committed)

| Role | Dataset | Official Source | Size / SHA-256 | Licence / Terms |
|---|---|---|---|---|
| **Building & Tuning (Synthetic)** | **DigiFace-1M** (30 subjects extracted from P1; 2.8 GB zip deleted) | [microsoft/DigiFace1M](https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/subjects_0-1999_72_imgs.zip) | P1 zip `2802.42 MB`, `SHA256=29C5347F2287637C646EEE7A760CBC392763ECD804E7BB5A9BA6D557FA94F9B3` | `Research Use of Data Agreement v1.0` (`R-UDA`, non-commercial research; **public redistribution of sample images not clearly allowed**) |
| **Real-Photo Tests** | **CFP-FP** (500 people: 30 dev, 170 threshold, 150 cal, 150 test) | [cfpw.io](http://www.cfpw.io/cfp-dataset.zip) | `86,312,557` B (`82.31 MB`), `SHA256=666B87635E6AF028177AC72A85F03099FAC263BAF09C21F333FA445F930F65B1` | **UNVERIFIED (no licence stated on homepage)**; private local non-commercial testing only |
| **Strangers (Impostors)** | **FairFace** (`val/` + `fairface_label_val.csv`) | [joojs/fairface](https://github.com/joojs/fairface) | Zip `SHA256=654C9B042DEF71B70A63B4920B05CED0A5489DCFAEE75CA5AB5F5583FE451801`; CSV `447,631` B `SHA256=19906F6917373DC19385E23FF0BACB75767FD0F99569AE6201D268AF33D4C96B` | `CC BY 4.0` |
| **Skipped** | CALFW, CPLFW, AgeDB, EdgeFace | — | — | Skipped per user rules (no explicit licence / email / HTTP 401) |
