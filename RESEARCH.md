# Research Brief (`RESEARCH.md`)

> **Code licence note:** No source code from any paper listed below was copied or used in this project. All cloaking, alignment, and scoring code in this repository was written independently using standard PyTorch / NumPy / Pillow / ONNX Runtime primitives.

## 1. Literature Review (Verified Titles & Links)

| Method | Authors / Venue | Verified Link | Core Idea | Notes / Limitations |
|---|---|---|---|---|
| **Fawkes** | Shan et al., USENIX Security 2020 | [arXiv:2002.08327](https://arxiv.org/abs/2002.08327) | DSSIM-bounded cloaking aimed at poisoning unauthorized FR training | Targets training-time scraping; later shown vulnerable to purifiers (PuFace). |
| **LowKey** | Cherepanova et al., ICLR 2021 | [arXiv:2101.07922](https://arxiv.org/abs/2101.07922) | Ensemble surrogates + LPIPS perceptual penalty + Gaussian smoothing | Tested on FaceScrub against commercial APIs. |
| **Chameleon** | Chow et al., ECCV 2024 | [arXiv:2407.13975](https://arxiv.org/abs/2407.13975) | Single reusable personalized privacy mask (P3-Mask) via cross-image optimization | Not used in v1; relevant future study for slow CPUs. |
| **Wrong Input, Wrong Threshold** | Parlayıcı et al., 2026 | [arXiv:2611.21923](https://arxiv.org/abs/2611.21923) | Re-evaluates adversarial facial privacy through realistic detect→align→crop pipelines and fixed-FAR thresholds | Recommends differentiable alignment inside optimization and paired cosine shift. Standard transfer attack lost 56% dodging protection when re-scored realistically. |
| **Sibling-Attack** | Li et al., CVPR 2023 | [arXiv:2303.12512](https://arxiv.org/abs/2303.12512) | Multi-task transferable adversarial attacks against face recognition | Motivates surrogate diversity. |
| **OPOM** | Zhong & Deng, 2022/2023 | [arXiv:2205.11981](https://arxiv.org/abs/2205.11981) | One Person One Mask — universal class-wise mask pushing away from source identity subspace | Motivates pushing away from identity rather than toward a real person. |
| **MI-FGSM** | Dong et al., CVPR 2018 | [arXiv:1710.06081](https://arxiv.org/abs/1710.06081) | Boosting adversarial attacks with momentum | Stabilizes iterative gradient updates. |
| **DI-FGSM** | Xie et al., CVPR 2019 | [arXiv:1803.06978](https://arxiv.org/abs/1803.06978) | Input diversity (random resizing and padding) for transferability | Inspired EoT resize/crop. |
| **TI-FGSM** | Dong et al., CVPR 2019 | [arXiv:1904.02884](https://arxiv.org/abs/1904.02884) | Translation-invariant attacks via gradient convolution | Reference for spatial invariance. |
| **PuFace** | Wen, 2024 | [arXiv:2406.02253](https://arxiv.org/abs/2406.02253) | Image purifier countering facial cloaking attacks | Demonstrates why JPEG/denoiser testing matters and cloaking cannot guarantee non-matching. |

## 2. Photo-Sharing Platform Processing
Social/messaging platforms resize and re-compress uploaded photos via JPEG. Exact server-side compression parameters change frequently and are **UNVERIFIED** here; this repository tests against JPEG qualities **90, 70, and 50** as practical robustness stress checks.
