# TFV-MambaTraj

**Integrated Time-Frequency with Visual Attention Mamba Network via Triple-Encoding Schema for Pedestrian Trajectory Prediction**

Yujian Wang, Xinyi Meng, Xintao Ding, Biao Jie, and Wen Zhou

*Virtual Reality & Intelligent Hardware (VRIH)*

## Abstract

Pedestrian trajectory prediction from an egocentric perspective represents a critical component for autonomous driving systems; however, it faces significant challenges stemming from complex pedestrian motion patterns, variable scene conditions, and the inherent uncertainty of future behavior. Existing methods typically model historical trajectories primarily in the temporal domain and integrate multimodal encoding features without adequately considering complementary temporal and spectral motion representations or the complementarity of different modalities. To overcome these limitations, we propose TFV-MambaTraj, a comprehensive framework that integrates time-frequency analysis with spatial attention mechanisms for multi-hypothesis egocentric pedestrian trajectory prediction. The framework comprises three main components: (i) a Time-Frequency Bi-Mamba Motion Encoder that combines bidirectional Mamba blocks with Fourier analysis, adaptive spectral gating, and cross-domain attention; (ii) a Visual Spatio-Temporal Encoder using a shared lightweight CNN with temporal shift modules, geometry-guided spatial attention, and residual temporal convolutions to extract dynamic context from RGB sequences alongside pedestrian behavioral and attribute cues; and (iii) an Adaptive Multimodal Fusion module that weights the encoded modalities before multi-hypothesis trajectory decoding. Across component studies on JAAD and PIE, adaptive spectral gating and visual-attribute context consistently reduce long-horizon errors, adaptive fusion outperforms concatenation-based fusion while adjusting modality weights under visual degradation, and cross-domain attention yields gains primarily in center-error metrics and on PIE rather than across all metrics. Overall, TFV-MambaTraj achieves competitive long-horizon forecasting accuracy at low computational cost, supporting practical real-time egocentric deployment.

## Framework

![TFV-MambaTraj architecture](figures/architecture.png)

[Vector PDF](figures/architecture.pdf)

## Installation

Python 3.10–3.12 and a CUDA-capable GPU are recommended. Install the CUDA-enabled PyTorch and torchvision builds appropriate for your platform, then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

The original AND implementation uses a native PyTorch selective state-space fallback when `mamba_ssm` is unavailable. The recorded AND training configuration used this fallback. For the same implementation, use an environment without `mamba_ssm`.

## Datasets

Download and prepare the datasets using their official tools and instructions:

- [JAAD dataset and official processing tools](https://github.com/ykotseruba/JAAD)
- [PIE dataset and official processing tools](https://github.com/aras62/PIE)

For the included JAAD training entry point, point `--data-root` to the official JAAD annotations and split files, and `--image-root` to the extracted RGB frame directory (containing `video_XXXX/00000.png` files). The annotation database is generated locally by the JAAD API. The observed bounding boxes are used to crop pedestrian and surrounding context images on demand.

The repository contains the original AND training implementation for JAAD. The framework figure and abstract describe the revised manuscript. PIE preparation follows the official dataset tools.

## Training

Run from the repository root:

```bash
python train.py --data-root /path/to/JAAD --image-root /path/to/JAAD/images --seed 0
```

The training configuration is in `configs/and.yml`. It uses 15 observed frames, 45 predicted frames, 20 hypotheses and one shared trajectory decoder. All model parameters are initialized from scratch. The original AND recipe uses 40 epochs, an effective batch size of 128, a micro-batch size of 96, and Adam with learning rates of 0.001 for the main network and 0.0005 for the visual encoder. Training saves the best checkpoint according to validation 1.5-second bounding-box MSE.

For GPUs with less memory, use `--micro-batch 8` with the original effective batch size.

## Acknowledgments

- [BiTraP](https://github.com/umautobots/bidirection-trajectory-predicter) — the conditional trajectory decoder and base trajectory-prediction implementation.
- [Mamba](https://github.com/state-spaces/mamba) — selective state-space modeling.
- [Temporal Shift Module](https://github.com/mit-han-lab/temporal-shift-module) — temporal channel exchange.
- [JAAD](https://github.com/ykotseruba/JAAD) and [PIE](https://github.com/aras62/PIE) — datasets and annotation tools.

Please cite the corresponding original dataset and method papers when using these components.

- Rasouli, A., Kotseruba, I., and Tsotsos, J. K. Are they going to cross? A benchmark dataset and baseline for pedestrian crosswalk behavior. ICCV Workshops, 2017, pp. 206–213.
- Rasouli, A., Kotseruba, I., Kunic, T., and Tsotsos, J. K. PIE: A large-scale dataset and models for pedestrian intention estimation and trajectory prediction. ICCV, 2019, pp. 6261–6270.

## License

See [LICENSE.md](LICENSE.md). The inherited JAAD API retains its original MIT license notice.

