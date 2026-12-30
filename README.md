# PN-Fuse: Noise-Reliability-Coupled Adaptive Computation for Robust and Efficient Infrared-Visible Image Fusion

**Author:** Muhammad Saddam Hussain  
**Degree:** Master of Science in Artificial Intelligence  
**Department:** Department of Computer Science, Faculty of Computer Science  
**University:** COMSATS University Islamabad, Islamabad Campus, Pakistan  
**Supervisor:** Prof. Dr. Farhana Jabeen (Tenured Professor, Department of Computer Science)  
**Term:** Fall 2026  
**Hardware Used:** NVIDIA GeForce RTX 3090 (24 GB VRAM)  

---

## 📌 Overview

PN-Fuse is an infrared-visible image fusion framework designed to improve robustness under degraded input conditions while reducing unnecessary computational overhead.

The proposed framework introduces a unified reliability-guided approach that uses a single source-derived reliability statistic to regulate three complementary components:

1. **Noise-Reliability Frequency Refinement (NRFR):** Performs bounded high-frequency feature shrinkage using reliability information to suppress potentially unreliable details.
2. **Reliability-Conditioned Lightweight Cross-Gating (RLCG):** Regulates cross-modal feature allocation between infrared and visible modalities through reliability-conditioned lightweight gating.
3. **Reliability-Coupled Adaptive Computation (RCAC):** Dynamically selects between richer and cheaper computational execution paths based on the reliability signal.

---

## 🏗️ Architecture

The following diagram illustrates the complete PN-Fuse pipeline, highlighting the adaptive RCAC routing mechanism:

![PN-Fuse Architecture and Routing Pipeline](Thesis_Plots/framework_overview.png)

PN-Fuse consists of three principal components:

### 1. Noise-Reliability Frequency Refinement (NRFR)
NRFR uses the reliability information derived from the input features to regulate high-frequency feature refinement. Its purpose is to reduce the influence of potentially unreliable high-frequency information while retaining useful structural and detail information.

### 2. Reliability-Conditioned Lightweight Cross-Gating (RLCG)
RLCG introduces reliability-conditioned cross-modal feature allocation. It regulates interactions between infrared and visible feature representations, allowing the network to consider the reliability of the available information during feature fusion (executed only on the **Rich** route).

### 3. Reliability-Coupled Adaptive Computation (RCAC)
RCAC introduces adaptive execution paths. Instead of applying the same level of computation to every input, the module uses the pair reliability score ($q^{pair}$) to determine whether richer or cheaper computation should be performed:
- **Rich Route ($q^{pair} \ge \eta$):** Executes the full RLCG module for deep cross-modal interaction.
- **Cheap Route ($q^{pair} < \eta$):** Bypasses heavy computation, using a lightweight reliability blend and $1 \times 1$ projection.

This provides a mechanism for reducing unnecessary computational operations while maintaining fusion quality.

---

## 🌟 Key Contributions

- A unified reliability-guided framework for infrared-visible image fusion.
- Reliability-aware high-frequency feature refinement.
- Lightweight reliability-conditioned cross-modal feature interaction.
- Adaptive computation through reliability-coupled execution paths.
- Evaluation of fusion quality across six infrared-visible image fusion datasets.
- Computational efficiency analysis using latency, GFLOPs, and parameter counts.
- Downstream object detection evaluation on M3FD using YOLOv5m.

---

## 📊 Experimental Results

### 1. Fusion Quality (Visual Information Fidelity — VIF)

| Dataset | PN-Fuse | SFDFuse | Improvement |
|:---|---:|---:|---:|
| MSRS | **1.07** | 1.06 | +0.9% |
| TNO | **0.88** | 0.85 | +3.5% |
| RoadScene | **0.77** | 0.72 | +6.9% |
| M3FD | 0.83 | **0.83** | −0.4% |
| LLVIP | **0.94** | 0.89 | +6.0% |
| MRLL | **0.99** | 0.86 | **+15.1%** 🚀 |

### 2. Computational Efficiency (RTX 3090)

| Metric | SFDFuse | PN-Fuse | Improvement |
|:---|---:|---:|---:|
| Latency (256 × 256) | 317.48 ms | **283.37 ms** | 10.74% faster |
| Latency (512 × 512) | 1268.77 ms | **1112.78 ms** | 12.29% faster |
| GFLOPs | 130.15 | **119.00** | 8.57% fewer |
| Parameters | 1.081M | **1.014M** | 6.2% fewer |

### 3. Downstream Object Detection (M3FD + YOLOv5m)

| Input Source | mAP@0.5 | mAP@0.5:0.95 |
|:---|---:|---:|
| Infrared | 0.8349 | 0.5465 |
| Visible | **0.8747** | 0.5799 |
| SFDFuse | 0.8664 | **0.5895** |
| PN-Fuse | 0.8602 | 0.5840 |

### 4. Adaptive Routing Statistics

| Dataset | Rich Route | Cheap Route |
|:---|---:|---:|
| MSRS | 55.12% | 44.88% |
| TNO | 60.00% | 40.00% |
| RoadScene | 76.00% | 24.00% |
| M3FD | 9.33% | **90.67%** |
| LLVIP | 0.17% | **99.83%** |
| MRLL | 73.40% | 26.60% |

---

## 🗂️ Repository Structure

```text
PN-Fuse/
│
├── Code/                              # PN-Fuse main implementation
│   ├── models/pnfuse.py
│   ├── utils/ (Evaluator.py, img_read_save.py)
│   ├── configs/ (experiment.yaml, eta_calibrated_*.json)
│   ├── calibrate_eta.py
│   ├── convert_xml_to_yolo.py
│   ├── detection_yolo.py
│   ├── fuse_m3fd.py
│   ├── punfuse_detection.py           # Local YOLOv5 detection pipeline
│   ├── test_and_profile.py
│   ├── train_resumable.py
│   ├── train_router.py
│   └── run_all.sh
│
├── Checkpoints/                       # Trained seed 42 models (Git LFS)
│   ├── pnfuse_seed_42.pt
│   └── sdfuse_seed_42.pt
│
├── Thesis_Plots/                      # High-resolution thesis figures
│   ├── framework_overview.png         # Architecture pipeline diagram
│   ├── 1_routing_distribution.png
│   ├── 2_q_pair_distributions.png
│   ├── 1_latency_comparison.png
│   └── qualitative/
│       ├── MSRS_comparison.png
│       ├── TNO_comparison.png
│       ├── ROADSCENE_comparison.png
│       ├── M3FD_comparison.png
│       ├── LLVIP_comparison.png
│       └── MRLL_comparison.png
├── Docs/results/                      # JSON result summaries
├── SFDFuse/Results/                   # SFDFuse training outputs
├── Results/                           # PN-Fuse training outputs
├── Ablations/                         # Ablation study outputs
│
├── .gitattributes                     # Git LFS configuration
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Installation & Setup

### Prerequisites
- **OS:** Windows 10/11 (via Git Bash/WSL) or Linux (Ubuntu 20.04/22.04)
- **GPU:** NVIDIA RTX 3090 (24 GB VRAM) — used for all reported results. Minimum 8 GB VRAM required.
- **Python:** 3.10 or later
- **PyTorch:** 2.0.0 or later (with CUDA 11.8 or 12.1)
- **Storage:** ≥ 50 GB free space
- **Git LFS:** Required for downloading checkpoints

### 1. Clone the Repository

```bash
git clone https://github.com/saddam1838/PN-Fuse.git
cd PN-Fuse
```

### 2. Install Git LFS (Required for Checkpoints)

```bash
git lfs install
git lfs pull
```

### 3. Clone SFDFuse Baseline (Original Repository)

The SFDFuse baseline is **not** bundled in this repository. Clone it directly from the original authors:

```bash
git clone https://github.com/zxp771/SFDFuse.git
```

### 4. Create Virtual Environment & Install Dependencies

```bash
conda create -n pnfuse_env python=3.10 -y
conda activate pnfuse_env

# Install PyTorch (adjust cu121 to match your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

---

## 📦 Dataset Preparation

Download all datasets from the provided **Google Drive** link:

🔗 **Dataset Link:** https://drive.google.com/drive/folders/1053btOY3xAaJlcnYAVM7w62U0S8d4jiE?usp=sharing

The folder contains three sub-directories. Place the `DataSets/` folder at the project root:

```text
DataSets/
├── Training_Dataset/
│   └── MSRS/                    
├── Test_Datasets/
│   ├── MSRS/                    
│   ├── TNO/
│   ├── ROADSCENE/
│   ├── M3FD/
│   ├── LLVIP/
│   └── MRLL/
└── M3FD_Detection/              
    ├── Annotation/              
    ├── Ir/                      
    ├── Vis/                     
    └── YOLO_Labels/             
```

---

## ⚙️ Execution Pipeline

All scripts are located in the `Code/` directory:

```bash
cd Code
```

### Phase 1: Reliability Threshold (η) Calibration
```bash
python calibrate_eta.py --ablation Full
python calibrate_eta.py --ablation A7
python calibrate_eta.py --ablation A8
```

### Phase 2: SFDFuse Baseline Training & Evaluation (3 Seeds)
```bash
for seed in 42 123 456; do
    python train_resumable.py --model sdfuse_baseline --ablation Full --seed $seed \
        --save_dir ../SFDFuse/Results/seed_${seed}
    python test_and_profile.py --model sdfuse_baseline --ablation Full \
        --save_dir ../SFDFuse/Results/seed_${seed}
done
```

### Phase 3: PN-Fuse Full Model Training & Evaluation (3 Seeds)
```bash
for seed in 42 123 456; do
    python train_resumable.py --model pnfuse --ablation Full --seed $seed \
        --save_dir ../Results/seed_${seed}
    python test_and_profile.py --model pnfuse --ablation Full \
        --save_dir ../Results/seed_${seed}
done
```

### Phase 4: Ablation Studies (A1 – A9)
```bash
for A in A1 A2 A3 A5 A7 A8 A9; do
    python train_resumable.py --model pnfuse --ablation $A --seed 42 \
        --save_dir ../Ablations/Ablation_${A#A}/Results
    python test_and_profile.py --model pnfuse --ablation $A --skip_llvip \
        --save_dir ../Ablations/Ablation_${A#A}/Results
done

# A4: Inference-only
python test_and_profile.py --model pnfuse --ablation A4 --skip_llvip \
    --save_dir ../Ablations/Ablation_4/Results

# A6: Learned Router
python train_router.py
python test_and_profile.py --model pnfuse --ablation A6 --skip_llvip \
    --save_dir ../Ablations/Ablation_6/Results
```

### Phase 5: Downstream Object Detection (Local GPU)
Run the integrated detection pipeline locally on your RTX 3090:
```bash
python punfuse_detection.py
```

### Run Entire Pipeline (Single Command)
```bash
bash run_all.sh
```

---

## 🖼️ Thesis Visualizations

Selected experimental visualizations are rendered below from the `Thesis_Plots/` directory.

### Architecture Overview
![PN-Fuse Architecture and Routing Pipeline](Thesis_Plots/framework_overview.png)
*Complete PN-Fuse pipeline with RCAC routing.*

### Routing Distribution
![Routing Distribution](Thesis_Plots/1_routing_distribution.png)
*Adaptive routing decisions across datasets.*

### Quality Distribution
![Quality Distribution](Thesis_Plots/2_q_pair_distributions.png)
*Reliability score ($q^{pair}$) histograms per dataset.*

### Latency Comparison
![Latency Comparison](Thesis_Plots/1_latency_comparison.png)
*End-to-end computational latency comparison.*

### Qualitative Fusion Comparison
**MSRS Dataset:**
![MSRS Qualitative Comparison](Thesis_Plots/qualitative/MSRS_comparison.png)

**MRLL Dataset:**
![MRLL Qualitative Comparison](Thesis_Plots/qualitative/MRLL_comparison.png)

*Additional qualitative comparisons for TNO, RoadScene, M3FD, and LLVIP are available in the `Thesis_Plots/qualitative/` directory.*

---

## 🛠️ Technologies and Frameworks

- **Python** — Main implementation language
- **PyTorch** — Deep learning framework
- **NumPy / SciPy** — Numerical and scientific computing
- **OpenCV / Scikit-image** — Image processing and quality metrics
- **PyWavelets / Kornia / timm / Einops** — Advanced tensor and vision operations
- **Matplotlib / Seaborn** — Experimental visualization
- **THOP** — Model computational profiling
- **Ultralytics YOLOv5** — Downstream object detection
- **Git LFS** — Large file storage for checkpoints

---

## 🐛 Troubleshooting

### Issue 1: `ModuleNotFoundError: No module named 'net'`
**Solution:** Ensure SFDFuse is cloned at the project root:
```bash
git clone https://github.com/zxp771/SFDFuse.git
```

### Issue 2: Checkpoints appear as text files
**Solution:** Install Git LFS and pull:
```bash
git lfs install
git lfs pull
```

### Issue 3: CUDA Out of Memory (OOM)
**Solution:** Reduce batch size in `configs/experiment.yaml`, or use `--skip_llvip` flag during ablation evaluations.

### Issue 4: Fusion metrics (VIF/Qabf) seem artificially low
**Solution:** Ensure `Evaluator.py` calculates metrics on `float32` arrays in `[0, 255]` range, not `uint8`.

### Issue 5: `torch.gradient` dimension error
**Solution:** The codebase includes a fix that squeezes tensors to 2D `[H, W]` before computing spatial gradients.

---


### SFDFuse Baseline Citation

```bibtex
@article{zhang2025sfdfuse,
  title={SFDFuse: Spatial and Frequency Feature Decomposition for Visible and Infrared Image Fusion},
  author={Zhang, Xupei and others},
  journal={Pattern Recognition},
  year={2025}
}
```

---

## 🙏 Acknowledgments

The author acknowledges:
- The original [SFDFuse](https://github.com/zxp771/SFDFuse) baseline implementation by Xupei Zhang et al.
- The M3FD dataset creators for downstream object detection evaluation.
- The Ultralytics YOLOv5 framework.
- COMSATS University Islamabad for research support.
- Prof. Dr. Farhana Jabeen for supervision and guidance.

---

## 📄 License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 📧 Contact

**Muhammad Saddam Hussain**   
Department of Computer Science, COMSATS University Islamabad, Islamabad Campus, Pakistan  
**Email:** saddamr1838@gmail.com

---

**PN-Fuse — Noise-Reliability-Coupled Adaptive Computation for Robust and Efficient Infrared-Visible Image Fusion.**