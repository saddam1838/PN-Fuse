#!/bin/bash
set -e
cd /workspace/Thesis/Code/PN-Fuse/Code

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  COMPLETE THESIS PIPELINE - SP25-RAI-012                  ║"
echo "║  Organized per user specification:                        ║"
echo "║  - SFDFuse/PN-Fuse: 2 seeds (42,123) + LLVIP              ║"
echo "║  - First 5 ablations (A1-A5): skip LLVIP                  ║"
echo "║  - Detection on M3FD                                      ║"
echo "║  - Remaining 4 ablations (A6-A9): skip LLVIP              ║"
echo "║  - 3rd seed (456) for SFDFuse/PN-Fuse + LLVIP             ║"
echo "║  - All 9 ablations: LLVIP only                            ║"
echo "╚════════════════════════════════════════════════════════════╝"

# ═══════════════════════════════════════════════════════════════
# PHASE 0: η Calibration (Synopsis §6.7)
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 0: η Calibration ════"
python calibrate_eta.py --ablation Full
python calibrate_eta.py --ablation A7
python calibrate_eta.py --ablation A8

# ═══════════════════════════════════════════════════════════════
# PHASE 1: SFDFuse Baseline - 2 Seeds (42, 123) WITH LLVIP
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 1: SFDFuse Baseline (Seeds 42, 123, FULL eval incl. LLVIP) ════"
for s in 42 123; do
    echo "▶ SFDFuse Seed $s..."
    python train_resumable.py --model sdfuse_baseline --ablation Full --seed $s \
        --save_dir /workspace/Thesis/Code/SFDFuse/Results/seed_${s}
    python test_and_profile.py --model sdfuse_baseline --ablation Full \
        --save_dir /workspace/Thesis/Code/SFDFuse/Results/seed_${s}
done

# ═══════════════════════════════════════════════════════════════
# PHASE 2: PN-Fuse Full - 2 Seeds (42, 123) WITH LLVIP
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 2: PN-Fuse Full (Seeds 42, 123, FULL eval incl. LLVIP) ════"
for s in 42 123; do
    echo "▶ PN-Fuse Seed $s..."
    python train_resumable.py --model pnfuse --ablation Full --seed $s \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Results/seed_${s}
    python test_and_profile.py --model pnfuse --ablation Full \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Results/seed_${s}
done

# ═══════════════════════════════════════════════════════════════
# PHASE 3: First 5 Ablations (A1, A2, A3, A4, A5) — Skip LLVIP
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 3: First 5 Ablations (A1, A2, A3, A4, A5) — Skip LLVIP ════"

# Trainable ablations (A1, A2, A3, A5)
for A in A1 A2 A3 A5; do
    echo "▶ Training Ablation $A..."
    python train_resumable.py --model pnfuse --ablation $A --seed 42 \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_${A#A}/Results
    python test_and_profile.py --model pnfuse --ablation $A --skip_llvip \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_${A#A}/Results
done

# A4 Inference-only (matched-rate control, uses Full seed 42 checkpoint)
echo "▶ Running A4 Inference-only..."
python test_and_profile.py --model pnfuse --ablation A4 --skip_llvip \
    --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_4/Results

# ═══════════════════════════════════════════════════════════════
# PHASE 4: YOLOv5 Detection on M3FD (Synopsis §6.17)
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 4: YOLOv5 Detection on M3FD ════"

echo "▶ Converting M3FD XML annotations to YOLO format..."
python convert_xml_to_yolo.py

echo "▶ Fusing M3FD with SFDFuse (seed 42)..."
python fuse_m3fd.py --model_type sdfuse_baseline \
    --checkpoint /workspace/Thesis/Code/SFDFuse/Results/seed_42/checkpoints/latest.pt \
    --output_suffix sdfuse

echo "▶ Fusing M3FD with PN-Fuse (seed 42)..."
python fuse_m3fd.py --model_type pnfuse \
    --checkpoint /workspace/Thesis/Code/PN-Fuse/Results/seed_42/checkpoints/latest.pt \
    --output_suffix pnfuse

echo "▶ Training YOLOv5 on IR, VIS, SFDFuse-fused, PN-Fuse-fused..."
python detection_yolo.py

# ═══════════════════════════════════════════════════════════════
# PHASE 5: Remaining 4 Ablations (A6, A7, A8, A9) — Skip LLVIP
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 5: Remaining 4 Ablations (A6, A7, A8, A9) — Skip LLVIP ════"

# A7, A8, A9 (trainable)
for A in A7 A8 A9; do
    echo "▶ Training Ablation $A..."
    python train_resumable.py --model pnfuse --ablation $A --seed 42 \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_${A#A}/Results
    python test_and_profile.py --model pnfuse --ablation $A --skip_llvip \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_${A#A}/Results
done

# A6 Learned Router (Synopsis §6.13)
echo "▶ Training A6 Learned Router..."
python train_router.py
python test_and_profile.py --model pnfuse --ablation A6 --skip_llvip \
    --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_6/Results

# ═══════════════════════════════════════════════════════════════
# PHASE 6: SFDFuse Baseline - 3rd Seed (456) WITH LLVIP
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 6: SFDFuse Baseline Seed 456 (FULL eval incl. LLVIP) ════"
echo "▶ SFDFuse Seed 456..."
python train_resumable.py --model sdfuse_baseline --ablation Full --seed 456 \
    --save_dir /workspace/Thesis/Code/SFDFuse/Results/seed_456
python test_and_profile.py --model sdfuse_baseline --ablation Full \
    --save_dir /workspace/Thesis/Code/SFDFuse/Results/seed_456

# ═══════════════════════════════════════════════════════════════
# PHASE 7: PN-Fuse Full - 3rd Seed (456) WITH LLVIP
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 7: PN-Fuse Full Seed 456 (FULL eval incl. LLVIP) ════"
echo "▶ PN-Fuse Seed 456..."
python train_resumable.py --model pnfuse --ablation Full --seed 456 \
    --save_dir /workspace/Thesis/Code/PN-Fuse/Results/seed_456
python test_and_profile.py --model pnfuse --ablation Full \
    --save_dir /workspace/Thesis/Code/PN-Fuse/Results/seed_456

# ═══════════════════════════════════════════════════════════════
# PHASE 8: All 9 Ablations — LLVIP Only
# ═══════════════════════════════════════════════════════════════
echo ""
echo "════ PHASE 8: All 9 Ablations — LLVIP Only ════"

for A in A1 A2 A3 A4 A5 A6 A7 A8 A9; do
    echo "▶ Ablation $A — LLVIP only..."
    python test_and_profile.py --model pnfuse --ablation $A --llvip_only \
        --save_dir /workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_${A#A}/Results
done

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  🎉 ALL 8 PHASES COMPLETED SUCCESSFULLY!                  ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "📊 Results locations:"
echo "   SFDFuse:    /workspace/Thesis/Code/SFDFuse/Results/"
echo "   PN-Fuse:    /workspace/Thesis/Code/PN-Fuse/Results/"
echo "   Ablations:  /workspace/Thesis/Code/PN-Fuse/Ablations/"
echo "   Detection:  /workspace/Thesis/Code/PN-Fuse/Results/detection/"
echo ""
echo "💡 Next: Run Phase 5 (other baseline models: CDDFuse, BLFusion, MFDFuse)"
