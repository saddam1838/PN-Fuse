"""
η Calibration - Synopsis §6.7
Computes the frozen lower-quartile threshold using SHA-256 manifest sorting.
Must be run BEFORE training.
"""
import os, sys, json, hashlib, argparse
import torch, yaml, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/workspace/Thesis/Code/SFDFuse/Code/Repository/SFDFuse')
from models.pnfuse import ReliabilityEstimator
from utils.img_read_save import image_read_cv2


def calibrate(ablation='Full'):
    with open('/workspace/Thesis/Code/PN-Fuse/Code/configs/experiment.yaml') as f:
        cfg = yaml.safe_load(f)
    
    ablation_cfg = {
        'A7_single_window': ablation == 'A7',
        'A8_no_gamma': ablation == 'A8'
    }
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    est = ReliabilityEstimator(ablation_cfg).to(device).eval()

    ir_dir = cfg['paths']['train_ir']
    vis_dir = cfg['paths']['train_vis']
    files = sorted(f for f in os.listdir(ir_dir) if f.lower().endswith(('.png', '.jpg')))

    # SHA-256 manifest sorting (Synopsis §6.7)
    ids = [(hashlib.sha256(f"PNFuse-v1:MSRS/ir/{f}|MSRS/vis/{f}".encode()).hexdigest(), f)
           for f in files]
    ids.sort()
    manifest = [f for _, f in ids[:216]]  # First 216 entries

    print(f"🔧 Calibrating η for ablation={ablation} using {len(manifest)} pairs...")
    
    q_pairs = []
    with torch.no_grad():
        for f in manifest:
            ir  = torch.FloatTensor(image_read_cv2(os.path.join(ir_dir, f), 'GRAY')[None, None] / 255.).to(device)
            vis = torch.FloatTensor(image_read_cv2(os.path.join(vis_dir, f), 'GRAY')[None, None] / 255.).to(device)
            _, _, q = est(vis, ir)
            q_pairs.append(q.item())

    eta = float(np.percentile(q_pairs, 25))  # Lower quartile
    
    os.makedirs('/workspace/Thesis/Code/PN-Fuse/Code/configs', exist_ok=True)
    out_path = f"/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_{ablation}.json"
    with open(out_path, 'w') as f:
        json.dump({
            'eta': eta,
            'num_samples': len(q_pairs),
            'ablation': ablation,
            'manifest_files': manifest
        }, f, indent=2)
    
    print(f"✅ η({ablation}) = {eta:.4f}  ({len(q_pairs)} samples)")
    print(f"💾 Saved to {out_path}")
    return eta


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ablation', default='Full', choices=['Full', 'A7', 'A8'])
    args = parser.parse_args()
    calibrate(args.ablation)
