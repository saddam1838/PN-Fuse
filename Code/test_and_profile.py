"""
Evaluation & Profiling Script - Synopsis §6.11, §6.13
Evaluates all models on 6 datasets, profiles latency, saves JSON/CSV results.
Includes A6 router loading and A4 hash-based routing.

✅ RESUMABLE: Skips already-evaluated datasets and saves after each dataset.
✅ OPTIMIZED: Profiles latency once per dataset (50 warmup + 200 iterations, §6.11 compliant).
✅ ACCURATE: Uses float32 [0,255] for metrics to prevent uint8 underflow.
✅ FLEXIBLE: Supports --skip_llvip and --llvip_only flags for phased execution.
"""
import os, sys, json, csv, hashlib, argparse
import numpy as np, cv2, torch, yaml
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.io import imsave

sys.path.insert(0, '/workspace/Thesis/Code/PN-Fuse/Code')
sys.path.insert(0, '/workspace/Thesis/Code/SFDFuse/Code/Repository/SFDFuse')
from models.pnfuse import PN_Fuse_Wrapper, SFDFuseBaseline, LightweightRouter
from utils.Evaluator import Evaluator
from utils.img_read_save import image_read_cv2


def img_save_fixed(image, imagename, savepath):
    """Saves image, ensuring it is uint8 for disk compatibility."""
    if not os.path.exists(savepath):
        os.makedirs(savepath)
    imsave(os.path.join(savepath, "{}.png".format(imagename)), image.astype(np.uint8))


def profile_latency(model, vis, ir, eta, device, warmup=50, iters=200):
    """Synopsis §6.11: 50 warm-ups, 200 CUDA-event timed iterations, no I/O"""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(vis, ir, eta)
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            model(vis, ir, eta)
        e.record()
        torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def evaluate():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='pnfuse', choices=['pnfuse', 'sdfuse_baseline'])
    ap.add_argument('--ablation', default='Full')
    ap.add_argument('--save_dir', default='/workspace/Thesis/Code/PN-Fuse/Results')
    ap.add_argument('--skip_llvip', action='store_true',
                    help='Skip LLVIP dataset (for phased execution)')
    ap.add_argument('--llvip_only', action='store_true',
                    help='Only evaluate LLVIP dataset (for phased execution)')
    args = ap.parse_args()

    with open('/workspace/Thesis/Code/PN-Fuse/Code/configs/experiment.yaml') as f:
        cfg = yaml.safe_load(f)
    cfg['model']['name'] = args.model
    cfg['model']['ablation'] = args.ablation

    eta_file = f"/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_{args.ablation}.json" \
        if args.ablation in ['A7', 'A8'] else "/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_Full.json"
    if os.path.exists(eta_file):
        with open(eta_file) as f:
            cfg['routing'] = {'eta': json.load(f)['eta']}

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = (PN_Fuse_Wrapper(cfg) if args.model == 'pnfuse' else SFDFuseBaseline(cfg)).to(device)
    ckpt = os.path.join(args.save_dir, 'checkpoints', 'latest.pt')

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device)['model_state_dict'])
        print(f"✅ Loaded model from {ckpt}")
    else:
        print(f"❌ Missing: {ckpt}")
        return
    model.eval()

    # ✅ A6: Load learned router if evaluating A6
    router = None
    if args.ablation == 'A6':
        router = LightweightRouter().to(device)
        rp = '/workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_6/Results/router_a6.pth'
        if os.path.exists(rp):
            router.load_state_dict(torch.load(rp, map_location=device))
            router.eval()
            print(f"✅ Loaded A6 router from {rp}")
        else:
            print(f"❌ A6 router not found at {rp}. Run train_router.py first.")
            return

    # ✅ RESUMABLE: Load existing results to skip already-evaluated datasets
    results_path = os.path.join(args.save_dir, 'results.json')
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            all_res = json.load(f)
        print(f"📂 Loaded existing results for: {list(all_res.keys())}")
    else:
        all_res = {}

    # ✅ DATASET SELECTION BASED ON FLAGS
    if args.llvip_only:
        datasets = ["LLVIP"]
        print("🎯 Mode: LLVIP-ONLY evaluation")
    elif args.skip_llvip:
        datasets = ["MSRS", "TNO", "ROADSCENE", "M3FD", "MRLL"]
        print("⏭️  Mode: Skip LLVIP")
    else:
        datasets = ["MSRS", "TNO", "ROADSCENE", "M3FD", "LLVIP", "MRLL"]
        print("✅ Mode: Full evaluation (all 6 datasets)")

    for ds in datasets:
        # ✅ SKIP IF ALREADY EVALUATED
        if ds in all_res:
            print(f"\n✅ {ds} already evaluated — skipping")
            print(f"   Previous results: {all_res[ds]}")
            continue

        test_dir = os.path.join(cfg['paths']['test_root'], ds)
        if not os.path.exists(test_dir):
            print(f"⚠️  {ds} not found — skipping")
            continue
        out_dir = os.path.join(args.save_dir, f'test_results_{ds}')
        os.makedirs(out_dir, exist_ok=True)
        files = sorted([f for f in os.listdir(os.path.join(test_dir, 'ir')) if f.lower().endswith(('.png', '.jpg'))])
        print(f"\n🚀 {ds} — {len(files)} imgs")
        metrics, lats, count = np.zeros(8), [], 0

        for name in tqdm(files, desc=ds):
            try:
                ir_path = os.path.join(test_dir, "ir", name)
                vis_path = os.path.join(test_dir, "vis", name)
                
                # image_read_cv2 returns float32 in range [0, 255]
                d_ir = image_read_cv2(ir_path, 'GRAY')[None, None]
                d_vi = image_read_cv2(vis_path, 'GRAY')[None, None]
                
                # ✅ CRITICAL: Keep as float32 [0, 255] to prevent uint8 underflow in Evaluator
                ir_e = np.squeeze(d_ir)
                vi_e = np.squeeze(d_vi)

                # Normalize to [0, 1] for the neural network
                t_ir = torch.FloatTensor(d_ir / 255.0).to(device)
                t_vi = torch.FloatTensor(d_vi / 255.0).to(device)

                # ✅ SYNOPSIS §6.11 COMPLIANT: Profile latency ONCE per dataset
                if len(lats) == 0:
                    lats.append(profile_latency(model, t_vi, t_ir, cfg['routing']['eta'], device))

                force_mask = None
                if args.ablation == 'A4':
                    ident = f"{ds}/ir/{name}|{ds}/vis/{name}"
                    h = int(hashlib.sha256(f"PNFuse-v1:{ident}".encode()).hexdigest()[:8], 16)
                    force_mask = torch.tensor([(h / 0xFFFFFFFF) >= cfg['routing']['eta']], dtype=torch.bool, device=device)
                elif args.ablation == 'A6':
                    with torch.no_grad():
                        y_v = torch.mean(t_vi, dim=1, keepdim=True)
                        Rv, _, _ = model.estimator(y_v, torch.mean(t_ir, dim=1, keepdim=True))
                        x = torch.stack([
                            torch.mean(y_v, dim=(1, 2, 3)),
                            torch.mean(torch.abs(torch.gradient(y_v.squeeze(1))[0]), dim=(1, 2)),
                            torch.mean(Rv, dim=(1, 2, 3))
                        ], dim=1)
                        is_rich = (router(x) > 0.5).item()
                    force_mask = torch.tensor([is_rich], dtype=torch.bool, device=device)

                with torch.no_grad():
                    out = model(t_vi, t_ir, cfg['routing']['eta'], force_is_rich_mask=force_mask)
                
                fuse_tensor = out['fused']
                fuse_norm = (fuse_tensor - fuse_tensor.min()) / (fuse_tensor.max() - fuse_tensor.min() + 1e-8)
                
                # ✅ Keep as float32 [0, 255] for accurate metric calculation
                fi_e = np.squeeze((fuse_norm * 255.0).cpu().numpy()).astype(np.float32)

                # ✅ Only cast to uint8 for disk saving
                base_name = os.path.splitext(name)[0]
                img_save_fixed(fi_e, base_name, out_dir)

                # Calculate metrics (ensure dimensions match, keep as float32)
                h_f, w_f = fi_e.shape
                if vi_e.shape[0] >= h_f and vi_e.shape[1] >= w_f:
                    vi_m = vi_e[:h_f, :w_f]
                else:
                    vi_m = cv2.resize(vi_e, (w_f, h_f), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                    
                if ir_e.shape[0] >= h_f and ir_e.shape[1] >= w_f:
                    ir_m = ir_e[:h_f, :w_f]
                else:
                    ir_m = cv2.resize(ir_e, (w_f, h_f), interpolation=cv2.INTER_CUBIC).astype(np.float32)

                # data_range=255.0 because arrays are float32 in [0, 255]
                ssim_val = ssim(fi_e, ir_m, data_range=255.0) + ssim(fi_e, vi_m, data_range=255.0)
                
                metrics += np.array([
                    Evaluator.EN(fi_e), 
                    Evaluator.SD(fi_e), 
                    Evaluator.SF(fi_e), 
                    Evaluator.MI(fi_e, ir_m, vi_m), 
                    Evaluator.SCD(fi_e, ir_m, vi_m), 
                    Evaluator.VIFF(fi_e, ir_m, vi_m), 
                    Evaluator.Qabf(fi_e, ir_m, vi_m), 
                    ssim_val
                ])
                count += 1
            except Exception as e:
                print(f"⚠️  {name}: {e}")

        if count > 0:
            metrics /= count
            all_res[ds] = {
                "EN": round(float(metrics[0]), 2), 
                "SD": round(float(metrics[1]), 2), 
                "SF": round(float(metrics[2]), 2),
                "MI": round(float(metrics[3]), 2), 
                "SCD": round(float(metrics[4]), 2), 
                "VIF": round(float(metrics[5]), 2),
                "Qabf": round(float(metrics[6]), 2), 
                "SSIM": round(float(metrics[7]), 2),
                "Latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0
            }
            print(f"✅ {ds}: {all_res[ds]}")
            
            # ✅ SAVE AFTER EACH DATASET (so we can resume if interrupted)
            with open(results_path, 'w') as f:
                json.dump(all_res, f, indent=2)
            print(f"💾 Progress saved to {results_path}")

    # Final CSV export
    if all_res:
        with open(os.path.join(args.save_dir, 'results.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['Dataset'] + list(all_res[list(all_res.keys())[0]].keys()))
            w.writeheader()
            for ds, r in all_res.items():
                row = {'Dataset': ds}
                row.update(r)
                w.writerow(row)
    print(f"\n💾 Final results saved to {args.save_dir}/results.json & .csv")


if __name__ == '__main__':
    evaluate()
