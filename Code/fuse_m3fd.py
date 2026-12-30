"""
Fuse M3FD detection images using trained SFDFuse and PN-Fuse models.
Produces fused images for downstream YOLOv5 training.
"""
import os, sys, argparse
import numpy as np, cv2, torch
from tqdm import tqdm

sys.path.insert(0, '/workspace/Thesis/Code/PN-Fuse/Code')
sys.path.insert(0, '/workspace/Thesis/Code/SFDFuse/Code/Repository/SFDFuse')
from models.pnfuse import PN_Fuse_Wrapper, SFDFuseBaseline
from utils.img_read_save import image_read_cv2, img_save
import yaml


def fuse_dataset(model, model_name, ir_dir, vis_dir, out_dir, device, eta=0.75):
    """Fuse all images in a directory"""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    
    ir_files = sorted([f for f in os.listdir(ir_dir) if f.lower().endswith(('.png', '.jpg', '.bmp'))])
    print(f"🔥 Fusing {len(ir_files)} images with {model_name}...")
    
    for name in tqdm(ir_files, desc=model_name):
        try:
            # Load images
            ir_path = os.path.join(ir_dir, name)
            # Try different VIS extensions
            vis_name_base = os.path.splitext(name)[0]
            vis_path = None
            for ext in ['.png', '.jpg', '.bmp', '.PNG', '.JPG']:
                candidate = os.path.join(vis_dir, vis_name_base + ext)
                if os.path.exists(candidate):
                    vis_path = candidate
                    break
            
            if vis_path is None:
                print(f"⚠️  VIS not found for {name}")
                continue
            
            d_ir = image_read_cv2(ir_path, 'GRAY')[None, None] / 255.0
            d_vi = image_read_cv2(vis_path, 'GRAY')[None, None] / 255.0
            t_ir = torch.FloatTensor(d_ir).to(device)
            t_vi = torch.FloatTensor(d_vi).to(device)
            
            with torch.no_grad():
                out = model(t_vi, t_ir, eta)
            
            fuse = out['fused']
            fuse = (fuse - fuse.min()) / (fuse.max() - fuse.min() + 1e-8)
            fuse_img = np.squeeze((fuse * 255).cpu().numpy()).astype(np.uint8)
            
            # Save with same base name as IR image
            base_name = os.path.splitext(name)[0]
            img_save(fuse_img, base_name, out_dir)
        except Exception as e:
            print(f"⚠️  Error fusing {name}: {e}")
    
    print(f"✅ {model_name}: {len(os.listdir(out_dir))} fused images saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', required=True, choices=['pnfuse', 'sdfuse_baseline'])
    parser.add_argument('--checkpoint', required=True, help='Path to checkpoint')
    parser.add_argument('--output_suffix', required=True, help='Suffix for output dir (e.g., pnfuse, sdfuse)')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load config
    with open('/workspace/Thesis/Code/PN-Fuse/Code/configs/experiment.yaml') as f:
        cfg = yaml.safe_load(f)
    cfg['model']['ablation'] = 'Full'
    eta_file = '/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_Full.json'
    if os.path.exists(eta_file):
        with open(eta_file) as f:
            cfg['routing'] = {'eta': json.load(f)['eta']}
    
    # Load model
    if args.model_type == 'pnfuse':
        model = PN_Fuse_Wrapper(cfg).to(device)
    else:
        model = SFDFuseBaseline(cfg).to(device)
    
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"✅ Loaded {args.model_type} from {args.checkpoint}")
    
    # M3FD paths
    ir_dir = "/workspace/Thesis/DataSets/M3FD_Detection/Ir"
    vis_dir = "/workspace/Thesis/DataSets/M3FD_Detection/Vis"
    out_dir = f"/workspace/Thesis/DataSets/M3FD_Detection/Fused_{args.output_suffix}"
    
    fuse_dataset(model, args.model_type, ir_dir, vis_dir, out_dir, device, cfg['routing']['eta'])


if __name__ == '__main__':
    import json
    main()
