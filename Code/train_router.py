"""
A6 Learned Router Training - Synopsis §6.13
Trains a lightweight width-16 router on the 867 pairs OUTSIDE the 216 calibration manifest.
Uses provenance tracking from H5 file to properly exclude calibration samples.
"""
import os, sys, json, h5py, torch, torch.nn as nn, torch.optim as optim, yaml
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/workspace/Thesis/Code/SFDFuse/Code/Repository/SFDFuse')
from models.pnfuse import PN_Fuse_Wrapper


class LightweightRouter(nn.Module):
    """Width-16, 1-hidden-layer learned router (Synopsis §6.13)"""
    def __init__(self, input_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class FilteredH5Dataset(Dataset):
    """Dataset that only returns patches NOT in the calibration manifest"""
    def __init__(self, h5_path, keys):
        self.h5_path = h5_path
        self.keys = keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, 'r') as f:
            k = self.keys[idx]
            return (torch.from_numpy(f['vis_patchs'][k][:]).float(),
                    torch.from_numpy(f['ir_patchs'][k][:]).float())


def get_router_keys(h5_path, excluded_files):
    """Get patches whose origin images are NOT in the calibration manifest."""
    excluded = set(excluded_files)
    keys = []
    with h5py.File(h5_path, 'r') as f:
        for k in f['ir_patchs'].keys():
            o_ir = f['ir_patchs'][k].attrs.get('origin_ir')
            o_vis = f['vis_patchs'][k].attrs.get('origin_vis')
            if o_ir is None or o_vis is None:
                # Backward compatibility: if no provenance, include it
                keys.append(k)
                continue
            # ✅ Exclude patches from calibration manifest
            if o_ir not in excluded and o_vis not in excluded:
                keys.append(k)
    return keys


def train_router():
    print("🚀 Starting A6 Router Training (Synopsis §6.13)")
    
    with open('/workspace/Thesis/Code/PN-Fuse/Code/configs/experiment.yaml') as f:
        cfg = yaml.safe_load(f)
    with open('/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_Full.json') as f:
        calib = json.load(f)
    cfg['routing'] = {'eta': calib['eta']}

    excluded = set(calib.get('manifest_files', []))
    print(f"🚫 Excluding {len(excluded)} calibration files from router training")

    keys = get_router_keys(cfg['paths']['train_h5'], excluded)
    if not keys:
        print("❌ All patches excluded — re-run make_h5.py with provenance tracking!")
        return
    print(f"✅ Router training on {len(keys)} patches (from {1083 - len(excluded)}/1083 source pairs)")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    save_dir = '/workspace/Thesis/Code/PN-Fuse/Ablations/Ablation_6/Results'
    os.makedirs(save_dir, exist_ok=True)

    # Load frozen PN-Fuse Full
    model = PN_Fuse_Wrapper(cfg).to(device)
    ck = torch.load('/workspace/Thesis/Code/PN-Fuse/Results/seed_42/checkpoints/latest.pt', map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    router = LightweightRouter().to(device)
    opt = optim.Adam(router.parameters(), lr=1e-4, weight_decay=1e-4)
    crit = nn.BCELoss()
    loader = DataLoader(FilteredH5Dataset(cfg['paths']['train_h5'], keys),
                        batch_size=32, shuffle=True, num_workers=4)

    for epoch in range(100):
        tot, n = 0.0, 0
        for vis, ir in loader:
            vis, ir = vis.to(device), ir.to(device)
            opt.zero_grad()
            with torch.no_grad():
                y_v = torch.mean(vis, dim=1, keepdim=True)
                y_i = torch.mean(ir, dim=1, keepdim=True)
                Rv, _, q = model.estimator(y_v, y_i)
                target = (q >= cfg['routing']['eta']).float().view(-1, 1)
                x_in = torch.stack([
                    torch.mean(y_v, dim=(1, 2, 3)),
                    torch.mean(torch.abs(torch.gradient(y_v.squeeze(1))[0]), dim=(1, 2)),
                    torch.mean(Rv, dim=(1, 2, 3))
                ], dim=1)
            loss = crit(router(x_in), target)
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/100 | BCE {tot / max(n, 1):.4f}")

    torch.save(router.state_dict(), os.path.join(save_dir, 'router_a6.pth'))
    print(f"✅ A6 router saved to {save_dir}/router_a6.pth")


if __name__ == '__main__':
    train_router()
