"""
Resumable two-stage training - Synopsis §6.2, Eq. 1-3, Table 2
Stage I (epochs 0-39): Reconstruction only (no routing)
Stage II (epochs 40-119): Fusion with routing
"""
import os, sys, json, argparse, time, datetime
import torch, torch.nn as nn, torch.optim as optim, kornia, yaml

sys.path.insert(0, '/workspace/Thesis/Code/PN-Fuse/Code')
sys.path.insert(0, '/workspace/Thesis/Code/SFDFuse/Code/Repository/SFDFuse')
from models.pnfuse import PN_Fuse_Wrapper, SFDFuseBaseline
from utils.dataset import H5Dataset
from utils.loss_fft import Fusionloss, cc
from torch.utils.data import DataLoader


def load_config(args):
    with open('/workspace/Thesis/Code/PN-Fuse/Code/configs/experiment.yaml') as f:
        cfg = yaml.safe_load(f)
    if args.model: cfg['model']['name'] = args.model
    if args.ablation: cfg['model']['ablation'] = args.ablation
    if args.seed: cfg['model']['seed'] = args.seed
    if args.save_dir: cfg['paths']['results_dir'] = args.save_dir
    abl = cfg['model']['ablation']
    eta_file = f"/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_{abl}.json" \
        if abl in ['A7', 'A8'] else "/workspace/Thesis/Code/PN-Fuse/Code/configs/eta_calibrated_Full.json"
    if os.path.exists(eta_file):
        with open(eta_file) as f:
            cfg['routing'] = {'eta': json.load(f)['eta']}
    return cfg


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='pnfuse', choices=['pnfuse', 'sdfuse_baseline'])
    parser.add_argument('--ablation', default='Full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', default='/workspace/Thesis/Code/PN-Fuse/Results')
    args = parser.parse_args()
    cfg = load_config(args)

    os.makedirs(os.path.join(cfg['paths']['results_dir'], 'checkpoints'), exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(cfg['model']['seed'])
    torch.cuda.manual_seed_all(cfg['model']['seed'])

    model = (PN_Fuse_Wrapper(cfg) if cfg['model']['name'] == 'pnfuse' else SFDFuseBaseline(cfg)).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg['training']['lr'], weight_decay=cfg['training']['weight_decay'])
    sch = optim.lr_scheduler.StepLR(opt, step_size=cfg['training']['optim_step'], gamma=cfg['training']['optim_gamma'])

    prog_f = os.path.join(cfg['paths']['results_dir'], 'progress.json')
    ckpt_f = os.path.join(cfg['paths']['results_dir'], 'checkpoints', 'latest.pt')
    met_f = os.path.join(cfg['paths']['results_dir'], 'metrics.json')
    start_e, start_b, metrics = 0, 0, []

    if os.path.exists(ckpt_f) and os.path.exists(prog_f):
        print(f"✅ Resuming from {ckpt_f}")
        ck = torch.load(ckpt_f, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        opt.load_state_dict(ck['optimizer_state_dict'])
        sch.load_state_dict(ck['scheduler_state_dict'])
        with open(prog_f) as f:
            pr = json.load(f)
        start_e, start_b = pr['epoch'], pr['batch']
        if os.path.exists(met_f):
            with open(met_f) as f:
                metrics = json.load(f)

    loader = DataLoader(H5Dataset(cfg['paths']['train_h5']),
                        batch_size=cfg['training']['batch_size'], shuffle=True,
                        num_workers=4, pin_memory=True)
    crit_fusion = Fusionloss().to(device)
    MSE, L1, L_ssim = nn.MSELoss(), nn.L1Loss(), kornia.losses.SSIMLoss(11, reduction='mean').to(device)
    grad_filter = kornia.filters.SpatialGradient()

    model.train()
    prev = time.time()
    for epoch in range(start_e, cfg['training']['epochs']):
        ep_loss, n_b = 0.0, 0
        for i, (vis, ir) in enumerate(loader):
            if epoch == start_e and i < start_b:
                continue
            vis, ir = vis.to(device), ir.to(device)
            opt.zero_grad()

            # ═══════════════════════════════════════════════════════════════
            # ✅ STAGE I: RECONSTRUCTION (No routing - Synopsis §6.2 Eq.1)
            # ═══════════════════════════════════════════════════════════════
            if epoch < cfg['training']['epoch_gap']:
                if cfg['model']['name'] == 'pnfuse':
                    # PN-Fuse: use encoder outputs directly (no routing in Stage I)
                    base_v, detail_v, fre_hi_v = model.encoder(vis)
                    base_i, detail_i, fre_hi_i = model.encoder(ir)
                    hat_V, _ = model.decoder(vis, base_v, detail_v)
                    hat_I, _ = model.decoder(ir, base_i, detail_i)
                    cc_B, cc_D = cc(base_v, base_i), cc(detail_v, detail_i)
                else:
                    # SFDFuse baseline
                    bv, dv = model.encoder(vis)
                    bi, di = model.encoder(ir)
                    hat_V, _ = model.decoder(vis, bv, dv)
                    hat_I, _ = model.decoder(ir, bi, di)
                    cc_B, cc_D = cc(bv, bi), cc(dv, di)

                L_dec = (cc_D ** 2) / (1.01 + cc_B + 1e-6)
                L_V = MSE(hat_V, vis) + 5 * L_ssim(vis, hat_V) + 5 * L1(grad_filter(vis), grad_filter(hat_V))
                L_I = MSE(hat_I, ir) + 5 * L_ssim(ir, hat_I) + 5 * L1(grad_filter(ir), grad_filter(hat_I))
                loss = L_V + L_I + cfg['loss']['alpha1'] * L_dec

            # ═══════════════════════════════════════════════════════════════
            # ✅ STAGE II: FUSION (With routing - Synopsis §6.2 Eq.2)
            # ═══════════════════════════════════════════════════════════════
            else:
                out = model(vis, ir)
                fl, _, _ = crit_fusion(vis, ir, out['fused'])
                cc_B, cc_D = cc(out['base_vis'], out['base_ir']), cc(out['detail_vis'], out['detail_ir'])
                L_dec = (cc_D ** 2) / (1.01 + cc_B + 1e-6)
                loss = fl + cfg['loss']['alpha3'] * L_dec

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg['training']['clip_grad_norm'], norm_type=2)
            opt.step()
            ep_loss += loss.item()
            n_b += 1

            if i % 50 == 0:
                with open(prog_f, 'w') as f:
                    json.dump({'epoch': epoch, 'batch': i, 'status': 'running'}, f)
            if i % 10 == 0:
                eta = datetime.timedelta(seconds=(len(loader) - i) * (time.time() - prev))
                print(f"\r[E{epoch}/{cfg['training']['epochs']}] [B{i}/{len(loader)}] "
                      f"[L {loss.item():.4f}] [ETA {eta}]", end="")
            prev = time.time()

        sch.step()
        metrics.append({'epoch': epoch, 'loss': float(ep_loss / max(n_b, 1))})
        print(f"\n✅ Epoch {epoch} | avg_loss={metrics[-1]['loss']:.4f}")
        torch.save({
            'epoch': epoch + 1,
            'batch': 0,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'scheduler_state_dict': sch.state_dict()
        }, ckpt_f)
        with open(met_f, 'w') as f:
            json.dump(metrics, f, indent=2)

    with open(prog_f, 'w') as f:
        json.dump({'epoch': cfg['training']['epochs'], 'batch': 0, 'status': 'completed'}, f)
    print("🎉 Training complete.")


if __name__ == '__main__':
    train()
