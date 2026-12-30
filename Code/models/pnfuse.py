"""
PN-Fuse + 9 ablations + SFDFuse baseline.
SP25-RAI-012 §6.1-6.4, Eq. 1-5, Table 2, Table 5.
"""
import os, sys, torch, torch.nn as nn, torch.nn.functional as F

import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'SFDFuse', 'Code', 'Repository', 'SFDFuse'))
from net import Restormer_Encoder, Restormer_Decoder_Phase, FeatureInteractionBlock


class FixedDWT2D(nn.Module):
    """Fixed orthonormal db1 (Haar) 2D DWT (Synopsis Appendix A.1)"""
    def __init__(self):
        super().__init__()
        s = 2 ** 0.5
        lo, hi = torch.tensor([1. / s, 1. / s]), torch.tensor([1. / s, -1. / s])
        self.register_buffer('w_ll', torch.outer(lo, lo).unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_lh', torch.outer(lo, hi).unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hl', torch.outer(hi, lo).unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hh', torch.outer(hi, hi).unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        B, C, H, W = x.shape
        ph, pw = (2 - H % 2) % 2, (2 - W % 2) % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        return (F.conv2d(x, self.w_ll.expand(C, 1, 2, 2), stride=2, groups=C),
                F.conv2d(x, self.w_lh.expand(C, 1, 2, 2), stride=2, groups=C),
                F.conv2d(x, self.w_hl.expand(C, 1, 2, 2), stride=2, groups=C),
                F.conv2d(x, self.w_hh.expand(C, 1, 2, 2), stride=2, groups=C))


class PNFuseEncoder(Restormer_Encoder):
    """Returns (B_m, S_m^d, F_m^H). Skips init_fusion_d — PN-Fuse replaces it."""
    def forward(self, inp_img):
        if inp_img.shape[2] % 2 or inp_img.shape[3] % 2:
            h = inp_img.shape[2] - (inp_img.shape[2] % 2)
            w = inp_img.shape[3] - (inp_img.shape[3] % 2)
            inp_img = inp_img[:, :, :h, :w]
        P_m = self.patch_embed(inp_img)
        fre_ll, fre_lh, fre_hl, fre_hh = self.FreFeature(P_m)
        fre_lo = F.interpolate(fre_ll, size=P_m.shape[-2:], mode='bilinear')
        fre_hi = self.upsample1(torch.cat((fre_lh, fre_hl, fre_hh), dim=1))
        E_m = self.encoder_level1(P_m)
        S_m_d = self.detailFeature(E_m)
        B_m = self.init_fusion_b(self.baseFeature(E_m), fre_lo)
        return B_m, S_m_d, fre_hi


class ReliabilityEstimator(nn.Module):
    """Source-statistic estimator (Synopsis §6.4, Eq. 4 & 5)"""
    def __init__(self, ablation_cfg):
        super().__init__()
        self.ablation_cfg = ablation_cfg
        self.dwt = FixedDWT2D()
        self.windows = [5] if ablation_cfg.get('A7_single_window') else [3, 5, 7]
        self.levels = 1 if ablation_cfg.get('A7_single_window') else 2

    def _gamma(self, y_vis):
        """Bounded power transform (Synopsis Eq. 4)"""
        mu = torch.mean(y_vis, dim=(2, 3), keepdim=True)
        mu_c = torch.clamp(mu, 1e-4, 1 - 1e-4)
        gam = torch.clamp(torch.log(torch.tensor(0.5, device=y_vis.device)) / torch.log(mu_c), 0.5, 2.0)
        return torch.clamp((y_vis + 1e-4) ** gam, 0.0, 1.0)

    def _compute_R(self, y):
        ll1, lh1, hl1, hh1 = self.dwt(y)
        if self.levels == 2:
            ll2, lh2, hl2, hh2 = self.dwt(ll1)
        else:
            lh2 = hl2 = hh2 = None

        def get_v(hh):
            """Robust MAD scale (Synopsis Eq. 5)"""
            B, C = hh.shape[:2]
            med = torch.median(hh.view(B, C, -1), dim=-1)[0].view(B, C, 1, 1)
            mad = torch.median((hh - med).abs().view(B, C, -1), dim=-1)[0].view(B, C, 1, 1)
            return torch.clamp((mad / 0.6745) ** 2, min=1e-8)

        def compute_R_level(h_band, v_level):
            h2 = h_band ** 2
            R_maps = []
            for w in self.windows:
                pad = w // 2
                h2_pad = F.pad(h2, (pad, pad, pad, pad), mode='reflect')
                P = F.avg_pool2d(h2_pad, kernel_size=w, stride=1, padding=0)
                S = torch.clamp(P - v_level, min=0.0)
                R_maps.append(S / (S + v_level + 1e-8))
            return torch.mean(torch.stack(R_maps, dim=0), dim=0)

        v1 = get_v(hh1)
        R1 = torch.max(torch.max(compute_R_level(lh1, v1), compute_R_level(hl1, v1)),
                       compute_R_level(hh1, v1))
        if self.levels == 2:
            v2 = get_v(hh2)
            R2 = torch.max(torch.max(compute_R_level(lh2, v2), compute_R_level(hl2, v2)),
                           compute_R_level(hh2, v2))
            R2_up = F.interpolate(R2, size=R1.shape[-2:], mode='bilinear', align_corners=False)
            R_comb = R1 / ((1 + R2_up) ** 2)
        else:
            R_comb = R1
        return torch.clamp(R_comb, 0.0, 1.0)

    def forward(self, y_vis, y_ir):
        y_vis_n = y_vis if self.ablation_cfg.get('A8_no_gamma') else self._gamma(y_vis)
        R_vis = self._compute_R(y_vis_n)
        R_ir = self._compute_R(y_ir)
        q_pair = torch.maximum(torch.mean(R_vis, dim=(1, 2, 3)),
                               torch.mean(R_ir, dim=(1, 2, 3)))
        return R_vis, R_ir, q_pair


class NRFR(nn.Module):
    """Noise-Reliability Frequency Refinement (Synopsis Appendix A.2)"""
    def __init__(self, ablation_cfg):
        super().__init__()
        self.ablation_cfg = ablation_cfg

    def forward(self, F_H, R_m):
        if self.ablation_cfg.get('A1_omit_NRFR') or self.ablation_cfg.get('A5_disable_NRFR_conditioning'):
            return F_H
        R_i = F.interpolate(R_m, size=F_H.shape[-2:], mode='bilinear', align_corners=False)
        abs_F = torch.abs(F_H)
        med = torch.median(abs_F.flatten(2), dim=-1)[0].view(F_H.shape[0], F_H.shape[1], 1, 1)
        rho = (med / 0.6745).detach()
        tau = (1.0 - R_i) * rho
        return torch.sign(F_H) * torch.clamp(torch.abs(F_H) - tau, min=0.0)


class RLCGRich(nn.Module):
    """Reliability-Conditioned Lightweight Cross-Gating rich path (Synopsis App. A.3)"""
    def __init__(self, dim=64):
        super().__init__()
        self.pwconv = nn.Conv2d(dim * 2 + 1, dim, 1, bias=False)
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.fc1 = nn.Linear(dim + 2, dim // 8, bias=False)
        self.fc2 = nn.Linear(dim // 8, dim, bias=False)
        self.pw_gate = nn.Conv2d(dim, dim, 1)
        self.dw3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.dw5 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.dw7 = nn.Conv2d(dim, dim, 3, padding=3, dilation=3, groups=dim)
        self.pw_out = nn.Conv2d(dim, dim, 1)

    def forward(self, S_d, F_tilde, R_m, zero_R_all=False, zero_R_se=False):
        B, C = S_d.shape[:2]
        R_sp = torch.zeros_like(R_m) if zero_R_all else R_m
        if zero_R_all or zero_R_se:
            gap_R = torch.zeros(B, 1, device=S_d.device)
            q_m = torch.zeros(B, 1, device=S_d.device)
        else:
            gap_R = torch.mean(R_m, dim=(2, 3)).view(B, 1)
            q_m = torch.mean(R_m, dim=(1, 2, 3)).view(B, 1)
        X = torch.cat([S_d, F_tilde, R_sp], dim=1)
        U = self.dwconv(F.relu(self.pwconv(X)))
        se_in = torch.cat([torch.mean(U, dim=(2, 3)), gap_R, q_m], dim=1)
        c_m = torch.sigmoid(self.fc2(F.relu(self.fc1(se_in)))).view(B, C, 1, 1)
        U_hat = c_m * U
        G = torch.sigmoid(self.pw_gate(U_hat))
        Z_pre = G * S_d + (1 - G) * F_tilde
        return Z_pre + self.pw_out(
            F.hardswish(self.dw3(Z_pre)) +
            F.hardswish(self.dw5(Z_pre)) +
            F.hardswish(self.dw7(Z_pre)))


class PN_Fuse_Wrapper(nn.Module):
    """Main PN-Fuse architecture wrapping SFDFuse backbone"""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        abl = cfg['model']['ablation']
        self.ablation_cfg = {
            'A1_omit_NRFR': abl == 'A1',
            'A2_zero_reliability_gate': abl == 'A2',
            'A3_always_rich': abl == 'A3',
            'A5_disable_NRFR_conditioning': abl == 'A5',
            'A7_single_window': abl == 'A7',
            'A8_no_gamma': abl == 'A8',
            'A9_zero_SE_reliability': abl == 'A9',
        }
        self.eta = cfg['routing']['eta']
        self._zero_R_all = (self.ablation_cfg['A2_zero_reliability_gate'] or
                            self.ablation_cfg['A5_disable_NRFR_conditioning'])
        self._zero_R_se = self.ablation_cfg['A9_zero_SE_reliability']

        self.encoder = PNFuseEncoder()
        self.decoder = Restormer_Decoder_Phase()
        self.base_fuse = FeatureInteractionBlock(dim=64, num_heads=8, init_fusion=True)
        self.estimator = ReliabilityEstimator(self.ablation_cfg)
        self.nrfr = NRFR(self.ablation_cfg)
        self.rlcg_rich = RLCGRich(64)
        self.cheap_proj = nn.Conv2d(64, 64, 1)

        self.detail_fuse_gate = nn.Sequential(
            nn.Conv2d(64 * 2 + 2, 64, 1, bias=False),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.Sigmoid())
        self.detail_fuse_pw = nn.Conv2d(128, 64, 1, bias=False)

    def _route_detail(self, S_d, F_tilde, R_m, is_rich_mask):
        if is_rich_mask.all():
            return self.rlcg_rich(S_d, F_tilde, R_m,
                                  zero_R_all=self._zero_R_all, zero_R_se=self._zero_R_se)
        R_blend = torch.zeros_like(R_m) if self._zero_R_all else R_m
        blend = (1.0 - R_blend) * S_d + R_blend * F_tilde
        if not is_rich_mask.any():
            return self.cheap_proj(blend)
        Z_rich = self.rlcg_rich(S_d, F_tilde, R_m,
                                zero_R_all=self._zero_R_all, zero_R_se=self._zero_R_se)
        Z_cheap = self.cheap_proj(blend)
        return torch.where(is_rich_mask.view(-1, 1, 1, 1), Z_rich, Z_cheap)

    def forward(self, vis, ir, eta=None, force_is_rich_mask=None):
        if eta is None:
            eta = self.eta

        base_vis, detail_vis, fre_hi_vis = self.encoder(vis)
        base_ir, detail_ir, fre_hi_ir = self.encoder(ir)

        y_vis = torch.mean(vis, dim=1, keepdim=True)
        y_ir = torch.mean(ir, dim=1, keepdim=True)
        R_vis, R_ir, q_pair = self.estimator(y_vis, y_ir)

        fre_hi_vis_t = self.nrfr(fre_hi_vis, R_vis)
        fre_hi_ir_t = self.nrfr(fre_hi_ir, R_ir)

        if force_is_rich_mask is not None:
            is_rich_mask = force_is_rich_mask.to(q_pair.device)
        elif self.ablation_cfg['A3_always_rich']:
            is_rich_mask = torch.ones_like(q_pair, dtype=torch.bool)
        else:
            is_rich_mask = q_pair >= eta

        R_vis_r = F.interpolate(R_vis, size=detail_vis.shape[-2:], mode='bilinear', align_corners=False)
        R_ir_r = F.interpolate(R_ir, size=detail_ir.shape[-2:], mode='bilinear', align_corners=False)
        Z_vis = self._route_detail(detail_vis, fre_hi_vis_t, R_vis_r, is_rich_mask)
        Z_ir = self._route_detail(detail_ir, fre_hi_ir_t, R_ir_r, is_rich_mask)

        R_vis_g = F.interpolate(R_vis, size=Z_vis.shape[-2:], mode='bilinear', align_corners=False)
        R_ir_g = F.interpolate(R_ir, size=Z_ir.shape[-2:], mode='bilinear', align_corners=False)
        if self._zero_R_all:
            R_vis_g = torch.zeros_like(R_vis_g)
            R_ir_g = torch.zeros_like(R_ir_g)

        G_F = self.detail_fuse_gate(torch.cat([Z_vis, Z_ir, R_vis_g, R_ir_g], dim=1))
        fused_detail = G_F * self.detail_fuse_pw(torch.cat([Z_vis, Z_ir], dim=1))
        fused_base = self.base_fuse(base_vis, base_ir)
        fused_img, _ = self.decoder(vis, fused_base, fused_detail)

        return {'fused': fused_img, 'q_pair': q_pair,
                'is_rich': bool(is_rich_mask.any().item()),
                'is_rich_mask': is_rich_mask,
                'base_vis': base_vis, 'base_ir': base_ir,
                'detail_vis': Z_vis, 'detail_ir': Z_ir}


class SFDFuseBaseline(nn.Module):
    """Original SFDFuse architecture (no PN-Fuse modifications)"""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # ✅ Use original Restormer_Encoder (returns 2 values, not 3)
        self.encoder = Restormer_Encoder()
        self.decoder = Restormer_Decoder_Phase()
        self.base_fuse = FeatureInteractionBlock(dim=64, num_heads=8, init_fusion=True)
        self.detail_fuse = FeatureInteractionBlock(dim=64, num_heads=8, init_fusion=False)

    def forward(self, vis, ir, eta=None, force_is_rich_mask=None):
        bv, dv = self.encoder(vis)
        bi, di = self.encoder(ir)
        fused_base = self.base_fuse(bv, bi)
        fused_detail = self.detail_fuse(dv, di)
        fused_img, _ = self.decoder(vis, fused_base, fused_detail)
        return {'fused': fused_img,
                'q_pair': torch.ones(vis.shape[0], device=vis.device),
                'is_rich': True,
                'is_rich_mask': torch.ones(vis.shape[0], dtype=torch.bool, device=vis.device),
                'base_vis': bv, 'base_ir': bi,
                'detail_vis': dv, 'detail_ir': di}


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
