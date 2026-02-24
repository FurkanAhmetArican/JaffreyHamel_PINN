"""
Parametrik PINN: Blood-based ternary nanofluid Jeffrey–Hamel akışı
Makale: Investigation of temperature jump, first and second-order velocity slip effects...

Girdi: η (dimensionless angle), Re, Ha, α, s1, m, Pr, Ec, n
Çıktı: F(η), Θ(η) — 2 başlı (F', Θ' autograd ile)
ODEs: Eq 9 (momentum), Eq 10 (enerji)
BC: η=0 → F(0)=1, F'(0)=0, Θ'(0)=0; η=1 → first-order slip (Eq 11)
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_bvp

# -----------------------------------------------------------------------------
# Fiziksel sabitler (makale Table 2)
# -----------------------------------------------------------------------------
RHO_F, CP_F, K_F, SIG_F = 1063.0, 3594.0, 0.492, 0.8   # Blood
RHO_1, CP_1, K_1, SIG_1 = 3970.0, 765.0, 40.0, 36.9e6  # Al2O3
RHO_2, CP_2, K_2, SIG_2 = 4250.0, 686.2, 8.9538, 2.4e6 # TiO2
RHO_3, CP_3, K_3, SIG_3 = 10500.0, 235.0, 429.0, 63e6  # Ag
PHI1, PHI2, PHI3 = 0.02, 0.02, 0.02


def compute_A(params):
    """A1–A5 katsayıları (makale, n = shape factor)."""
    n = params["n"]
    A1 = 1.0 / ((1 - PHI1) ** 2.5 * (1 - PHI2) ** 2.5 * (1 - PHI3) ** 2.5)
    rho_nf = (1 - PHI2) * ((1 - PHI1) * RHO_F + PHI1 * RHO_1) + PHI2 * RHO_2
    rho_hnf = (1 - PHI3) * rho_nf + PHI3 * RHO_3
    A2 = rho_hnf / RHO_F
    rcp_nf = (1 - PHI2) * ((1 - PHI1) * RHO_F * CP_F + PHI1 * RHO_1 * CP_1) + PHI2 * RHO_2 * CP_2
    rcp_hnf = (1 - PHI3) * rcp_nf + PHI3 * RHO_3 * CP_3
    A3 = rcp_hnf / (RHO_F * CP_F)
    knf = K_F * (K_1 + (n - 1) * K_F - (n - 1) * PHI1 * (K_F - K_1)) / (K_1 + (n - 1) * K_F + PHI1 * (K_F - K_1))
    khnf = knf * (K_2 + (n - 1) * knf - (n - 1) * PHI2 * (knf - K_2)) / (K_2 + (n - 1) * knf + PHI2 * (knf - K_2))
    ktnf = khnf * (K_3 + (n - 1) * khnf - (n - 1) * PHI3 * (khnf - K_3)) / (K_3 + (n - 1) * khnf + PHI3 * (khnf - K_3))
    A4 = ktnf / K_F
    sgnf = SIG_F * (SIG_1 + (n - 1) * SIG_F - (n - 1) * PHI1 * (SIG_F - SIG_1)) / (SIG_1 + (n - 1) * SIG_F + PHI1 * (SIG_F - SIG_1))
    sghnf = sgnf * (SIG_2 + (n - 1) * sgnf - (n - 1) * PHI2 * (sgnf - SIG_2)) / (SIG_2 + (n - 1) * sgnf + PHI2 * (sgnf - SIG_2))
    sgtnf = sghnf * (SIG_3 + (n - 1) * sghnf - (n - 1) * PHI3 * (sghnf - SIG_3)) / (SIG_3 + (n - 1) * sghnf + PHI3 * (sghnf - SIG_3))
    A5 = sgtnf / SIG_F
    return A1, A2, A3, A4, A5


def to_input(params):
    """Parametreleri [0,1] aralığına normalize et."""
    ranges = {
        "Re": (10, 200), "Ha": (10, 40), "alpha": (-5 * np.pi / 180, 5 * np.pi / 180),
        "s1": (0, 0.6), "m": (0, 0.6), "Pr": (20, 22), "Ec": (0.05, 0.1), "n": (3, 8.6),
    }
    out = []
    for k in ["Re", "Ha", "alpha", "s1", "m", "Pr", "Ec", "n"]:
        lo, hi = ranges[k]
        out.append((params[k] - lo) / (hi - lo))
    return np.array(out, dtype=np.float32)


# -----------------------------------------------------------------------------
# Model: 2 çıkış F(η), Θ(η). F'=∂F/∂η, Θ'=∂Θ/∂η autograd ile.
# Ansatz: F=1+η²·f, Θ=1+η²·θ → F(0)=1, F'(0)=0, Θ'(0)=0
# Aktivasyon: SiLU (Swish) — PINN'ler için daha stabil
# -----------------------------------------------------------------------------
def _mlp(in_dim, out_dim, hidden):
    """MLP: Linear → SiLU → ... → Linear."""
    layers = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class PINN(nn.Module):
    """2 çıkış: F(η), Θ(η). SiLU aktivasyon.
    Eq 9 integral formu: F'' + K·F + M·F² = C, C = F''(0) + K + M (η=0 BC'den dinamik)."""
    def __init__(self, hidden=(128, 128, 128, 64)):
        super().__init__()
        layers = []
        in_dim = 9
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.SiLU()]
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.f_out = _mlp(in_dim, 1, hidden=(64, 64, 32))
        self.theta_out = _mlp(in_dim, 1, hidden=(64, 64, 32))

    def forward(self, eta, params_vec):
        x = torch.cat([eta, params_vec], dim=1)
        h = self.backbone(x)
        f = self.f_out(h)
        theta = self.theta_out(h)
        eta2 = eta * eta
        F = 1.0 + eta2 * f
        Theta = 1.0 + eta2 * theta
        return F, Theta


def grad(y, x):
    """∂y/∂x"""
    g, = torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)
    return g


def loss_ode9(model, eta, params, device):
    """Eq 9 integral formu: F'' + K·F + M·F² = C.
    C = F''(0) + K + M (η=0 BC: F(0)=1) — dinamik hesaplama, ek parametre yok."""
    A1, A2, A5 = params["A1"], params["A2"], params["A5"]
    Re, Ha, alpha = params["Re"], params["Ha"], params["alpha"]
    a2 = alpha ** 2
    K = 4 * a2 - (A5 / A1) * (Ha ** 2) * a2
    M = (A2 / A1) * Re * alpha

    # ADIM 1: η=0'dan C'yi dinamik bul (F''(0) + K·1 + M·1²)
    eta_zero = torch.tensor([[0.0]], device=device, requires_grad=True)
    pvec_zero = torch.tensor(to_input(params), device=device).unsqueeze(0)
    F_zero, _ = model(eta_zero, pvec_zero)
    Fp_zero = grad(F_zero, eta_zero)
    Fpp_zero = grad(Fp_zero, eta_zero)
    C = Fpp_zero.squeeze() + K + M
    C = C.detach()  # stabilite için; gradyan Fpp üzerinden akar

    # ADIM 2: Tüm η noktalarında residual
    eta = eta.detach().requires_grad_(True)
    pvec = torch.tensor(to_input(params), device=device).unsqueeze(0).expand(eta.shape[0], -1)
    F, _ = model(eta, pvec)
    F = F.squeeze()
    Fpp = grad(grad(F, eta), eta)
    res = Fpp + K * F + M * (F ** 2) - C
    scale = max(1.0, abs(K), abs(M))
    return torch.nn.functional.huber_loss(res / scale, torch.zeros_like(res), delta=1.0)


def loss_ode10(model, eta, params, device):
    """Eq 10: Θ'' + 4α²Θ + 2(A3/A4)α²·Pr·F·Θ + (A1/A4)·Pr·Ec/Re·(4α²F² + F'²) = 0
    Huber loss + denklem normalizasyonu."""
    A1, A3, A4 = params["A1"], params["A3"], params["A4"]
    Re, Pr, Ec, alpha = params["Re"], params["Pr"], params["Ec"], params["alpha"]
    eta = eta.detach().requires_grad_(True)
    pvec = torch.tensor(to_input(params), device=device).unsqueeze(0).expand(eta.shape[0], -1)
    F, Theta = model(eta, pvec)
    F, Theta = F.squeeze(), Theta.squeeze()
    Fp = grad(F, eta)
    Thp = grad(Theta, eta)
    Thpp = grad(Thp, eta)
    a2 = alpha ** 2
    res = Thpp + 4 * a2 * Theta + 2 * (A3 / A4) * a2 * Pr * F * Theta \
          + (A1 / A4) * (Pr * Ec / Re) * (4 * a2 * F ** 2 + Fp ** 2)
    scale = max(1.0, 4 * a2, 2 * (A3 / A4) * a2 * Pr, (A1 / A4) * Pr * Ec / Re)
    res_norm = res / scale
    return torch.nn.functional.huber_loss(res_norm, torch.zeros_like(res_norm), delta=1.0)


def solve_numerical_bvp(params, n_points=100):
    """
    Eq 9+10 sayısal çözümü (solve_bvp). Düşük Re,Ha için güvenilir.
    Başarısızsa None döner.
    """
    A1, A2, A3, A4, A5 = params["A1"], params["A2"], params["A3"], params["A4"], params["A5"]
    Re, Ha, alpha = params["Re"], params["Ha"], params["alpha"]
    Pr, Ec, s1, m = params["Pr"], params["Ec"], params["s1"], params["m"]
    c, a2 = (A1 / A2) * s1, alpha ** 2

    def fun(eta, y):
        # y = [F, F', F'', Θ, Θ']
        F, Fp, Fpp, Th, Thp = y[0], y[1], y[2], y[3], y[4]
        Fppp = -4 * a2 * Fp - 2 * (A2 / A1) * Re * alpha * F * Fp + (A5 / A1) * (Ha ** 2) * a2 * Fp
        Thpp = -4 * a2 * Th - 2 * (A3 / A4) * a2 * Pr * F * Th \
               - (A1 / A4) * (Pr * Ec / Re) * (4 * a2 * F ** 2 + Fp ** 2)
        return np.vstack([Fp, Fpp, Fppp, Thp, Thpp])

    def bc(ya, yb):
        return np.array([
            ya[0] - 1, ya[1], ya[4],
            yb[0] + c * yb[1], yb[3] - (1 - m * yb[4])
        ])

    eta_mesh = np.linspace(0, 1, n_points)
    # Başlangıç tahmini: F≈1-η², Θ≈1
    y_init = np.array([
        1 - eta_mesh ** 2,
        -2 * eta_mesh,
        np.full_like(eta_mesh, -2),
        0.5 + 0.5 * eta_mesh,
        0.5 * np.ones_like(eta_mesh)
    ])
    try:
        sol = solve_bvp(fun, bc, eta_mesh, y_init, max_nodes=2000, verbose=0)
        if not sol.success:
            return None
        return sol.x, sol.y[0], sol.y[3]  # eta, F, Θ
    except Exception:
        return None


def loss_data(model, eta_data, F_data, Theta_data, params, device, w_data=1.0):
    """Gözetimli data anchoring: sayısal çözümle tahmin uyumu (η grid)."""
    pvec = torch.tensor(to_input(params), device=device).unsqueeze(0).expand(eta_data.shape[0], -1)
    F_pred, Theta_pred = model(eta_data, pvec)
    F_pred, Theta_pred = F_pred.squeeze(), Theta_pred.squeeze()
    Lf = torch.nn.functional.mse_loss(F_pred, F_data)
    Lth = torch.nn.functional.mse_loss(Theta_pred, Theta_data)
    return w_data * (Lf + Lth)


def loss_wall_batch(model, data_list, device):
    """Table 6/7 duvar verisi batch loss: F(1), F'(1), Θ(1), Θ'(1) MSE."""
    if not data_list:
        return torch.tensor(0.0, device=device)
    eta1 = torch.tensor([[1.0]], device=device, requires_grad=True)
    losses = []
    for d in data_list:
        p = d["params"]
        pvec = torch.tensor(to_input(p), device=device).unsqueeze(0)
        eta_in = eta1.detach().requires_grad_(True)
        F, Th = model(eta_in, pvec)
        F_val, Th_val = F.squeeze(), Th.squeeze()
        Fp_val = grad(F, eta_in).squeeze()
        Thp_val = grad(Th, eta_in).squeeze()
        lf = (F_val - d["F1"]) ** 2 + (Fp_val - d["Fp1"]) ** 2
        lth = (Th_val - d["Th1"]) ** 2 + (Thp_val - d["Thp1"]) ** 2
        losses.append(lf + lth)
    return torch.stack(losses).mean()


def get_wall_predictions(model, data_list, device):
    """Tüm duvar verisi için (ref, pred) çiftleri döndür."""
    if not data_list:
        return []
    eta1 = torch.tensor([[1.0]], device=device, requires_grad=True)
    results = []
    for d in data_list:
        p = d["params"]
        pvec = torch.tensor(to_input(p), device=device).unsqueeze(0)
        with torch.no_grad():
            F, Th = model(eta1, pvec)
        F_val, Th_val = F.squeeze().item(), Th.squeeze().item()
        eta_in = eta1.detach().requires_grad_(True)
        pvec_in = torch.tensor(to_input(p), device=device).unsqueeze(0)
        F_in, Th_in = model(eta_in, pvec_in)
        Fp_val = grad(F_in, eta_in).squeeze().item()
        Thp_val = grad(Th_in, eta_in).squeeze().item()
        ref = (d["F1"], d["Fp1"], d["Th1"], d["Thp1"])
        pred = (F_val, Fp_val, Th_val, Thp_val)
        err_pct = np.mean([100 * abs(pred[i] - ref[i]) / max(abs(ref[i]), 1e-8) for i in range(4)])
        results.append({"params": p, "ref": ref, "pred": pred, "err_pct": err_pct})
    return results


def print_predictions_table(model, data_list, device):
    """Tüm tablo için ref vs pred karşılaştırma tablosu."""
    preds = get_wall_predictions(model, data_list, device)
    if not preds:
        print("(veri yok)")
        return
    print("\n" + "=" * 115)
    print("Table 6+7 — Referans vs PINN Tahminleri (η=1 duvar değerleri)")
    print("=" * 115)
    hdr = f"{'#':>3} {'Re':>4} {'Ha':>3} {'α°':>4} {'s1':>4} | {'F(1)':^15} {'Fp(1)':^15} {'Θ(1)':^15} {'Θp(1)':^15} | {'Err%':>6}"
    print(hdr)
    print(f"    {'':4} {'':3} {'':4} {'':4} | {'ref / pred':^15} {'ref / pred':^15} {'ref / pred':^15} {'ref / pred':^15} |")
    print("-" * 115)
    for i, r in enumerate(preds, 1):
        p = r["params"]
        ref, pred = r["ref"], r["pred"]
        alpha_deg = int(round(p["alpha"] * 180 / np.pi))
        row = (f"{i:>3} {p['Re']:>4.0f} {p['Ha']:>3.0f} {alpha_deg:>4} {p['s1']:>4.2f} | "
               f"{ref[0]:>7.4f}/{pred[0]:>7.4f} {ref[1]:>7.4f}/{pred[1]:>7.4f} "
               f"{ref[2]:>7.4f}/{pred[2]:>7.4f} {ref[3]:>7.4f}/{pred[3]:>7.4f} | {r['err_pct']:>6.1f}")
        print(row)
    print("-" * 115)
    mape = np.mean([x["err_pct"] for x in preds])
    print(f"Ortalama MAPE: {mape:.1f}%")
    print("=" * 115)


def eval_wall_mape(model, data_list, device):
    """Duvar verisi üzerinde MAPE % (validasyon/test)."""
    if not data_list:
        return 0.0
    eta1 = torch.tensor([[1.0]], device=device, requires_grad=True)
    errs = []
    for d in data_list:
        p = d["params"]
        pvec = torch.tensor(to_input(p), device=device).unsqueeze(0)
        with torch.no_grad():
            F, Th = model(eta1, pvec)
        F_val, Th_val = F.squeeze().item(), Th.squeeze().item()
        eta_in = eta1.detach().requires_grad_(True)
        pvec_in = torch.tensor(to_input(p), device=device).unsqueeze(0)
        F_in, Th_in = model(eta_in, pvec_in)
        Fp_val = grad(F_in, eta_in).squeeze().item()
        Thp_val = grad(Th_in, eta_in).squeeze().item()
        ref = [d["F1"], d["Fp1"], d["Th1"], d["Thp1"]]
        pred = [F_val, Fp_val, Th_val, Thp_val]
        for i in range(4):
            errs.append(100 * abs(pred[i] - ref[i]) / max(abs(ref[i]), 1e-8))
    return float(np.mean(errs))


# -----------------------------------------------------------------------------
# Table 6 + Table 7 (Makale) — Dataset. Duvar değerleri F(1), F'(1), Θ(1), Θ'(1)
# Table 7 sadece Θ veriyor; F,F' için solve_bvp kullanılacak
# -----------------------------------------------------------------------------
TABLE6_RAW = [
    # Re (Ha=10, s1=0.1)
    {"Re": 10, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.1473, "Fp1": -1.6315, "Th1": 1.0465, "Thp1": -0.465},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.0893, "Fp1": -0.9896, "Th1": 1.0264, "Thp1": -0.2641},
    {"Re": 100, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.0188, "Fp1": -0.2082, "Th1": 1.0206, "Thp1": -0.2064},
    {"Re": 150, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": -0.0367, "Fp1": 0.4069, "Th1": 1.0166, "Thp1": -0.1662},
    {"Re": 200, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": -0.0759, "Fp1": 0.8407, "Th1": 1.0136, "Thp1": -0.1359},
    {"Re": 10, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.174, "Fp1": -1.9269, "Th1": 1.0483, "Thp1": -0.4832},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2207, "Fp1": -2.4451, "Th1": 1.0326, "Thp1": -0.3257},
    {"Re": 100, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2677, "Fp1": -2.9653, "Th1": 1.0318, "Thp1": -0.318},
    {"Re": 150, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.3049, "Fp1": -3.3771, "Th1": 1.032, "Thp1": -0.3197},
    {"Re": 200, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.3352, "Fp1": -3.7123, "Th1": 1.0322, "Thp1": -0.3221},
    # Ha (Re=50, s1=0.1)
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.0893, "Fp1": -0.9896, "Th1": 1.0264, "Thp1": -0.2641},
    {"Re": 50, "Ha": 20, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.1181, "Fp1": -1.3083, "Th1": 1.0276, "Thp1": -0.2761},
    {"Re": 50, "Ha": 30, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.1593, "Fp1": -1.7646, "Th1": 1.0294, "Thp1": -0.2938},
    {"Re": 50, "Ha": 40, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2059, "Fp1": -2.2811, "Th1": 1.0314, "Thp1": -0.3138},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2207, "Fp1": -2.4451, "Th1": 1.0326, "Thp1": -0.3257},
    {"Re": 50, "Ha": 20, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2377, "Fp1": -2.6334, "Th1": 1.0332, "Thp1": -0.3319},
    {"Re": 50, "Ha": 30, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2624, "Fp1": -2.9066, "Th1": 1.034, "Thp1": -0.3405},
    {"Re": 50, "Ha": 40, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2913, "Fp1": -3.2261, "Th1": 1.035, "Thp1": -0.3498},
    # s1 (Re=50, Ha=10)
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0, "Fp1": -1.1575, "Th1": 1.0263, "Thp1": -0.2628},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.2, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.1571, "Fp1": -0.8698, "Th1": 1.0266, "Thp1": -0.2659},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.4, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.2555, "Fp1": -0.7075, "Th1": 1.027, "Thp1": -0.2696},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.6, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.3254, "Fp1": -0.6008, "Th1": 1.0273, "Thp1": -0.273},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0, "Fp1": -3.0302, "Th1": 1.0336, "Thp1": -0.3356},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.2, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.3667, "Fp1": -2.031, "Th1": 1.0322, "Thp1": -0.3225},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.4, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.5429, "Fp1": -1.5034, "Th1": 1.0322, "Thp1": -0.3224},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.6, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "F1": 0.6437, "Fp1": -1.1884, "Th1": 1.0324, "Thp1": -0.3242},
]


TABLE7_RAW = [
    # m (Re=50, Ha=10, n=3, s1=0.1, Pr=21, Ec=0.1) — sadece Θ; F,F' solve_bvp ile
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1, "Thp1": -0.2584},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.2, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.054, "Thp1": -0.2701},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.4, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.1131, "Thp1": -0.2829},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.6, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.1781, "Thp1": -0.2969},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1, "Thp1": -0.3169},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.2, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.067, "Thp1": -0.335},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.4, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.1421, "Thp1": -0.3553},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.6, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.2269, "Thp1": -0.3782},
    # Pr
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 20, "Ec": 0.1, "n": 3, "Th1": 1.0252, "Thp1": -0.2519},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.0264, "Thp1": -0.2641},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 22, "Ec": 0.1, "n": 3, "Th1": 1.0276, "Thp1": -0.2765},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 20, "Ec": 0.1, "n": 3, "Th1": 1.031, "Thp1": -0.3101},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.0326, "Thp1": -0.3257},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 22, "Ec": 0.1, "n": 3, "Th1": 1.0341, "Thp1": -0.3415},
    # n
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.0264, "Thp1": -0.2641},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 4.9, "Th1": 1.0242, "Thp1": -0.2419},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 5.7, "Th1": 1.0234, "Thp1": -0.2338},
    {"Re": 50, "Ha": 10, "alpha_deg": 5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 8.6, "Th1": 1.0209, "Thp1": -0.2094},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3, "Th1": 1.0326, "Thp1": -0.3257},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 4.9, "Th1": 1.0297, "Thp1": -0.2973},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 5.7, "Th1": 1.0287, "Thp1": -0.287},
    {"Re": 50, "Ha": 10, "alpha_deg": -5, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 8.6, "Th1": 1.0256, "Thp1": -0.256},
]


def _solve_bvp_wall_values(params):
    """solve_bvp ile F(1), F'(1), Θ(1), Θ'(1) döndür. Başarısızsa None."""
    A1, A2, A3, A4, A5 = params["A1"], params["A2"], params["A3"], params["A4"], params["A5"]
    Re, Ha, alpha = params["Re"], params["Ha"], params["alpha"]
    Pr, Ec, s1, m = params["Pr"], params["Ec"], params["s1"], params["m"]
    c, a2 = (A1 / A2) * s1, alpha ** 2

    def fun(eta, y):
        F, Fp, Fpp, Th, Thp = y[0], y[1], y[2], y[3], y[4]
        Fppp = -4 * a2 * Fp - 2 * (A2 / A1) * Re * alpha * F * Fp + (A5 / A1) * (Ha ** 2) * a2 * Fp
        Thpp = -4 * a2 * Th - 2 * (A3 / A4) * a2 * Pr * F * Th - (A1 / A4) * (Pr * Ec / Re) * (4 * a2 * F ** 2 + Fp ** 2)
        return np.vstack([Fp, Fpp, Fppp, Thp, Thpp])

    def bc(ya, yb):
        return np.array([ya[0] - 1, ya[1], ya[4], yb[0] + c * yb[1], yb[3] - (1 - m * yb[4])])

    eta_mesh = np.linspace(0, 1, 150)
    y_init = np.array([1 - eta_mesh ** 2, -2 * eta_mesh, np.full_like(eta_mesh, -2), 0.5 + 0.5 * eta_mesh, 0.5 * np.ones_like(eta_mesh)])
    try:
        sol = solve_bvp(fun, bc, eta_mesh, y_init, max_nodes=2000, verbose=0)
        if not sol.success:
            return None
        return sol.y[0][-1], sol.y[1][-1], sol.y[3][-1], sol.y[4][-1]  # F(1), F'(1), Θ(1), Θ'(1)
    except Exception:
        return None


def build_table67_dataset(seed=42):
    """Table 6 + Table 7 birleştir. Table 7 için F1,Fp1 solve_bvp ile. 70/15/15 split."""
    np.random.seed(seed)
    dataset = []
    for row in TABLE6_RAW:
        p = {"Re": row["Re"], "Ha": row["Ha"], "alpha": row["alpha_deg"] * np.pi / 180,
             "s1": row["s1"], "m": row["m"], "Pr": row["Pr"], "Ec": row["Ec"], "n": row["n"]}
        A1, A2, A3, A4, A5 = compute_A(p)
        p["A1"], p["A2"], p["A3"], p["A4"], p["A5"] = A1, A2, A3, A4, A5
        dataset.append({"params": p, "F1": row["F1"], "Fp1": row["Fp1"], "Th1": row["Th1"], "Thp1": row["Thp1"]})
    for row in TABLE7_RAW:
        p = {"Re": row["Re"], "Ha": row["Ha"], "alpha": row["alpha_deg"] * np.pi / 180,
             "s1": row["s1"], "m": row["m"], "Pr": row["Pr"], "Ec": row["Ec"], "n": row["n"]}
        A1, A2, A3, A4, A5 = compute_A(p)
        p["A1"], p["A2"], p["A3"], p["A4"], p["A5"] = A1, A2, A3, A4, A5
        wall = _solve_bvp_wall_values(p)
        if wall is not None:
            F1, Fp1, _, _ = wall
            dataset.append({"params": p, "F1": F1, "Fp1": Fp1, "Th1": row["Th1"], "Thp1": row["Thp1"]})
    n = len(dataset)
    perm = np.random.permutation(n)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    n_test = n - n_train - n_val
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return (
        [dataset[i] for i in train_idx],
        [dataset[i] for i in val_idx],
        [dataset[i] for i in test_idx],
        dataset,
    )


def loss_bc(model, params, device):
    """Eq 11: η=1’de F(1)+c·F'(1)=0, Θ(1)=1-m·Θ'(1). F,F',Θ,Θ' doğrudan çıkıştan."""
    A1, A2 = params["A1"], params["A2"]
    s1, m = params["s1"], params["m"]
    eta = torch.tensor([[1.0]], device=device, requires_grad=True)
    pvec = torch.tensor(to_input(params), device=device).unsqueeze(0)
    F, Theta = model(eta, pvec)
    F, Theta = F.squeeze(), Theta.squeeze()
    Fp = grad(F, eta).squeeze()
    Thp = grad(Theta, eta).squeeze()
    c = (A1 / A2) * s1
    l1 = (F + c * Fp) ** 2
    l2 = (Theta - (1.0 - m * Thp)) ** 2
    return l1 + l2


def sample_batch(n_eta, params, device, boundary_focus=True, boundary_layer_log=True):
    """η ∈ [0,1] kolokasyon noktaları.
    boundary_focus: sınır yakınında yoğunluk.
    boundary_layer_log: η∈[0.8,1] aralığında logaritmik yoğunluk (sınır tabakası)."""
    if boundary_focus:
        n_inner = max(30, n_eta // 2)
        n_boundary = n_eta - n_inner
        eta_inner = np.linspace(0, 0.79, n_inner, dtype=np.float32)
        if boundary_layer_log and n_boundary > 0:
            # η∈[0.8,1] logaritmik: η→1'e yakın yoğun (ξ=-log(1-η) uniform)
            # η = 1 - 0.2·exp(-ξ), ξ∈[0,4] → [0.8, ..., ~1]
            xi = np.linspace(0, 4, n_boundary, dtype=np.float32)
            eta_boundary = np.sort((1 - 0.2 * np.exp(-xi)).astype(np.float32))
        else:
            eta_boundary = np.linspace(0.8, 1.0, n_boundary, dtype=np.float32)
        eta = np.concatenate([eta_inner, eta_boundary]).reshape(-1, 1)
    else:
        eta = np.linspace(0, 1, n_eta, dtype=np.float32).reshape(-1, 1)
    pvec = np.tile(to_input(params), (eta.shape[0], 1))
    return (
        torch.tensor(eta, device=device),
        torch.tensor(pvec, device=device),
        params,
    )


def train(model, device, epochs=10000, n_eta=100, lr=1e-2, params=None):
    """Basit eğitim: Adam."""
    if params is None:
        params = {"Re": 50, "Ha": 10, "alpha": 5 * np.pi / 180, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3}
    A1, A2, A3, A4, A5 = compute_A(params)
    params["A1"], params["A2"], params["A3"], params["A4"], params["A5"] = A1, A2, A3, A4, A5

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        eta_t, pvec_t, _ = sample_batch(n_eta, params, device)
        optim.zero_grad()
        L9 = loss_ode9(model, eta_t, params, device)
        L10 = loss_ode10(model, eta_t, params, device)
        Lbc = loss_bc(model, params, device)
        loss = L9 + L10 + 20 * Lbc
        loss.backward()
        optim.step()
        if (ep + 1) % 1000 == 0:
            print(f"Epoch {ep+1} | Loss: {loss.item():.4e} | L9={L9.item():.2e} L10={L10.item():.2e} Lbc={Lbc.item():.2e}")
    return model


def _make_params(Re, Ha, base=None):
    """Re, Ha ile params oluştur; diğerleri base veya varsayılan."""
    if base is None:
        base = {"alpha": 5 * np.pi / 180, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3}
    p = dict(base)
    p["Re"], p["Ha"] = Re, Ha
    A1, A2, A3, A4, A5 = compute_A(p)
    p["A1"], p["A2"], p["A3"], p["A4"], p["A5"] = A1, A2, A3, A4, A5
    return p


def train_sequential(model, device, epochs=15000, n_eta=100, lr=1e-4, w_bc=100, params=None):
    """
    Dondurmasız, dinamik ağırlıklı eğitim. Tüm ağ aynı anda.
    """
    if params is None:
        params = {"Re": 50, "Ha": 10, "alpha": 5 * np.pi / 180, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3}
    A1, A2, A3, A4, A5 = compute_A(params)
    params["A1"], params["A2"], params["A3"], params["A4"], params["A5"] = A1, A2, A3, A4, A5

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    print(f">>> Eğitim: L9 + L10 + {w_bc}*Lbc (dondurma yok, tüm ağ)")
    for ep in range(epochs):
        eta_t, _, _ = sample_batch(n_eta, params, device)
        optim.zero_grad()
        L9 = loss_ode9(model, eta_t, params, device)
        L10 = loss_ode10(model, eta_t, params, device)
        Lbc = loss_bc(model, params, device)
        loss = L9 + L10 + w_bc * Lbc
        loss.backward()
        optim.step()
        if (ep + 1) % 2000 == 0:
            print(f"  Epoch {ep+1}/{epochs} | L9={L9.item():.4e} L10={L10.item():.4e} Lbc={Lbc.item():.4e}")
    return model


def train_continuation(model, device, n_eta=100, lr=1e-4, w_bc=100, w_data=5.0,
                      stages=None, epochs_per_stage=5000, val_every=2000, seed=42):
    """
    Table 6+7 dataset: %70 train, %15 val, %15 test.
    L = L9 + L10 + w_bc*Lbc + w_data*L_data(train).
    Val MAPE her val_every epoch'ta raporlanır.
    """
    if stages is None:
        stages = [(1, 1), (5, 3), (10, 5), (30, 15), (50, 20), (100, 30), (150, 40)]
    base = {"alpha": 5 * np.pi / 180, "s1": 0.1, "m": 0.1, "Pr": 21, "Ec": 0.1, "n": 3}
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    train_data, val_data, test_data, _ = build_table67_dataset(seed=seed)
    print(f">>> Dataset: train={len(train_data)} val={len(val_data)} test={len(test_data)} (70/15/15)")

    for stage_idx, (Re, Ha) in enumerate(stages):
        params = _make_params(Re, Ha, base)
        print(f"\n--- Stage {stage_idx+1}/{len(stages)}: Re={Re}, Ha={Ha} ---")
        for ep in range(epochs_per_stage):
            optim.zero_grad()
            eta_t, _, _ = sample_batch(n_eta, params, device, boundary_layer_log=True)
            L9 = loss_ode9(model, eta_t, params, device)
            L10 = loss_ode10(model, eta_t, params, device)
            Lbc = loss_bc(model, params, device)
            L_data = loss_wall_batch(model, train_data, device)
            loss = L9 + L10 + w_bc * Lbc + w_data * L_data
            loss.backward()
            optim.step()
            if (ep + 1) % val_every == 0:
                model.eval()
                val_mape = eval_wall_mape(model, val_data, device)
                model.train()
                print(f"  Epoch {ep+1}/{epochs_per_stage} | L9={L9.item():.4e} L10={L10.item():.4e} Lbc={Lbc.item():.4e} Ldata={L_data.item():.4e} | val_MAPE={val_mape:.1f}%")
    # Test raporu
    model.eval()
    test_mape = eval_wall_mape(model, test_data, device)
    print(f"\n>>> Test MAPE: {test_mape:.1f}%")
    return model


def main():
    import os
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINN().to(device)
    model = train_continuation(
        model, device, n_eta=100, w_bc=100, w_data=5.0,
        stages=[(1, 1), (5, 3), (10, 5), (30, 15), (50, 20), (100, 30), (150, 40)],
        epochs_per_stage=5000
    )
    # Model kaydet
    ckpt_path = os.path.join(os.path.dirname(__file__) or ".", "pinn_model.pt")
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    print(f"\n>>> Model kaydedildi: {ckpt_path}")

    # Tüm tablo predict tablosu
    _, _, _, full_data = build_table67_dataset(seed=42)
    model.eval()
    print_predictions_table(model, full_data, device)


if __name__ == "__main__":
    main()
