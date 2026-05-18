"""
EIS analysis for MG-63 osteosarcoma cell data
- Nyquist and Bode plots
- Single vs Double Cole-Cole model fitting
- AIC-based model selection
"""
import numpy as np
from scipy.optimize import curve_fit, differential_evolution
from scipy.interpolate import interp1d
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

PROJECT_DIR = Path(r"E:\Projects\eis-cell-analysis")
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = PROJECT_DIR / "output"
OUT_DIR.mkdir(exist_ok=True)

# ============================================================
# 1. Parse data files
# ============================================================
def parse_eis_file(filepath):
    """Parse Agilent 4294A data file. Returns (freq, Z_real, Z_imag)."""
    with open(filepath, 'r') as f:
        lines = f.readlines()

    freq, real, imag = [], [], []
    in_data = False
    for line in lines:
        line = line.strip()
        if line.startswith('"TRACE: B"'):
            break  # trace B is duplicate, stop here
        if line.startswith('"Frequency"'):
            in_data = True
            continue
        if not in_data or not line:
            continue
        if line.startswith('"') and line.endswith('"'):
            continue
        parts = line.split('\t')
        if len(parts) >= 3:
            try:
                freq.append(float(parts[0]))
                real.append(float(parts[1]))
                imag.append(float(parts[2]))
            except ValueError:
                continue

    return np.array(freq), np.array(real), np.array(imag)


def compute_impedance(freq, real, imag):
    """
    Interpret raw data as complex impedance Z = Z' + j*Z''.
    Nyquist: -Z'' vs Z'
    Bode: |Z| and phase vs freq
    """
    Z_real = real.copy()
    Z_imag = imag.copy()  # already negative for capacitive systems
    Z_mod = np.sqrt(Z_real**2 + Z_imag**2)
    Z_phase = np.arctan2(Z_imag, Z_real) * 180 / np.pi  # degrees
    return Z_real, Z_imag, Z_mod, Z_phase


# ============================================================
# 2. Cole-Cole impedance models
# ============================================================
def single_cole_impedance(params, freq):
    """
    Single Cole-Cole model.
    params: [R0, Rinf, tau, alpha]
    Z(ω) = Rinf + (R0 - Rinf) / (1 + (j*ω*τ)^α)
    """
    R0, Rinf, tau, alpha = params
    omega = 2 * np.pi * freq
    x = omega * tau
    x_alpha = x ** alpha
    cos_term = np.cos(alpha * np.pi / 2)
    sin_term = np.sin(alpha * np.pi / 2)

    denom = 1 + 2 * x_alpha * cos_term + x_alpha**2
    Z_re = Rinf + (R0 - Rinf) * (1 + x_alpha * cos_term) / denom
    Z_im = -(R0 - Rinf) * x_alpha * sin_term / denom
    return Z_re, Z_im


def double_cole_impedance(params, freq):
    """
    Double Cole-Cole model (two relaxations in series).
    params: [R0, Rinf, tau1, alpha1, tau2, alpha2, w] where w = weight of 1st arc
    Z(ω) = Rinf + w*(R0-Rinf)/(1+(j*ω*τ1)^α1) + (1-w)*(R0-Rinf)/(1+(j*ω*τ2)^α2)
    """
    R0, Rinf, tau1, alpha1, tau2, alpha2, w = params
    omega = 2 * np.pi * freq

    def cole_arc(tau, alpha, omega):
        x = omega * tau
        x_alpha = x ** alpha
        cos_term = np.cos(alpha * np.pi / 2)
        sin_term = np.sin(alpha * np.pi / 2)
        denom = 1 + 2 * x_alpha * cos_term + x_alpha**2
        Z_re = (1 + x_alpha * cos_term) / denom
        Z_im = -x_alpha * sin_term / denom
        return Z_re, Z_im

    Z1_re, Z1_im = cole_arc(tau1, alpha1, omega)
    Z2_re, Z2_im = cole_arc(tau2, alpha2, omega)

    dR = R0 - Rinf
    Z_re = Rinf + dR * (w * Z1_re + (1 - w) * Z2_re)
    Z_im = dR * (w * Z1_im + (1 - w) * Z2_im)
    return Z_re, Z_im


# ============================================================
# 3. Fitting with reasonable bounds
# ============================================================
def fit_single_cole(freq, Z_real, Z_imag):
    """Fit single Cole-Cole model to EIS data."""
    Z_mod = np.sqrt(Z_real**2 + Z_imag**2)
    R0_guess = np.max(Z_real)
    Rinf_guess = Z_real[-1] if Z_real[-1] > 0 else np.min(Z_real)

    # Find peak of -Z_imag for tau guess
    peak_idx = np.argmax(-Z_imag)
    fc_guess = freq[peak_idx]
    tau_guess = 1.0 / (2 * np.pi * fc_guess) if fc_guess > 0 else 1e-6

    # Bounds: R0, Rinf, tau, alpha
    bounds = (
        [R0_guess * 0.5, 0, tau_guess * 1e-3, 0.5],
        [R0_guess * 2.0, Rinf_guess * 5, tau_guess * 1e3, 1.0]
    )

    def residual(params, freq, Z_re_obs, Z_im_obs):
        Z_re_pred, Z_im_pred = single_cole_impedance(params, freq)
        return np.concatenate([Z_re_pred - Z_re_obs, Z_im_pred - Z_im_obs])

    try:
        p0 = [R0_guess, Rinf_guess, tau_guess, 0.85]
        popt, _ = curve_fit(
            lambda f, *p: np.concatenate(single_cole_impedance(p, f)),
            freq, np.concatenate([Z_real, Z_imag]),
            p0=p0, bounds=bounds, maxfev=10000
        )
        return popt, True
    except Exception:
        return [R0_guess, Rinf_guess, tau_guess, 0.85], False


def fit_double_cole(freq, Z_real, Z_imag):
    """Fit double Cole-Cole model to EIS data."""
    Z_mod = np.sqrt(Z_real**2 + Z_imag**2)
    R0_guess = np.max(Z_real)
    Rinf_guess = Z_real[-1] if Z_real[-1] > 0 else np.min(Z_real)

    # Find two potential peaks in -Z_imag
    neg_Z_imag = -Z_imag
    # smoothed second derivative to find inflections
    from scipy.signal import find_peaks
    peaks, props = find_peaks(neg_Z_imag, prominence=np.max(neg_Z_imag)*0.02)

    if len(peaks) >= 2:
        sorted_peaks = peaks[np.argsort(neg_Z_imag[peaks])[::-1]]
        tau1_guess = 1.0 / (2 * np.pi * freq[sorted_peaks[0]])
        tau2_guess = 1.0 / (2 * np.pi * freq[sorted_peaks[1]])
    else:
        tau1_guess = 1.0 / (2 * np.pi * freq[np.argmax(neg_Z_imag)])
        tau2_guess = tau1_guess * 100

    # Ensure tau1 > tau2 (tau1 is the low-frequency relaxation)
    if tau1_guess < tau2_guess:
        tau1_guess, tau2_guess = tau2_guess, tau1_guess

    bounds = (
        [R0_guess * 0.5, 0, tau1_guess * 1e-3, 0.5, tau2_guess * 1e-3, 0.5, 0.01],
        [R0_guess * 2.0, Rinf_guess * 5, tau1_guess * 1e3, 1.0, tau2_guess * 1e3, 1.0, 0.99]
    )

    p0 = [R0_guess, Rinf_guess, tau1_guess, 0.85, tau2_guess, 0.85, 0.5]

    def residual(params, freq, Z_re_obs, Z_im_obs):
        Z_re_pred, Z_im_pred = double_cole_impedance(params, freq)
        return np.concatenate([Z_re_pred - Z_re_obs, Z_im_pred - Z_im_obs])

    try:
        popt, _ = curve_fit(
            lambda f, *p: np.concatenate(double_cole_impedance(p, f)),
            freq, np.concatenate([Z_real, Z_imag]),
            p0=p0, bounds=bounds, maxfev=20000
        )
        return popt, True
    except Exception:
        return p0, False


# ============================================================
# 4. Compute AIC for model comparison
# ============================================================
def compute_aic_bic(n_data, n_params, residuals, model_name):
    """Compute AIC and BIC from residuals."""
    rss = np.sum(residuals ** 2)
    n = n_data
    k = n_params

    # AIC = n * ln(RSS/n) + 2k (for normal errors)
    aic = n * np.log(rss / n) + 2 * k
    bic = n * np.log(rss / n) + k * np.log(n)

    return {'model': model_name, 'n_params': k, 'RSS': rss, 'AIC': aic, 'BIC': bic}


# ============================================================
# 5. Plotting
# ============================================================
def plot_file(freq, Z_real, Z_imag, Z_mod, Z_phase, fname, fit_result=None):
    """Generate Nyquist and Bode plots for a single file."""

    # --- Nyquist plot ---
    fig1, ax1 = plt.subplots(figsize=(7, 6))
    ax1.plot(Z_real, -Z_imag, 'b.', ms=4, label='Data')
    ax1.set_xlabel("Z' (Ω)")
    ax1.set_ylabel("-Z'' (Ω)")
    ax1.set_title(f"Nyquist Plot - {fname}")
    ax1.axis('equal')
    ax1.grid(True, alpha=0.3)

    if fit_result:
        sc_params, dc_params, sc_ok, dc_ok, choice = fit_result
        if sc_ok:
            Z_re_sc, Z_im_sc = single_cole_impedance(sc_params, freq)
            ax1.plot(Z_re_sc, -Z_im_sc, 'r-', lw=1.5, label=f'Single Cole')
        if dc_ok:
            Z_re_dc, Z_im_dc = double_cole_impedance(dc_params, freq)
            ax1.plot(Z_re_dc, -Z_im_dc, 'g--', lw=1.5, label=f'Double Cole')
        ax1.legend(fontsize=9)
        ax1.set_title(f"Nyquist Plot - {fname}  [{choice}]")

    fig1.tight_layout()
    fig1.savefig(OUT_DIR / f"{fname}_nyquist.png", dpi=150)
    plt.close(fig1)

    # --- Bode plot ---
    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax2a.loglog(freq, Z_mod, 'b.', ms=4, label='Data')
    ax2a.set_ylabel('|Z| (Ω)')
    ax2a.set_title(f"Bode Plot - {fname}")
    ax2a.grid(True, alpha=0.3)

    ax2b.semilogx(freq, Z_phase, 'b.', ms=4)
    ax2b.set_xlabel('Frequency (Hz)')
    ax2b.set_ylabel('Phase (°)')
    ax2b.grid(True, alpha=0.3)

    if fit_result:
        sc_params, dc_params, sc_ok, dc_ok, choice = fit_result
        if sc_ok:
            Z_re_sc, Z_im_sc = single_cole_impedance(sc_params, freq)
            Z_mod_sc = np.sqrt(Z_re_sc**2 + Z_im_sc**2)
            Z_phase_sc = np.arctan2(Z_im_sc, Z_re_sc) * 180 / np.pi
            ax2a.loglog(freq, Z_mod_sc, 'r-', lw=1.5, label='Single Cole')
            ax2b.semilogx(freq, Z_phase_sc, 'r-', lw=1.5, label='Single Cole')
        if dc_ok:
            Z_re_dc, Z_im_dc = double_cole_impedance(dc_params, freq)
            Z_mod_dc = np.sqrt(Z_re_dc**2 + Z_im_dc**2)
            Z_phase_dc = np.arctan2(Z_im_dc, Z_re_dc) * 180 / np.pi
            ax2a.loglog(freq, Z_mod_dc, 'g--', lw=1.5, label='Double Cole')
            ax2b.semilogx(freq, Z_phase_dc, 'g--', lw=1.5, label='Double Cole')

        ax2a.legend(fontsize=8)
        ax2b.legend(fontsize=8)

    fig2.tight_layout()
    fig2.savefig(OUT_DIR / f"{fname}_bode.png", dpi=150)
    plt.close(fig2)


# ============================================================
# 6. Main analysis
# ============================================================
def analyze_file(filepath):
    """Full analysis pipeline for one file."""
    fname = filepath.stem
    print(f"\n{'='*60}")
    print(f"Analyzing: {fname}")

    freq, raw_real, raw_imag = parse_eis_file(filepath)
    if len(freq) == 0:
        print(f"  No data found!")
        return None

    Z_real, Z_imag, Z_mod, Z_phase = compute_impedance(freq, raw_real, raw_imag)

    n_pts = len(freq)

    # Fit single Cole
    sc_params, sc_ok = fit_single_cole(freq, Z_real, Z_imag)
    if sc_ok:
        Z_re_sc, Z_im_sc = single_cole_impedance(sc_params, freq)
        res_sc = np.concatenate([Z_re_sc - Z_real, Z_im_sc - Z_imag])
        sc_aic = compute_aic_bic(2 * n_pts, 4, res_sc, "Single Cole")
        print(f"  Single Cole: R0={sc_params[0]:.0f}, Rinf={sc_params[1]:.0f}, "
              f"τ={sc_params[2]:.2e}, α={sc_params[3]:.3f}")
        print(f"    AIC={sc_aic['AIC']:.1f}, BIC={sc_aic['BIC']:.1f}, RSS={sc_aic['RSS']:.1f}")
    else:
        sc_aic = {'AIC': np.inf, 'BIC': np.inf, 'RSS': np.inf}
        print(f"  Single Cole: fit failed")

    # Fit double Cole
    dc_params, dc_ok = fit_double_cole(freq, Z_real, Z_imag)
    if dc_ok:
        Z_re_dc, Z_im_dc = double_cole_impedance(dc_params, freq)
        res_dc = np.concatenate([Z_re_dc - Z_real, Z_im_dc - Z_imag])
        dc_aic = compute_aic_bic(2 * n_pts, 7, res_dc, "Double Cole")
        print(f"  Double Cole: R0={dc_params[0]:.0f}, Rinf={dc_params[1]:.0f}, "
              f"τ1={dc_params[2]:.2e}, α1={dc_params[3]:.3f}, "
              f"τ2={dc_params[4]:.2e}, α2={dc_params[5]:.3f}, w={dc_params[6]:.3f}")
        print(f"    AIC={dc_aic['AIC']:.1f}, BIC={dc_aic['BIC']:.1f}, RSS={dc_aic['RSS']:.1f}")
    else:
        dc_aic = {'AIC': np.inf, 'BIC': np.inf, 'RSS': np.inf}
        print(f"  Double Cole: fit failed")

    # Model selection: prefer double Cole only if AIC improvement > 2
    delta_aic = sc_aic['AIC'] - dc_aic['AIC']
    if dc_ok and delta_aic > 2:
        choice = "Double Cole"
    else:
        choice = "Single Cole"

    print(f"  => Selected model: {choice}  (ΔAIC = {delta_aic:.1f})")

    fit_result = (sc_params, dc_params, sc_ok, dc_ok, choice)

    # Plot
    plot_file(freq, Z_real, Z_imag, Z_mod, Z_phase, fname, fit_result)

    return {
        'file': fname,
        'freq': freq,
        'Z_real': Z_real,
        'Z_imag': Z_imag,
        'Z_mod': Z_mod,
        'Z_phase': Z_phase,
        'single_cole_params': sc_params if sc_ok else None,
        'double_cole_params': dc_params if dc_ok else None,
        'selected_model': choice,
        'delta_aic': delta_aic,
        'sc_aic': sc_aic,
        'dc_aic': dc_aic,
        'n_points': n_pts,
    }


def plot_summary(all_results):
    """Create a summary figure comparing Nyquist plots across groups."""
    # Group files by prefix (21**, 22**, 25**, 26**)
    groups = {}
    for r in all_results:
        prefix = r['file'][:2]
        groups.setdefault(prefix, []).append(r)

    n_groups = len(groups)
    fig, axes = plt.subplots(1, n_groups, figsize=(5*n_groups, 4.5), squeeze=False)
    axes = axes[0]

    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for ax, (group_name, group_results) in zip(axes, sorted(groups.items())):
        for i, r in enumerate(group_results):
            c = colors[i % len(colors)]
            ax.plot(r['Z_real'], -r['Z_imag'], '.', ms=3, color=c,
                    alpha=0.7, label=r['file'])
        ax.set_xlabel("Z' (Ω)")
        ax.set_ylabel("-Z'' (Ω)")
        ax.set_title(f"Group {group_name}**")
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6, loc='upper right')

    fig.tight_layout()
    fig.savefig(OUT_DIR / "summary_all_groups.png", dpi=200)
    plt.close(fig)
    print(f"\nSummary plot saved.")


def print_final_report(all_results):
    """Print a final summary report."""
    print(f"\n{'='*70}")
    print(f"{'FINAL SUMMARY':^70}")
    print(f"{'='*70}")
    print(f"{'File':<10} {'Model':<14} {'ΔAIC':>8} {'R0':>10} {'Rinf':>8} {'τ_main':>12}")
    print(f"{'-'*10} {'-'*14} {'-'*8} {'-'*10} {'-'*8} {'-'*12}")

    single_count = 0
    double_count = 0
    for r in all_results:
        model = r['selected_model']
        if 'Single' in model:
            single_count += 1
        else:
            double_count += 1
        params = r.get('single_cole_params') if 'Single' in model else r.get('double_cole_params')
        if params is not None:
            if 'Single' in model:
                print(f"{r['file']:<10} {model:<14} {r['delta_aic']:>8.1f} {params[0]:>10.0f} {params[1]:>8.0f} {params[2]:>12.2e}")
            else:
                print(f"{r['file']:<10} {model:<14} {r['delta_aic']:>8.1f} {params[0]:>10.0f} {params[1]:>8.0f} {params[2]:>12.2e}")
        else:
            print(f"{r['file']:<10} {'FAILED':<14} {'---':>8} {'---':>10} {'---':>8} {'---':>12}")

    print(f"{'-'*70}")
    print(f"Single Cole: {single_count}/{len(all_results)}  |  Double Cole: {double_count}/{len(all_results)}")

    # Per-group summary
    groups = {}
    for r in all_results:
        prefix = r['file'][:2]
        groups.setdefault(prefix, []).append(r)

    print(f"\n{'='*70}")
    print(f"{'MODEL SELECTION BY GROUP':^70}")
    print(f"{'='*70}")
    for gname, grp in sorted(groups.items()):
        sc = sum(1 for r in grp if 'Single' in r['selected_model'])
        dc = sum(1 for r in grp if 'Double' in r['selected_model'])
        avg_daic = np.mean([r['delta_aic'] for r in grp])
        print(f"  Group {gname}**: {sc}× Single, {dc}× Double  (mean ΔAIC = {avg_daic:.1f})")

    print(f"\n  Interpretation:")
    print(f"  - ΔAIC > 2  → Double Cole significantly better (two relaxations present)")
    print(f"  - ΔAIC ≤ 2  → Single Cole sufficient (one dominant relaxation)")
    print(f"{'='*70}")


# ============================================================
# Execute
# ============================================================
if __name__ == "__main__":
    txt_files = sorted(DATA_DIR.glob("*.TXT"))
    print(f"Found {len(txt_files)} data files")

    all_results = []
    for fp in txt_files:
        result = analyze_file(fp)
        if result:
            all_results.append(result)

    if all_results:
        plot_summary(all_results)
        print_final_report(all_results)
    else:
        print("No data processed!")

    print(f"\nAll output saved to: {OUT_DIR}")
