"""Plot the published panels from simulated signals and numeric posterior draws."""

from .posterior import load_draws
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc_context
from .signals import source, response, shifted, DAY, DT


def finish(fig, out, name, pad=0.10, dpi=600):
    fig.savefig(out / (name + ".pdf"), dpi=dpi, bbox_inches="tight", pad_inches=pad)
    fig.savefig(out / (name + ".png"), dpi=185, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


@rc_context()
def waveform(out, source_file=None):
    if source_file is None:
        # paiping_1.ipynb 4 + 7
        wf_td, tc, _ = response(source("Fig1"))
        time_full = np.arange(len(wf_td)) * DT
        h_img1_full = wf_td * np.sqrt(5.0)
        h_img2_full = shifted(wf_td, 15.0 * DAY) * np.sqrt(4.0)
        wf_lensed_full = h_img1_full + h_img2_full
        show = (time_full / DAY >= 34.79) & (time_full / DAY <= 45.71)
        np.savez_compressed(
            out / "Fig1.npz",
            seconds=time_full[show],
            image1=h_img1_full[show],
            image2=h_img2_full[show],
            beat=wf_lensed_full[show],
            tc_seconds=tc,
        )
        print("Fig1 duration = %.5f d" % (tc / DAY))
    else:
        with np.load(source_file, allow_pickle=False) as saved:
            time_full, h_img1_full, h_img2_full, wf_lensed_full, tc = (
                saved[k] for k in ("seconds", "image1", "image2", "beat", "tc_seconds")
            )
        np.testing.assert_allclose(
            wf_lensed_full, h_img1_full + h_img2_full, atol=0, rtol=1.0e-12
        )
    import matplotlib.ticker as mticker

    t = time_full / DAY

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.linewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": False,
        }
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 8.5),
        sharex=True,
        gridspec_kw={"hspace": 0.0, "height_ratios": [1, 1, 1.15]},
    )
    c1 = "#1F2933"
    c2 = "#0072FF"
    c3 = "#D62728"
    axes[0].plot(t, h_img1_full, color=c1, lw=0.8, label="Image 1")
    axes[1].plot(t, h_img2_full, color=c2, lw=0.8, label="Image 2")
    axes[2].plot(t, wf_lensed_full, color=c3, lw=0.8, label="Beat")

    ylims = [
        (-1.4e-24, 1.4e-24),
        (-1.4e-24, 1.4e-24),
        (-1.8e-24, 1.8e-24),
    ]

    prunes = ["lower", "both", "upper"]

    for i, ax in enumerate(axes):
        ax.set_xlim(34.8, 45.7)
        ax.set_ylim(*ylims[i])

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)

        ax.grid(True, which="major", color="0.82", lw=0.45, alpha=0.55)

        ax.minorticks_on()

        ax.tick_params(
            which="major",
            direction="in",
            length=7,
            width=1.2,
            labelsize=20,
            right=False,
        )

        ax.tick_params(
            which="minor", direction="in", length=3.5, width=0.9, right=False
        )

        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, prune=prunes[i]))

        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.ticklabel_format(
            axis="y", style="sci", scilimits=(-24, -24), useMathText=True
        )

        if i == 0:
            ax.yaxis.get_offset_text().set_fontsize(20)
        else:
            ax.yaxis.get_offset_text().set_visible(False)

    # Show top ticks only on the first panel and bottom labels only on the last.

    axes[0].tick_params(
        axis="x", which="both", top=True, bottom=False, labelbottom=False
    )

    axes[1].tick_params(
        axis="x", which="both", top=False, bottom=False, labelbottom=False
    )

    axes[2].tick_params(
        axis="x", which="both", top=False, bottom=True, labelbottom=True
    )

    axes[1].set_ylabel(r"Strain", fontsize=30)
    axes[2].set_xlabel(r"Time [days]", fontsize=30)

    handles = [
        plt.Line2D([0], [0], color=c1, lw=1.5, label="Image 1"),
        plt.Line2D([0], [0], color=c2, lw=1.5, label="Image 2"),
        plt.Line2D([0], [0], color=c3, lw=1.5, label="Beat"),
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=18,
        frameon=True,
        bbox_to_anchor=(0.5, 0.995),
        handlelength=2.2,
        columnspacing=1.8,
        handletextpad=0.6,
        borderpad=0.35,
    )

    fig.subplots_adjust(top=0.91)

    finish(fig, out, "Fig1", pad=0.08)


@rc_context()
def heatmap(out, name, y_vals, t_delay_days, mismatch_grid, threshold, **meta):
    # Match the common color scale in plot.ipynb (cell 4).

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.labelsize": 26,
            "axes.titlesize": 26,
            "xtick.labelsize": 22,
            "ytick.labelsize": 22,
            "axes.linewidth": 1.25,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    dy = y_vals[1] - y_vals[0]
    dt_delay = t_delay_days[1] - t_delay_days[0]

    y_edges = np.concatenate(
        (
            [y_vals[0] - 0.5 * dy],
            0.5 * (y_vals[1:] + y_vals[:-1]),
            [y_vals[-1] + 0.5 * dy],
        )
    )

    t_edges = np.concatenate(
        (
            [t_delay_days[0] - 0.5 * dt_delay],
            0.5 * (t_delay_days[1:] + t_delay_days[:-1]),
            [t_delay_days[-1] + 0.5 * dt_delay],
        )
    )

    # ===================== log10 mismatch =====================
    positive = mismatch_grid[mismatch_grid > 0.0]
    if positive.size == 0:
        raise ValueError(
            "All mismatch values are non-positive; cannot plot log10 mismatch."
        )

    floor_val = positive.min() * 0.1
    log_mismatch = np.log10(np.clip(mismatch_grid, floor_val, None))

    plot_vmin = -9
    plot_vmax = -2

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.pcolormesh(
        y_edges,
        t_edges,
        log_mismatch,
        shading="auto",
        cmap="viridis",
        vmin=plot_vmin,
        vmax=plot_vmax,
        rasterized=True,
    )

    cb = fig.colorbar(
        im,
        ax=ax,
        pad=0.025,
        fraction=0.055,
        aspect=24,
    )

    cb.set_label(r"$\log_{10}\epsilon$", fontsize=26, labelpad=12)
    cb.ax.tick_params(labelsize=22, direction="in", length=6, width=1.15)
    cb.outline.set_linewidth(1.15)

    levels = np.linspace(plot_vmin, plot_vmax, 20)

    ax.contour(
        y_vals,
        t_delay_days,
        log_mismatch,
        levels=levels,
        colors="white",
        linewidths=0.35,
        alpha=0.28,
    )

    # Identifiability boundary: mismatch = 1 / rho**2.
    cs = ax.contour(
        y_vals,
        t_delay_days,
        mismatch_grid,
        levels=[threshold],
        colors="white",
        linewidths=2.0,
        linestyles="-",
    )

    mantissa, exponent = f"{threshold:.2e}".split("e")
    exponent = int(exponent)

    ax.clabel(
        cs,
        fmt={threshold: rf"$\rho^{{-2}}={float(mantissa):.2f}\times10^{{{exponent}}}$"},
        colors="white",
        fontsize=20,
        inline=True,
    )

    ax.set_xlabel(r"$y$", fontsize=32)
    ax.set_ylabel(r"$\Delta t$ [days]", fontsize=32)

    ax.set_xlim(y_edges[0], y_edges[-1])
    ax.set_ylim(t_edges[0], t_edges[-1])

    ax.grid(
        True,
        which="major",
        color="white",
        linestyle=":",
        linewidth=0.8,
        alpha=0.75,
    )

    ax.minorticks_on()
    ax.tick_params(which="major", length=7, width=1.2, top=True, right=True)
    ax.tick_params(which="minor", length=3.5, width=0.9, top=True, right=True)

    fig.tight_layout()

    finish(fig, out, name, pad=0.08)


@rc_context()
def delay(out, Delta_t_list, mismatch_vals, threshold, duration_days, **meta):
    # Use the computed duration, including the reference 169.06-day window.
    from matplotlib.ticker import LogLocator, NullFormatter

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.labelsize": 28,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "axes.linewidth": 1.4,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 8,
            "ytick.major.size": 8,
            "xtick.minor.size": 4,
            "ytick.minor.size": 4,
            "xtick.major.width": 1.3,
            "ytick.major.width": 1.3,
            "xtick.minor.width": 1.0,
            "ytick.minor.width": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    # =========================

    # =========================
    ax.plot(
        Delta_t_list,
        mismatch_vals,
        color="#1f77b4",
        lw=3.0,
        label=r"$\varepsilon(\Delta t)$",
        zorder=3,
    )

    # =========================

    # =========================
    threshold_exp = int(np.floor(np.log10(threshold)))
    threshold_coeff = threshold / 10**threshold_exp

    threshold_label = (
        rf"$\varepsilon_{{\rm thr}}="
        rf"{threshold_coeff:.2f}\times10^{{{threshold_exp}}}$"
    )

    ax.axhline(
        threshold, color="crimson", ls="-.", lw=2.4, label=threshold_label, zorder=2
    )

    # =========================

    # =========================
    mismatch_vals_arr = np.array(mismatch_vals)

    ax.fill_between(
        Delta_t_list,
        threshold,
        mismatch_vals_arr,
        where=mismatch_vals_arr >= threshold,
        color="#1f77b4",
        alpha=0.08,
        zorder=1,
    )

    # =========================

    # =========================
    sec_hour = 3600
    sec_day = 86400
    sec_week = 7 * sec_day
    sec_month = 30 * sec_day
    sec_year = 365 * sec_day
    sec_t = round(float(duration_days), 2) * sec_day

    markers = [
        (sec_hour, r"$1\,{\rm hour}$"),
        (sec_day, r"$1\,{\rm day}$"),
        (sec_week, r"$1\,{\rm week}$"),
        (sec_month, r"$1\,{\rm month}$"),
        (sec_t, r"${\rm duration}$"),
        (sec_year, r"$1\,{\rm year}$"),
    ]

    for val, ref_label in markers:
        ax.axvline(val, color="0.35", ls="--", lw=1.4, alpha=0.65, zorder=0)

        ax.text(
            val,
            0.96,
            ref_label,
            rotation=90,
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="top",
            fontsize=18,
            color="0.15",
        )

    # =========================

    # =========================
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlim(1e1, 1e8)
    ax.set_ylim(1e-16, 3e0)

    ax.set_xlabel(r"$\Delta t\ {\rm [s]}$", labelpad=8)
    ax.set_ylabel(r"$\mathrm{Mismatch}\ \varepsilon$", labelpad=8)

    # =========================

    # =========================
    ax.xaxis.set_major_locator(LogLocator(base=10))

    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))

    ax.yaxis.set_major_locator(plt.FixedLocator([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e0]))

    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    # =========================

    # =========================
    ax.legend(frameon=False, loc="lower left", fontsize=20, handlelength=2.4)

    ax.grid(False)

    fig.tight_layout()
    finish(fig, out, "Fig3")


@rc_context()
def corner(out, result_file=None, raw_labels=False):
    # Original Appendix A corner layout, with the optional key-based label convention.
    import pandas as pd
    from scipy.stats import gaussian_kde
    from matplotlib.ticker import MaxNLocator, AutoMinorLocator

    DAY_PLOT = DAY
    result, posterior = load_draws(result_file)
    params = result["search_parameter_keys"]
    samples = posterior[params].to_numpy(dtype=float).copy()
    if "Delta_t_lens" in params:
        samples[:, params.index("Delta_t_lens")] /= DAY_PLOT
    if "luminosity_distance" in params:
        samples[:, params.index("luminosity_distance")] = np.log10(
            samples[:, params.index("luminosity_distance")]
        )

    label_map = {
        "chirp_mass": r"$\mathcal{M}_c\,[M_\odot]$",
        "mass_ratio": r"$q$",
        "spin_1z": r"$\chi_{1z}$",
        "spin_2z": r"$\chi_{2z}$",
        "coalescence_time": r"$t_c$",
        "coalescence_phase": r"$\phi_c$",
        "luminosity_distance": r"$\log_{10}(D_L/\mathrm{Mpc})$",
        "inclination": r"$\iota$",
        "longitude": r"$\lambda$",
        "latitude": r"$\beta$",
        "psi": r"$\psi$",
        "mu_plus": r"$\mu_-$",
        "mu_minus": r"$\mu_+$",
        "Delta_t_lens": r"$\Delta t_{\rm lens}\,[\mathrm{days}]$",
    }
    # Preserve column order, values and injections. Only the two displayed signs change.
    if raw_labels:
        label_map.update(mu_plus=r"$\mu_+$", mu_minus=r"$\mu_-$")
    labels = [label_map.get(p, p) for p in params]

    truths = []
    injection = result.get("injection_parameters", {})
    for p in params:
        val = injection.get(p, None)
        if val is not None and p == "Delta_t_lens":
            val = val / DAY_PLOT
        if val is not None and p == "luminosity_distance":
            val = np.log10(val)
        truths.append(val)
    if all(v is None for v in truths):
        truths = None

    print("Plotting parameters:", params)
    print("Number of posterior samples:", len(samples))

    # Limit the cost of KDE without thinning the sample used for quantiles.
    rng = np.random.default_rng(20260604)
    max_plot_samples = 4500
    if len(samples) > max_plot_samples:
        idx = rng.choice(len(samples), size=max_plot_samples, replace=False)
        plot_samples = samples[idx]
    else:
        plot_samples = samples

    # ===================== style =====================
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.labelsize": 15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    blue = "#1F77B4"
    blue_dark = "#0B4F8A"
    blue_mid = "#4EA3D8"
    blue_light = "#D8ECFA"
    truth_color = "#D95F02"

    ndim = len(params)
    fig, axes = plt.subplots(ndim, ndim, figsize=(1.9 * ndim, 1.9 * ndim))

    # robust limits
    limits = []
    for k in range(ndim):
        x = plot_samples[:, k]
        lo, hi = np.nanpercentile(x, [0.5, 99.5])
        pad = 0.08 * (hi - lo) if hi > lo else 1.0
        limits.append((lo - pad, hi + pad))

    def kde_1d(x, xmin, xmax, n=240):
        grid = np.linspace(xmin, xmax, n)
        try:
            kde = gaussian_kde(x)
            dens = kde(grid)
        except Exception:
            hist, edges = np.histogram(x, bins=60, range=(xmin, xmax), density=True)
            grid = 0.5 * (edges[1:] + edges[:-1])
            dens = hist
        return grid, dens

    def kde_2d(x, y, xlim, ylim, n=72):
        xx = np.linspace(xlim[0], xlim[1], n)
        yy = np.linspace(ylim[0], ylim[1], n)
        X, Y = np.meshgrid(xx, yy)
        values = np.vstack([x, y])
        try:
            kde = gaussian_kde(values)
            Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        except Exception:
            Z, xe, ye = np.histogram2d(x, y, bins=n, range=[xlim, ylim], density=True)
            X, Y = np.meshgrid(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]))
            Z = Z.T
        return X, Y, Z

    def contour_levels_from_density(Z, probs=(0.997, 0.954, 0.683)):
        z = np.asarray(Z, dtype=float)
        z = z[np.isfinite(z)]
        if z.size == 0 or np.nanmax(z) <= 0:
            return []
        zsort = np.sort(z.ravel())[::-1]
        cdf = np.cumsum(zsort)
        cdf /= cdf[-1]
        levels = []
        for p in probs:
            idx = np.searchsorted(cdf, p)
            idx = min(idx, len(zsort) - 1)
            levels.append(zsort[idx])
        levels = np.unique(np.sort(levels))
        return levels

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]

            if i < j:
                ax.axis("off")
                continue

            ax.set_xlim(*limits[j])
            if i > j:
                ax.set_ylim(*limits[i])

            for spine in ax.spines.values():
                spine.set_linewidth(0.85)
                spine.set_color("0.45")

            ax.tick_params(
                which="major", length=4.5, width=0.85, pad=2, top=True, right=True
            )
            ax.tick_params(which="minor", length=2.2, width=0.65, top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))

            if i == j:
                x = plot_samples[:, j]
                grid, dens = kde_1d(x, *limits[j])
                if np.nanmax(dens) > 0:
                    dens = dens / np.nanmax(dens)
                ax.fill_between(grid, 0, dens, color=blue_mid, alpha=0.38, lw=0)
                ax.plot(grid, dens, color=blue_dark, lw=1.45)
                if truths is not None and truths[j] is not None:
                    ax.axvline(truths[j], color=truth_color, lw=1.55, alpha=0.98)
                ax.set_ylim(0, 1.08)
                ax.set_yticks([])
            else:
                x = plot_samples[:, j]
                y = plot_samples[:, i]
                X, Y, Z = kde_2d(x, y, limits[j], limits[i])
                if np.nanmax(Z) > 0:
                    Znorm = Z / np.nanmax(Z)
                    ax.contourf(
                        X,
                        Y,
                        Znorm,
                        levels=[0.02, 0.18, 0.40, 0.68, 1.01],
                        colors=["#F7FBFF", blue_light, "#A9D4EF", blue_mid],
                        alpha=0.95,
                        antialiased=True,
                    )
                    levs = contour_levels_from_density(Znorm)
                    if len(levs) >= 2:
                        ax.contour(
                            X,
                            Y,
                            Znorm,
                            levels=levs,
                            colors=blue_dark,
                            linewidths=1.05,
                            alpha=0.9,
                        )
                ax.scatter(
                    x[::8], y[::8], s=1.2, color=blue, alpha=0.035, rasterized=True
                )
                if truths is not None:
                    if truths[j] is not None:
                        ax.axvline(truths[j], color=truth_color, lw=1.35, alpha=0.98)
                    if truths[i] is not None:
                        ax.axhline(truths[i], color=truth_color, lw=1.35, alpha=0.98)

            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=14, labelpad=8)
                ax.tick_params(axis="x", labelrotation=25)

            if j > 0:
                ax.set_yticklabels([])
            elif i > 0:
                ax.set_ylabel(labels[i], fontsize=14, labelpad=8)

    fig.subplots_adjust(
        left=0.07, right=0.985, bottom=0.07, top=0.985, wspace=0.03, hspace=0.03
    )

    name = "FigA1_raw_labels" if raw_labels else "FigA1"
    stats = pd.DataFrame(
        np.percentile(samples, [16, 50, 84], axis=0),
        columns=params,
        index=["q16", "q50", "q84"],
    )
    stats.rename(
        columns={"luminosity_distance": "log10_DL_Mpc", "Delta_t_lens": "delay_days"},
        inplace=True,
    )
    stats.to_csv(out / (name + "_quantiles.csv"), index_label="quantile")
    finish(fig, out, name, pad=0.06)
