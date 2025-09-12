# plotting_utils.py
# -----------------
# Minimal, de-duplicated plotting helpers for comparing DO vs MC (Y0, Z0),
# including 1D lines, 2D surfaces, error surfaces, 1D slices of higher-D sweeps,
# and side-by-side 2D surfaces from a 3D grid with one parameter fixed.

from itertools import product
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter


# ----------------------------- #
# Helpers (single source of truth)
# ----------------------------- #

def _to_np(x):
    """Torch -> NumPy (safe), array-like passthrough otherwise."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)

def _nearest_index(grid_1d, value):
    """Index of grid point closest to value (float)."""
    g = np.asarray(grid_1d, dtype=float)
    return int(np.argmin(np.abs(g - float(value))))

def _ensure_dir(path):
    """mkdir -p."""
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)

def _sanitize_title(s):  # human title
    return str(s).replace("_", " ")

def _sanitize_name(s):   # filename-safe
    return str(s).replace(" ", "_")

def _format_axes_3d(ax, X, Y, title, xlab, ylab, zlab="",
                    view_elev=None, view_azim=None):
    """Common 3D axis formatting + optional view angles."""
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    if zlab:
        ax.set_zlabel(zlab)

    # 5 ticks per axis (robust for uneven grids)
    ax.set_xticks(np.linspace(np.min(X), np.max(X), 5))
    ax.set_yticks(np.linspace(np.min(Y), np.max(Y), 5))
    z0, z1 = ax.get_zlim()
    ax.set_zticks(np.linspace(z0, z1, 5))

    # compact numeric formatting
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.zaxis.set_major_formatter(FormatStrFormatter('%.3f'))

    # camera
    if (view_elev is not None) or (view_azim is not None):
        ax.view_init(elev=(view_elev if view_elev is not None else ax.elev),
                     azim=(view_azim if view_azim is not None else ax.azim))
    if title:
        ax.set_title(title)


# ----------------------------- #
# 1) Baseline vs DO: 1-D (Y0, Z0)
# ----------------------------- #

def plot_against_baseline_1d_options(
    Y0_MC, Y0_NN, Z0_MC, Z0_NN, param, option_name,
    together=True, save=False, folder="plots"
):
    """
    Plot DO vs MC for 1D parameter sweeps (Y0 and Z0).

    Args:
        Y0_MC, Y0_NN, Z0_MC, Z0_NN: (N,)
        param: dict with one key -> 1D grid of length N
        option_name: str (used in titles/filenames)
        together: twin y-axes if True; otherwise separate panels
        save: save PNG (no titles in panels), else show
        folder: output folder
    """
    pname = next(iter(param.keys()))
    x    = _to_np(param[pname])
    y_nn = _to_np(Y0_NN); y_mc = _to_np(Y0_MC)
    z_nn = _to_np(Z0_NN); z_mc = _to_np(Z0_MC)

    opt_title = _sanitize_title(option_name)
    file_title = _sanitize_name(option_name)

    if together:
        fig, axY = plt.subplots(figsize=(7, 4))
        axZ = axY.twinx()

        # Y (left)
        axY.plot(x, y_nn, label="DO (Y₀)", linewidth=2, color="tab:blue")
        axY.scatter(x, y_mc, label="MC (Y₀)", s=40, marker="o", color="tab:blue")
        axY.set_xlabel(pname); axY.set_ylabel("Y₀", color="tab:blue")
        axY.tick_params(axis="y", labelcolor="tab:blue")
        axY.grid(True, linestyle=":", alpha=0.7)

        # Z (right)
        axZ.plot(x, z_nn, label="DO (Z₀)", linewidth=2, color="tab:orange")
        axZ.scatter(x, z_mc, label="MC (Z₀)", s=40, marker="^", color="tab:orange")
        axZ.set_ylabel("Z₀", color="tab:orange")
        axZ.tick_params(axis="y", labelcolor="tab:orange")

        if not save:
            fig.suptitle(f"{opt_title}: Y₀ and Z₀", fontsize=12, fontweight="bold")

        # unified legend
        h1, l1 = axY.get_legend_handles_labels()
        h2, l2 = axZ.get_legend_handles_labels()
        axY.legend(h1 + h2, l1 + l2, loc="upper center",
                   bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, frameon=False)

    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3))

        axes[0].plot(x, y_nn, linewidth=2, color="tab:blue", label="DO (Y₀)")
        axes[0].scatter(x, y_mc, s=40, marker="o", color="tab:blue", label="MC (Y₀)")
        if not save: axes[0].set_title(f"{opt_title}: Y₀")
        axes[0].set_xlabel(pname); axes[0].set_ylabel("Y₀")
        axes[0].grid(True, linestyle=":", alpha=0.7); axes[0].legend(fontsize=9)

        axes[1].plot(x, z_nn, linewidth=2, color="tab:orange", label="DO (Z₀)")
        axes[1].scatter(x, z_mc, s=40, marker="^", color="tab:orange", label="MC (Z₀)")
        if not save: axes[1].set_title(f"{opt_title}: Z₀")
        axes[1].set_xlabel(pname); axes[1].set_ylabel("Z₀")
        axes[1].grid(True, linestyle=":", alpha=0.7); axes[1].legend(fontsize=9)

    plt.tight_layout()

    if save:
        _ensure_dir(folder)
        path = os.path.join(folder, f"{file_title}.png")
        plt.savefig(path, dpi=350, bbox_inches="tight"); plt.close(fig)
        print(f"Saved plot to {path}")
    else:
        plt.show()


# ----------------------------- #
# 2) Baseline vs DO: 2-D surfaces
# ----------------------------- #

def plot_against_baseline_2d_options(
    MC, NN, param, option_name, variable,
    view_elev=None, view_azim=None,
    save=False, folder="plots", show_colorbar=True
):
    """
    Compare DO vs MC as 3D surfaces over two parameters.

    Args:
        MC, NN: shape (len(y), len(x))
        param: dict with exactly 2 keys -> 1D grids (x, y)
        variable: label for z-axis/title (e.g. 'Y' or 'Z')
    """
    names = list(param.keys())
    if len(names) != 2:
        raise ValueError("param must have exactly 2 parameters.")

    x, y = np.asarray(param[names[0]]), np.asarray(param[names[1]])
    X, Y = np.meshgrid(x, y)
    NN = _to_np(NN); MC = _to_np(MC)

    opt_title = _sanitize_title(option_name)
    file_title = _sanitize_name(option_name)

    if save:
        _ensure_dir(folder)

        # DO
        fig_do = plt.figure(figsize=(5.2, 4.4))
        ax_do = fig_do.add_subplot(111, projection="3d")
        s_do = ax_do.plot_surface(X, Y, NN, cmap="viridis")
        if show_colorbar:
            fig_do.colorbar(s_do, ax=ax_do, shrink=0.7, aspect=12, pad=0.12)
        _format_axes_3d(ax_do, X, Y, title="", xlab=names[0], ylab=names[1], zlab="")
        path_do = os.path.join(folder, f"{file_title}_{variable}_DO.png")
        plt.savefig(path_do, dpi=300, bbox_inches="tight"); plt.close(fig_do)
        print(f"Saved {path_do}")

        # MC
        fig_mc = plt.figure(figsize=(5.2, 4.4))
        ax_mc = fig_mc.add_subplot(111, projection="3d")
        s_mc = ax_mc.plot_surface(X, Y, MC, cmap="viridis")
        if show_colorbar:
            fig_mc.colorbar(s_mc, ax=ax_mc, shrink=0.7, aspect=12, pad=0.12)
        _format_axes_3d(ax_mc, X, Y, title="", xlab=names[0], ylab=names[1], zlab="")
        path_mc = os.path.join(folder, f"{file_title}_{variable}_MC.png")
        plt.savefig(path_mc, dpi=300, bbox_inches="tight"); plt.close(fig_mc)
        print(f"Saved {path_mc}")

    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5),
                                 subplot_kw={"projection": "3d"},
                                 constrained_layout=True)

        s1 = axes[0].plot_surface(X, Y, NN, cmap="viridis")
        if show_colorbar:
            fig.colorbar(s1, ax=axes[0], shrink=0.6, aspect=12, pad=0.1)
        axes[0].set_title(f"{opt_title}: DO for {variable}₀")
        _format_axes_3d(axes[0], X, Y, "", names[0], names[1], zlab="")

        s2 = axes[1].plot_surface(X, Y, MC, cmap="viridis")
        if show_colorbar:
            fig.colorbar(s2, ax=axes[1], shrink=0.6, aspect=12, pad=0.15)
        axes[1].set_title(f"{opt_title}: MC for {variable}₀")
        _format_axes_3d(axes[1], X, Y, "", names[0], names[1], zlab="")
        plt.show()


def plot_error_2d_options(
    MC_Y, NN_Y, MC_Z, NN_Z, param, option_name,
    error_type="abs", view_elev=None, view_azim=None,
    save=False, folder="plots", show_colorbar=True, scale_error=1e-4
):
    """
    Plot error surfaces (|DO - MC| or scaled by 1+|MC|) for Y and Z.

    scale_error: divide plotted surface by this factor (z-label indicates ×scale)
    """
    names = list(param.keys())
    if len(names) != 2:
        raise ValueError("param must have exactly 2 parameters.")

    x, y = np.asarray(param[names[0]]), np.asarray(param[names[1]])
    X, Y = np.meshgrid(x, y)

    NY, MY = _to_np(NN_Y), _to_np(MC_Y)
    NZ, MZ = _to_np(NN_Z), _to_np(MC_Z)

    if error_type == "abs":
        ErrY = np.abs(NY - MY)
        ErrZ = np.abs(NZ - MZ)
        title_err = "Absolute Error"
    elif error_type == "scaled":
        ErrY = np.abs(NY - MY) / (1.0 + np.abs(MY))
        ErrZ = np.abs(NZ - MZ) / (1.0 + np.abs(MZ))
        title_err = "Scaled Relative Error"
    else:
        raise ValueError("error_type must be 'abs' or 'scaled'.")

    PlotY, PlotZ = ErrY / scale_error, ErrZ / scale_error  # show with scale

    opt_title = _sanitize_title(option_name)
    file_title = _sanitize_name(option_name)

    def _setup_axis(ax, X, Y, Zplot):
        surf = ax.plot_surface(X, Y, Zplot, cmap="Reds")
        if show_colorbar:
            cbar = plt.colorbar(surf, ax=ax, shrink=0.7, aspect=12, pad=0.12)
            fmt = ScalarFormatter(useMathText=True); fmt.set_powerlimits((-3, 3))
            cbar.formatter = fmt; cbar.update_ticks()
        zfmt = ScalarFormatter(useMathText=True); zfmt.set_powerlimits((-3, 3))
        ax.zaxis.set_major_formatter(zfmt)
        _format_axes_3d(ax, X, Y, "", names[0], names[1], zlab="")

    if save:
        _ensure_dir(folder)
        # Y
        figY = plt.figure(figsize=(5.2, 4.4)); axY = figY.add_subplot(111, projection="3d")
        _setup_axis(axY, X, Y, PlotY)
        pY = os.path.join(folder, f"{file_title}_Y_error.png")
        plt.savefig(pY, dpi=300, bbox_inches="tight"); plt.close(figY)
        print(f"Saved {pY}")
        # Z
        figZ = plt.figure(figsize=(5.2, 4.4)); axZ = figZ.add_subplot(111, projection="3d")
        _setup_axis(axZ, X, Y, PlotZ)
        pZ = os.path.join(folder, f"{file_title}_Z_error.png")
        plt.savefig(pZ, dpi=300, bbox_inches="tight"); plt.close(figZ)
        print(f"Saved {pZ}")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                                 subplot_kw={"projection": "3d"},
                                 constrained_layout=True)
        axes[0].set_title(f"{opt_title}: {title_err} for Y₀ (×{scale_error:.0e})")
        _setup_axis(axes[0], X, Y, PlotY)
        axes[1].set_title(f"{opt_title}: {title_err} for Z₀ (×{scale_error:.0e})")
        _setup_axis(axes[1], X, Y, PlotZ)
        plt.show()


# ---------------------------------------------------- #
# 3) Unified 1-D slices for 2-D and 3-D parameter sweeps
# ---------------------------------------------------- #

def plot_against_baseline_1d_slices(
    MC_Y, NN_Y, MC_Z, NN_Z,          # data
    param_dict,                       # ordered dict-like with 2 or 3 keys
    option_name,
    # 2D mode
    axis=None, levels_Y=None, levels_Z=None,
    # 3D mode
    vary=None, fixed_Y=None, fixed_Z=None,
    # style
    cmap_Y="tab10", cmap_Z="Set2", figsize=(8, 5),
    # saving
    save=False, folder=None, verbose=True,
):
    """
    2D case:
      - axis in {'x','y'} = which parameter is on x-axis; the other is fixed.
      - levels_Y / levels_Z = integer indices along the fixed axis (empty -> skip that side).

    3D case:
      - vary = parameter name used on x-axis.
      - fixed_Y / fixed_Z = dict {param_name: list of indices or coordinate values}.
        Values interpreted as indices if integer, otherwise nearest grid points.
        You can choose different slice-sets for Y and Z.
    """
    names = list(param_dict.keys())
    grids = [np.asarray(param_dict[n]) for n in names]
    opt_title = _sanitize_title(option_name)

    arr_NY = _to_np(NN_Y) if NN_Y is not None else None
    arr_MY = _to_np(MC_Y) if MC_Y is not None else None
    arr_NZ = _to_np(NN_Z) if NN_Z is not None else None
    arr_MZ = _to_np(MC_Z) if MC_Z is not None else None

    # figure set-up (always twin -> layout stable)
    fig, axY = plt.subplots(figsize=figsize)
    axZ = axY.twinx()

    # colors
    levels_Y = [] if levels_Y is None else list(levels_Y)
    levels_Z = [] if levels_Z is None else list(levels_Z)
    fixed_Y = {} if fixed_Y is None else dict(fixed_Y)
    fixed_Z = {} if fixed_Z is None else dict(fixed_Z)

    # convenience
    def _fmt_slice_list(seq):
        if seq is None or len(seq) == 0:
            return "none"
        return "-".join(str(int(i)) for i in np.atleast_1d(seq).ravel())

    # ---------------- 2-D MODE ----------------
    if len(names) == 2:
        if axis not in ("x", "y"):
            raise ValueError("For 2-D, set axis='x' or 'y'.")
        x_name, y_name = names[0], names[1]
        x_grid, y_grid = grids[0], grids[1]

        def _check_levels(levels, L, axis_name):
            for i in levels:
                if not (0 <= int(i) < L):
                    raise IndexError(f"levels index {i} out of range for axis '{axis_name}' of length {L}.")

        if axis == "y":
            xv = x_grid
            _check_levels(levels_Y, len(y_grid), y_name)
            _check_levels(levels_Z, len(y_grid), y_name)

            # Y slices (vary x; fix y=j)
            cmapY = plt.colormaps[cmap_Y].resampled(max(1, len(levels_Y) or 1))
            for c, j in enumerate(levels_Y):
                col = cmapY(c)
                y_DO = arr_NY[:, j] if arr_NY is not None else None
                y_MC = arr_MY[:, j] if arr_MY is not None else None
                if y_DO is not None: axY.plot(xv, y_DO, color=col, linewidth=2,
                                              label=f"DO Y @ {y_name}={y_grid[j]:.3f}")
                if y_MC is not None: axY.scatter(xv, y_MC, color=col, s=35, marker="o",
                                                 label=f"MC Y @ {y_name}={y_grid[j]:.3f}")

            # Z slices
            cmapZ = plt.colormaps[cmap_Z].resampled(max(1, len(levels_Z) or 1))
            for c, j in enumerate(levels_Z):
                col = cmapZ(c)
                z_DO = arr_NZ[:, j] if arr_NZ is not None else None
                z_MC = arr_MZ[:, j] if arr_MZ is not None else None
                if z_DO is not None: axZ.plot(xv, z_DO, color=col, linewidth=2,
                                              label=f"DO Z @ {y_name}={y_grid[j]:.3f}")
                if z_MC is not None: axZ.scatter(xv, z_MC, color=col, s=35, marker="^",
                                                 label=f"MC Z @ {y_name}={y_grid[j]:.3f}")

            axY.set_xlabel(x_name)
            file_info = f"2D_axis-y_{y_name}Y[{_fmt_slice_list(levels_Y)}]_{y_name}Z[{_fmt_slice_list(levels_Z)}]"

        else:  # axis == "x"
            xv = y_grid
            _check_levels(levels_Y, len(x_grid), x_name)
            _check_levels(levels_Z, len(x_grid), x_name)

            cmapY = plt.colormaps[cmap_Y].resampled(max(1, len(levels_Y) or 1))
            for c, i in enumerate(levels_Y):
                col = cmapY(c)
                y_DO = arr_NY[i, :] if arr_NY is not None else None
                y_MC = arr_MY[i, :] if arr_MY is not None else None
                if y_DO is not None: axY.plot(xv, y_DO, color=col, linewidth=2,
                                              label=f"DO Y @ {x_name}={x_grid[i]:.3f}")
                if y_MC is not None: axY.scatter(xv, y_MC, color=col, s=35, marker="o",
                                                 label=f"MC Y @ {x_name}={x_grid[i]:.3f}")

            cmapZ = plt.colormaps[cmap_Z].resampled(max(1, len(levels_Z) or 1))
            for c, i in enumerate(levels_Z):
                col = cmapZ(c)
                z_DO = arr_NZ[i, :] if arr_NZ is not None else None
                z_MC = arr_MZ[i, :] if arr_MZ is not None else None
                if z_DO is not None: axZ.plot(xv, z_DO, color=col, linewidth=2,
                                              label=f"DO Z @ {x_name}={x_grid[i]:.3f}")
                if z_MC is not None: axZ.scatter(xv, z_MC, color=col, s=35, marker="^",
                                                 label=f"MC Z @ {x_name}={x_grid[i]:.3f}")

            axY.set_xlabel(y_name)
            file_info = f"2D_axis-x_{x_name}Y[{_fmt_slice_list(levels_Y)}]_{x_name}Z[{_fmt_slice_list(levels_Z)}]"

        # cosmetics
        axY.set_ylabel("Y₀", color="tab:blue")
        axZ.set_ylabel("Z₀", color="tab:orange")
        axY.tick_params(axis="y", labelcolor="tab:blue")
        axZ.tick_params(axis="y", labelcolor="tab:orange")
        axY.grid(True, linestyle=":", alpha=0.7)
        axY.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axY.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axZ.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

    # ---------------- 3-D MODE ----------------
    elif len(names) == 3:
        if vary not in names:
            raise ValueError(f"For 3-D, 'vary' must be one of {names}.")
        idx_of = {n: i for i, n in enumerate(names)}
        vary_idx = idx_of[vary]
        vary_grid = grids[vary_idx]

        f1, f2 = [n for n in names if n != vary]
        f1_grid, f2_grid = grids[idx_of[f1]], grids[idx_of[f2]]

        def _to_indices(which, spec):
            if spec is None:
                return []
            arr = np.atleast_1d(spec)
            if np.issubdtype(arr.dtype, np.integer):
                return [int(i) for i in arr]
            # treat as coordinate values -> nearest indices
            return [_nearest_index(grids[idx_of[which]], v) for v in arr.astype(float)]

        idxsY_f1 = _to_indices(f1, fixed_Y.get(f1)) if fixed_Y else []
        idxsY_f2 = _to_indices(f2, fixed_Y.get(f2)) if fixed_Y else []
        idxsZ_f1 = _to_indices(f1, fixed_Z.get(f1)) if fixed_Z else []
        idxsZ_f2 = _to_indices(f2, fixed_Z.get(f2)) if fixed_Z else []

        # Y slices
        cmapY = plt.colormaps[cmap_Y].resampled(max(1, len(idxsY_f1) * len(idxsY_f2) or 1))
        ci = 0
        for i, j in product(idxsY_f1, idxsY_f2):
            col = cmapY(ci); ci += 1
            if vary_idx == 0:
                y_DO = arr_NY[:, i, j] if arr_NY is not None else None
                y_MC = arr_MY[:, i, j] if arr_MY is not None else None
            elif vary_idx == 1:
                y_DO = arr_NY[i, :, j] if arr_NY is not None else None
                y_MC = arr_MY[i, :, j] if arr_MY is not None else None
            else:
                y_DO = arr_NY[i, j, :] if arr_NY is not None else None
                y_MC = arr_MY[i, j, :] if arr_MY is not None else None
            lbl = f"@ {f1}={f1_grid[i]:.3f}, {f2}={f2_grid[j]:.3f}"
            if y_DO is not None: axY.plot(vary_grid, y_DO, color=col, linewidth=2, label=f"DO Y {lbl}")
            if y_MC is not None: axY.scatter(vary_grid, y_MC, color=col, s=35, marker="o", label=f"MC Y {lbl}")

        # Z slices
        cmapZ = plt.colormaps[cmap_Z].resampled(max(1, len(idxsZ_f1) * len(idxsZ_f2) or 1))
        ci = 0
        for i, j in product(idxsZ_f1, idxsZ_f2):
            col = cmapZ(ci); ci += 1
            if vary_idx == 0:
                z_DO = arr_NZ[:, i, j] if arr_NZ is not None else None
                z_MC = arr_MZ[:, i, j] if arr_MZ is not None else None
            elif vary_idx == 1:
                z_DO = arr_NZ[i, :, j] if arr_NZ is not None else None
                z_MC = arr_MZ[i, :, j] if arr_MZ is not None else None
            else:
                z_DO = arr_NZ[i, j, :] if arr_NZ is not None else None
                z_MC = arr_MZ[i, j, :] if arr_MZ is not None else None
            lbl = f"@ {f1}={f1_grid[i]:.3f}, {f2}={f2_grid[j]:.3f}"
            if z_DO is not None: axZ.plot(vary_grid, z_DO, color=col, linewidth=2, label=f"DO Z {lbl}")
            if z_MC is not None: axZ.scatter(vary_grid, z_MC, color=col, s=35, marker="^", label=f"MC Z {lbl}")

        axY.set_xlabel(vary)
        axY.set_ylabel("Y₀", color="tab:blue")
        axZ.set_ylabel("Z₀", color="tab:orange")
        axY.tick_params(axis="y", labelcolor="tab:blue")
        axZ.tick_params(axis="y", labelcolor="tab:orange")
        axY.grid(True, linestyle=":", alpha=0.7)
        axY.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axY.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axZ.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

        def _fmt_fixed(fd):
            if not fd:
                return "none"
            parts = []
            for nm, grid in ((f1, f1_grid), (f2, f2_grid)):
                spec = fd.get(nm, [])
                arr = np.atleast_1d(spec)
                if arr.size == 0:
                    parts.append(f"{nm}[none]")
                elif np.issubdtype(arr.dtype, np.integer):
                    parts.append(f"{nm}[" + "-".join(str(int(i)) for i in arr) + "]")
                else:
                    parts.append(f"{nm}[" + "-".join(f"{float(v):.3f}" for v in arr) + "]")
            return "_".join(parts)

        file_info = f"3D_vary-{vary}_fixedY_{_fmt_fixed(fixed_Y)}_fixedZ_{_fmt_fixed(fixed_Z)}"
    else:
        raise ValueError("param_dict must have 2 (2-D) or 3 (3-D) parameters.")

    # title + legend + save/show
    if not save:
        fig.suptitle(f"{opt_title}: Y₀ and Z₀ slices", fontsize=12, fontweight="bold")
    hY, lY = axY.get_legend_handles_labels()
    hZ, lZ = axZ.get_legend_handles_labels()
    if hY or hZ:
        axY.legend(hY + hZ, lY + lZ, loc="upper center",
                   bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, frameon=False)
    plt.tight_layout()

    if save:
        folder = folder or "."
        _ensure_dir(folder)
        base = _sanitize_name(opt_title)
        fname = f"{base}_{file_info}.png"
        path = os.path.join(folder, fname)
        plt.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
        if verbose: print(f"Saved {path}")
    else:
        plt.show()


# ---------------------------------------------------- #
# 4) Side-by-side DO vs MC surfaces from 3D (fix 1 param)
# ---------------------------------------------------- #

def plot_surfaces_fix1_3d_side_by_side(
    MC, NN, param_dict, option_name, variable,
    fix_name, fix_value=None, fix_index=None,
    show_colorbar=True, view_elev=None, view_azim=None,
    save=False, folder="plots", filename_stub=None, verbose=True
):
    """
    For 3D arrays (len(p0), len(p1), len(p2)), fix 'fix_name' at a value/index
    and show DO vs MC 2D surfaces side-by-side over the remaining two params.
    """
    names = list(param_dict.keys())
    if len(names) != 3:
        raise ValueError("param_dict must have exactly 3 parameters for 3D options.")
    if fix_name not in names:
        raise ValueError(f"'fix_name' must be one of {names}")

    grids = [np.asarray(param_dict[n]) for n in names]
    arr_MC = _to_np(MC); arr_NN = _to_np(NN)

    idx_of = {n: i for i, n in enumerate(names)}
    kfix = idx_of[fix_name]
    grid_fix = grids[kfix]

    # resolve fixed location
    if fix_index is not None:
        sel_idx = int(fix_index)
        if not (0 <= sel_idx < len(grid_fix)):
            raise IndexError(f"fix_index out of bounds for '{fix_name}' (len={len(grid_fix)})")
        sel_val = float(grid_fix[sel_idx])
    elif fix_value is not None:
        sel_idx = _nearest_index(grid_fix, fix_value)
        sel_val = float(grid_fix[sel_idx])
    else:
        sel_idx = len(grid_fix) // 2
        sel_val = float(grid_fix[sel_idx])

    # remaining axes -> X, Y
    rem_names = [n for n in names if n != fix_name]
    i0, i1 = idx_of[rem_names[0]], idx_of[rem_names[1]]
    X, Y = np.meshgrid(grids[i0], grids[i1])

    # slice shape: (len(y), len(x))
    if kfix == 0:
        surf_NN = arr_NN[sel_idx, :, :]
        surf_MC = arr_MC[sel_idx, :, :]
    elif kfix == 1:
        surf_NN = arr_NN[:, sel_idx, :]
        surf_MC = arr_MC[:, sel_idx, :]
    else:
        surf_NN = arr_NN[:, :, sel_idx]
        surf_MC = arr_MC[:, :, sel_idx]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8),
                             subplot_kw={"projection": "3d"},
                             constrained_layout=True)

    opt_title = _sanitize_title(option_name)
    t_DO = f"{opt_title}: DO for {variable}\u2080 (fix {fix_name}={sel_val:.3f})"
    t_MC = f"{opt_title}: MC for {variable}\u2080 (fix {fix_name}={sel_val:.3f})"

    # DO
    s1 = axes[0].plot_surface(X, Y, surf_NN, cmap="viridis")
    if show_colorbar:
        fig.colorbar(s1, ax=axes[0], shrink=0.65, aspect=12, pad=0.08)
    _format_axes_3d(axes[0], X, Y, ("" if save else t_DO),
                    rem_names[0], rem_names[1], zlab=f"{variable}\u2080",
                    view_elev=view_elev, view_azim=view_azim)

    # MC
    s2 = axes[1].plot_surface(X, Y, surf_MC, cmap="viridis")
    if show_colorbar:
        fig.colorbar(s2, ax=axes[1], shrink=0.65, aspect=12, pad=0.08)
    _format_axes_3d(axes[1], X, Y, ("" if save else t_MC),
                    rem_names[0], rem_names[1], zlab=f"{variable}\u2080",
                    view_elev=view_elev, view_azim=view_azim)

    if save:
        _ensure_dir(folder)
        stub = filename_stub or f"{_sanitize_name(option_name)}_fix-{fix_name}={sel_val:.3f}_{variable}"
        path = os.path.join(folder, f"{stub}_DO_vs_MC.png")
        plt.savefig(path, bbox_inches="tight", dpi=200); plt.close(fig)
        if verbose: print(f"Saved: {path}")
    else:
        plt.show()

    return {"fix_name": fix_name, "fix_index": sel_idx, "fix_value": sel_val}
