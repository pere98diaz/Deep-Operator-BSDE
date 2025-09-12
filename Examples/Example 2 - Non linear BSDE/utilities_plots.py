from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
import matplotlib.pyplot as plt
import numpy as np
import os

# ----------------------------- #
# Helpers
# ----------------------------- #

def _to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)

def _format_axes_3d(ax, X, Y, title, xlab, ylab, zlab="",
                    view_elev=None, view_azim=None, z_formatter=None):
    """
    Common 3D axes formatting (ticks, labels, title, optional rotation).
    If z_formatter is provided, it is used instead of the default fixed-format.
    """
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    if zlab:
        ax.set_zlabel(zlab)

    # 5 ticks per axis
    ax.set_xticks(np.linspace(X.min(), X.max(), 5))
    ax.set_yticks(np.linspace(Y.min(), Y.max(), 5))
    ax.set_zticks(np.linspace(*ax.get_zlim(), 5))

    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    if z_formatter is None:
        ax.zaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    else:
        ax.zaxis.set_major_formatter(z_formatter)

    if view_elev is not None or view_azim is not None:
        ax.view_init(elev=view_elev if view_elev is not None else ax.elev,
                     azim=view_azim if view_azim is not None else ax.azim)

# ----------------------------- #
# Baseline vs DO: 1-D (Y0, Z0)
# ----------------------------- #

def plot_against_baseline_1d_options(
    Y0_base, Y0_NN, Z0_base, Z0_NN, param, option_name,
    together=True, save=False, folder="Plots", z_index=0
):
    """
    Plot DO approximations against baseline for 1-D sweeps (Y0 and Z0).

    Args:
        Y0_base, Y0_NN: tensors/arrays of shape (N,)
        Z0_base, Z0_NN: tensors/arrays of shape (N, d) if multi-dimensional
        param: dict with one key -> 1D array of parameter values
        option_name: str title stub
        together: bool
            - True: plot Y and Z together using twin y-axes
            - False: plot them separately in subplots
        save: bool, if True saves as PNG (no title), else shows with title
        folder: str, folder path where PNG is saved (created if missing)
        z_index: int, index of the Z component to plot (default=0)
    """
    pname = next(iter(param.keys()))
    x = _to_np(param[pname])
    y_nn = _to_np(Y0_NN)
    y_base = _to_np(Y0_base)

    # Handle multi-dimensional Z
    Z0_NN = _to_np(Z0_NN)
    Z0_base = _to_np(Z0_base)
    if Z0_NN.ndim == 2:
        z_nn = Z0_NN[:, z_index]
        z_base = Z0_base[:, z_index]
        z_label = f"Z₀[{z_index}]"
    else:
        z_nn = Z0_NN
        z_base = Z0_base
        z_label = "Z₀"

    # Titles
    option_title = option_name.replace("_", " ")
    file_title   = option_name.replace(" ", "_") + f"_Z{z_index}"

    if together:
        fig, ax1 = plt.subplots(figsize=(7, 4))

        # --- Left axis (Y) ---
        ax1.plot(x, y_nn, label="DO (Y₀)", linewidth=2, color="tab:blue")
        ax1.scatter(x, y_base, label="Baseline (Y₀)", color="tab:blue", s=40, marker="o")
        ax1.set_xlabel(pname)
        ax1.set_ylabel("Y₀", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.grid(True, linestyle=":", alpha=0.7)

        # --- Right axis (Z) ---
        ax2 = ax1.twinx()
        ax2.plot(x, z_nn, label=f"DO ({z_label})", linewidth=2, color="tab:orange")
        ax2.scatter(x, z_base, label=f"Baseline ({z_label})", color="tab:orange", s=40, marker="^")
        ax2.set_ylabel(z_label, color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        if not save:
            fig.suptitle(f"{option_title}: Y₀ and {z_label}", fontsize=12, fontweight="bold")

        # Legend
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2,
                   loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=2, fontsize=9, frameon=False)

    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3))

        # Y plot
        axes[0].plot(x, y_nn, label="DO (Y₀)", linewidth=2, color="tab:blue")
        axes[0].scatter(x, y_base, label="Baseline (Y₀)", color="tab:blue", s=40, marker="o")
        if not save:
            axes[0].set_title(f"{option_title}: Y₀")
        axes[0].set_xlabel(pname)
        axes[0].set_ylabel("Y₀")
        axes[0].grid(True, linestyle=":", alpha=0.7)
        axes[0].legend(loc="best", fontsize=9)

        # Z plot
        axes[1].plot(x, z_nn, label=f"DO ({z_label})", linewidth=2, color="tab:orange")
        axes[1].scatter(x, z_base, label=f"Baseline ({z_label})", color="tab:orange", s=40, marker="^")
        if not save:
            axes[1].set_title(f"{option_title}: {z_label}")
        axes[1].set_xlabel(pname)
        axes[1].set_ylabel(z_label)
        axes[1].grid(True, linestyle=":", alpha=0.7)
        axes[1].legend(loc="best", fontsize=9)

    plt.tight_layout()

    # Save or show
    if save:
        os.makedirs(folder, exist_ok=True)
        filepath = os.path.join(folder, f"{file_title}.png")
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot to {filepath}")
    else:
        plt.show()


def plot_against_baseline_1d_options_i(
    Y0_base, Y0_NN, Z0_base, Z0_NN, param, option_name,
    together=True, save=False, folder="Plots", z_index=0, i_val=0
):
    """
    Plot DO approximations against baseline for 1-D sweeps (Y0 and Z0),
    with an additional binary parameter i ∈ {0,1} shown in the title/filename.

    Args:
        Y0_base, Y0_NN: arrays/tensors of shape (N,)
        Z0_base, Z0_NN: arrays/tensors of shape (N,) or (N, d)
        param: dict with one key -> 1D array (continuous parameter values)
        option_name: title stub
        together: plot Y and Z on twin y-axes if True; else separate subplots
        save: if True, save PNG (no title); else show with title
        folder: output folder (created if missing)
        z_index: which Z component to plot if Z is multi-dim
        i_val: int (0 or 1), discrete setting to annotate in title/filename
    """

    # --- data prep ---
    pname = next(iter(param.keys()))
    x = _to_np(param[pname])
    y_nn = _to_np(Y0_NN)
    y_base = _to_np(Y0_base)

    Z0_NN = _to_np(Z0_NN)
    Z0_base = _to_np(Z0_base)
    if Z0_NN.ndim == 2:
        z_nn = Z0_NN[:, z_index]
        z_base = Z0_base[:, z_index]
        z_label = f"Z₀[{z_index}]"
    else:
        z_nn = Z0_NN
        z_base = Z0_base
        z_label = "Z₀"

    # --- titles / filenames ---
    option_title = option_name.replace("_", " ")
    file_title   = option_name.replace(" ", "_") + f"_i{i_val}_Z{z_index}"

    # --- plotting ---
    if together:
        fig, ax1 = plt.subplots(figsize=(7, 4))

        # Left (Y)
        ax1.plot(x, y_nn, label="DO (Y₀)", linewidth=2, color="tab:blue")
        ax1.scatter(x, y_base, label="Baseline (Y₀)", color="tab:blue", s=40, marker="o")
        ax1.set_xlabel(pname)
        ax1.set_ylabel("Y₀", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.grid(True, linestyle=":", alpha=0.7)

        # Right (Z)
        ax2 = ax1.twinx()
        ax2.plot(x, z_nn, label=f"DO ({z_label})", linewidth=2, color="tab:orange")
        ax2.scatter(x, z_base, label=f"Baseline ({z_label})", color="tab:orange", s=40, marker="^")
        ax2.set_ylabel(z_label, color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        if not save:
            fig.suptitle(f"{option_title} (i={i_val}): Y₀ and {z_label}", fontsize=12, fontweight="bold")

        # Legend outside
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2,
                   loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=2, fontsize=9, frameon=False)

    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3))

        # Y plot
        axes[0].plot(x, y_nn, label="DO (Y₀)", linewidth=2, color="tab:blue")
        axes[0].scatter(x, y_base, label="Baseline (Y₀)", color="tab:blue", s=40, marker="o")
        if not save:
            axes[0].set_title(f"{option_title} (i={i_val}): Y₀")
        axes[0].set_xlabel(pname)
        axes[0].set_ylabel("Y₀")
        axes[0].grid(True, linestyle=":", alpha=0.7)
        axes[0].legend(loc="best", fontsize=9)

        # Z plot
        axes[1].plot(x, z_nn, label=f"DO ({z_label})", linewidth=2, color="tab:orange")
        axes[1].scatter(x, z_base, label=f"Baseline ({z_label})", color="tab:orange", s=40, marker="^")
        if not save:
            axes[1].set_title(f"{option_title} (i={i_val}): {z_label}")
        axes[1].set_xlabel(pname)
        axes[1].set_ylabel(z_label)
        axes[1].grid(True, linestyle=":", alpha=0.7)
        axes[1].legend(loc="best", fontsize=9)

    plt.tight_layout()

    # --- save or show ---
    if save:
        os.makedirs(folder, exist_ok=True)
        filepath = os.path.join(folder, f"{file_title}.png")
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot to {filepath}")
    else:
        plt.show()


# ----------------------------- #
# Baseline vs DO: 2-D surfaces
# ----------------------------- #

def _pretty_param(name: str) -> str:
    """
    Return a matplotlib-friendly label for a parameter name.
    Currently only maps 'alpha' -> r'$\alpha$'.
    Everything else returned unchanged (you can expand later).
    """
    if isinstance(name, str) and name.strip().lower() == "alpha":
        return r"$\alpha$"
    return name


def plot_against_baseline_2d_options(
    base, NN, param, option_name, variable,
    view_elev=None, view_azim=None,
    save=False, folder="plots", show_colorbar=True
):
    """
    Plot DO vs baseline surfaces for 2-D sweeps (e.g., Y0 or Z0 over two parameters).

    Args:
        base, NN: arrays/tensors of shape (len(y), len(x))
        param: dict with exactly 2 keys -> 1D arrays (x, y)
        option_name: title stub
        variable: 'Y' or 'Z' (or any label)
        view_elev, view_azim: optional view angles for ax.view_init
        save: if True, saves two PNGs (DO & baseline) separately, without titles
        folder: output folder (created if needed)
        show_colorbar: if True, include colorbar with magnitudes
    """
    names_raw = list(param.keys())
    names = [ _pretty_param(n) for n in names_raw ]  # <--- pretty
    x, y = np.asarray(param[names_raw[0]]), np.asarray(param[names_raw[1]])
    X, Y = np.meshgrid(x, y)
    NN = _to_np(NN); base = _to_np(base)
    option_title = option_name.replace("_", " ")
    file_title   = option_name.replace(" ", "_")

    if save:
        os.makedirs(folder, exist_ok=True)

        # --- DO ---
        fig_do = plt.figure(figsize=(5.2, 4.4))
        ax_do = fig_do.add_subplot(111, projection="3d")
        surf_do = ax_do.plot_surface(X, Y, NN, cmap="viridis")
        if show_colorbar:
            fig_do.colorbar(surf_do, ax=ax_do, shrink=0.7, aspect=12, pad=0.12)
        _format_axes_3d(ax_do, X, Y, title="", xlab=names[0], ylab=names[1],
                        zlab=f"", view_elev=view_elev, view_azim=view_azim)
        path_do = os.path.join(folder, f"{file_title}_{variable}_DO.png")
        plt.savefig(path_do, dpi=300, bbox_inches="tight"); plt.close(fig_do)
        print(f"Saved {path_do}")

        # --- baseline ---
        fig_base = plt.figure(figsize=(5.2, 4.4))
        ax_base = fig_base.add_subplot(111, projection="3d")
        surf_base = ax_base.plot_surface(X, Y, base, cmap="viridis")
        if show_colorbar:
            fig_base.colorbar(surf_base, ax=ax_base, shrink=0.7, aspect=12, pad=0.12)
        _format_axes_3d(ax_base, X, Y, title="", xlab=names[0], ylab=names[1],
                        zlab=f"", view_elev=view_elev, view_azim=view_azim)
        path_base = os.path.join(folder, f"{file_title}_{variable}_baseline.png")
        plt.savefig(path_base, dpi=300, bbox_inches="tight"); plt.close(fig_base)
        print(f"Saved {path_base}")

    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5),
                                 subplot_kw={"projection": "3d"},
                                 constrained_layout=True)

        surf1 = axes[0].plot_surface(X, Y, NN, cmap="viridis")
        axes[0].set_title(f"{option_title}: DO for {variable}₀")
        if show_colorbar:
            fig.colorbar(surf1, ax=axes[0], shrink=0.6, aspect=12, pad=0.1)
        _format_axes_3d(axes[0], X, Y, axes[0].get_title(), names[0], names[1],
                        zlab=f"", view_elev=view_elev, view_azim=view_azim)

        surf2 = axes[1].plot_surface(X, Y, base, cmap="viridis")
        axes[1].set_title(f"{option_title}: baseline for {variable}₀")
        if show_colorbar:
            fig.colorbar(surf2, ax=axes[1], shrink=0.6, aspect=12, pad=0.15)
        _format_axes_3d(axes[1], X, Y, axes[1].get_title(), names[0], names[1],
                        zlab=f"", view_elev=view_elev, view_azim=view_azim)

        plt.show()


def plot_error_2d_options(
    base_Y, NN_Y, base_Z, NN_Z, param, option_name,
    error_type="abs", view_elev=None, view_azim=None,
    save=False, folder="plots", show_colorbar=True,
    scale_error=1e-4   # <--- scale the error before plotting
):
    """
    Plot error surfaces between NN and baseline for 2-D sweeps.
    If save=True, saves two PNGs (Y and Z errors separately), without titles.

    scale_error: the factor multiplied to the error before plotting.
                 (e.g., 1e-4 -> z shows Error / 1e-4; z-label indicates ×1e-4)
    """
    names_raw = list(param.keys())
    names = [ _pretty_param(n) for n in names_raw ]  # <--- pretty
    x, y = np.asarray(param[names_raw[0]]), np.asarray(param[names_raw[1]])
    X, Y = np.meshgrid(x, y)

    def _to_np(a):
        return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

    NN_Y, base_Y = _to_np(NN_Y), _to_np(base_Y)
    NN_Z, base_Z = _to_np(NN_Z), _to_np(base_Z)

    if error_type == "abs":
        ErrY, ErrZ = np.abs(NN_Y - base_Y), np.abs(NN_Z - base_Z)
        title_err = "Absolute Error"
    elif error_type == "scaled":
        ErrY = np.abs(NN_Y - base_Y) / (1.0 + np.abs(base_Y))
        ErrZ = np.abs(NN_Z - base_Z) / (1.0 + np.abs(base_Z))
        title_err = "Scaled Relative Error"
    else:
        raise ValueError("error_type must be 'abs' or 'scaled'")

    # Apply scaling to what we actually plot
    PlotY = ErrY / scale_error
    PlotZ = ErrZ / scale_error

    option_title = option_name.replace("_", " ")
    file_title   = option_name.replace(" ", "_")

    def _setup_axis(ax, X, Y, Z_plot, title_txt, zlab_core="Error"):
        surf = ax.plot_surface(X, Y, Z_plot, cmap="Reds")
        if show_colorbar:
            cbar = plt.colorbar(surf, ax=ax, shrink=0.7, aspect=12, pad=0.12)
            cfmt = ScalarFormatter(useMathText=True); cfmt.set_powerlimits((-3, 3))
            cbar.formatter = cfmt; cbar.update_ticks()

        # formatter so tiny numbers don't display as 0.000
        zfmt = ScalarFormatter(useMathText=True); zfmt.set_powerlimits((-3, 3))
        ax.zaxis.set_major_formatter(zfmt)

        # z-axis label shows the scale
        scale_tag = f" ×{scale_error:.0e}" if scale_error != 1.0 else ""
        _format_axes_3d(ax, X, Y, title_txt, names[0], names[1],
                        zlab=f"",
                        view_elev=view_elev, view_azim=view_azim)

    if save:
        os.makedirs(folder, exist_ok=True)

        # Y error (saved alone)
        figY = plt.figure(figsize=(5.2, 4.4))
        axY = figY.add_subplot(111, projection="3d")
        _setup_axis(axY, X, Y, PlotY, title_txt="")
        pathY = os.path.join(folder, f"{file_title}_Y_error.png")
        plt.savefig(pathY, dpi=300, bbox_inches="tight"); plt.close(figY)
        print(f"Saved {pathY}")

        # Z error (saved alone)
        figZ = plt.figure(figsize=(5.2, 4.4))
        axZ = figZ.add_subplot(111, projection="3d")
        _setup_axis(axZ, X, Y, PlotZ, title_txt="")
        pathZ = os.path.join(folder, f"{file_title}_Z_error.png")
        plt.savefig(pathZ, dpi=300, bbox_inches="tight"); plt.close(figZ)
        print(f"Saved {pathZ}")

    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                                 subplot_kw={"projection": "3d"},
                                 constrained_layout=True)
        _setup_axis(axes[0], X, Y, PlotY, title_txt=f"{option_title}: {title_err} for Y₀")
        _setup_axis(axes[1], X, Y, PlotZ, title_txt=f"{option_title}: {title_err} for Z₀")
        plt.show()








# ---------------------------------------------------- #
# Unified 1-D slices for 2-D and 3-D parameter sweeps
# ---------------------------------------------------- #

from itertools import product

def plot_against_baseline_1d_slices(
    # data
    MC_Y, NN_Y, MC_Z, NN_Z,
    # grids
    param_dict,                 # ordered dict-like with 2 or 3 keys
    option_name,                # e.g. "down_and_out_call"
    # 2-D mode:
    axis=None,                  # 'x' or 'y' (required when len(param_dict)==2) -> which param is on x-axis
    levels_Y=None,              # list[int] indices along the fixed axis for Y ([] to skip Y)
    levels_Z=None,              # list[int] indices along the fixed axis for Z ([] to skip Z)
    # 3-D mode:
    vary=None,                  # name of parameter used as x-axis (required when len(param_dict)==3)
    fixed_Y=None,               # dict: {other_param1: list[int or float], other_param2: list[int or float]} ({} or None -> skip Y)
    fixed_Z=None,               # dict like fixed_Y for Z
    # style
    cmap_Y="tab10", cmap_Z="Set2",
    figsize=(8, 5),
    # saving
    save=False, folder=None, verbose=True,
):
    """
    Plot 1-D slices of DO vs MC for Y and Z together (twin y-axes).

    - 2-D sweeps (len(param_dict)==2):
        * axis in {'x','y'} chooses the x-axis parameter; the other parameter is fixed.
        * levels_Y, levels_Z are lists of integer indices along the FIXED axis (can be [] to skip one side).
    - 3-D sweeps (len(param_dict)==3):
        * vary is the x-axis parameter name.
        * fixed_Y / fixed_Z map the other two parameter names -> list of indices or coordinate values.
          (Different slice sets allowed for Y vs Z; both must fix the same two variables.)
          Pass {} or None to skip one side.

    Saves one image (or shows) with both Y and Z drawn together.
    The filename (when saving) encodes option name, axis/vary, and slice info.
    """
    # ------------ helpers ------------
    def _to_np(a):
        return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

    def _nearest_indices(grid, values):
        vals = np.atleast_1d(values).astype(float)
        return [int(np.argmin(np.abs(grid - v))) for v in vals]

    def _ensure_folder(path):
        if path and not os.path.isdir(path):
            os.makedirs(path, exist_ok=True)

    def _sanitize_title(s):  # title uses spaces instead of underscores
        return str(s).replace("_", " ")

    def _sanitize_name(s):   # filename uses underscores
        return str(s).replace(" ", "_")

    def _is_empty_indices(x):
        """Return True if x is None or an empty list/array-like."""
        if x is None:
            return True
        # treat numpy arrays / sequences uniformly
        arr = np.atleast_1d(x)
        return arr.size == 0

    def _fmt_slice_list(x):
        """
        Format a list/array of integer indices into 'i1-i2-i3'.
        Return 'none' if empty/None.
        """
        if _is_empty_indices(x):
            return "none"
        arr = np.atleast_1d(x)
        # ensure ints for formatting, even if float-like got here
        return "-".join(str(int(i)) for i in arr.ravel().tolist())

    # Inside your plot_against_baseline_1d_slices(...) function,
    # replace the _fmt_fixed definition with this version:
    def _fmt_fixed(fixed_dict):
        if not fixed_dict:
            return "none"
        parts = []
        # f1 and f2 are the two fixed parameter names already computed earlier
        for nm in (f1, f2):
            spec = fixed_dict.get(nm, [])
            arr = np.atleast_1d(spec)

            if arr.size == 0:
                parts.append(f"{nm}[none]")
                continue

            # if array is integer-typed (indices), format as indices
            if np.issubdtype(arr.dtype, np.integer):
                parts.append(f"{nm}[{_fmt_slice_list(arr)}]")
            else:
                # treat as coordinate values; print to 3 dp
                parts.append(f"{nm}[" + "-".join(f"{float(v):.3f}" for v in arr.ravel().tolist()) + "]")
        return "_".join(parts)

    names = list(param_dict.keys())
    grids = [np.asarray(param_dict[n]) for n in names]
    option_title = _sanitize_title(option_name)

    arr_NY = _to_np(NN_Y) if NN_Y is not None else None
    arr_MY = _to_np(MC_Y) if MC_Y is not None else None
    arr_NZ = _to_np(NN_Z) if NN_Z is not None else None
    arr_MZ = _to_np(MC_Z) if MC_Z is not None else None

    # Prepare figure/axes (always twin to keep layout stable)
    fig, axY = plt.subplots(figsize=figsize)
    axZ = axY.twinx()

    # Colors
    # Y side
    if levels_Y is None: levels_Y = []
    if fixed_Y is None:  fixed_Y = {}
    cmapY = plt.colormaps[cmap_Y].resampled(max(1, len(levels_Y) or 1))
    # Z side
    if levels_Z is None: levels_Z = []
    if fixed_Z is None:  fixed_Z = {}
    cmapZ = plt.colormaps[cmap_Z].resampled(max(1, len(levels_Z) or 1))

    # ------------- 2-D MODE -------------
    if len(names) == 2:
        assert axis in ("x", "y"), "For 2-D, set axis='x' or 'y'."
        x_name, y_name = names[0], names[1]
        x_grid, y_grid = grids[0], grids[1]

        # Validate levels as index lists along fixed axis
        def _check_levels(levels, L, axis_name):
            for i in levels:
                if not (0 <= int(i) < L):
                    raise IndexError(f"levels index {i} out of range for axis '{axis_name}' of length {L}.")

        if axis == "y":
            # x-axis varies along x_grid; fix y at indices in levels_*
            xv = x_grid
            _check_levels(levels_Y, len(y_grid), y_name)
            _check_levels(levels_Z, len(y_grid), y_name)

            # Y slices
            for c, j in enumerate(levels_Y):
                color = cmapY(c)
                y_DO = arr_NY[:, j] if arr_NY is not None else None
                y_MC = arr_MY[:, j] if arr_MY is not None else None
                if y_DO is not None:
                    axY.plot(xv, y_DO, color=color, linewidth=2, label=f"DO Y @ {y_name}={y_grid[j]:.3f}")
                if y_MC is not None:
                    axY.scatter(xv, y_MC, color=color, s=35, marker="o", label=f"MC Y @ {y_name}={y_grid[j]:.3f}")

            # Z slices
            for c, j in enumerate(levels_Z):
                color = cmapZ(c)
                z_DO = arr_NZ[:, j] if arr_NZ is not None else None
                z_MC = arr_MZ[:, j] if arr_MZ is not None else None
                if z_DO is not None:
                    axZ.plot(xv, z_DO, color=color, linewidth=2, label=f"DO Z @ {y_name}={y_grid[j]:.3f}")
                if z_MC is not None:
                    axZ.scatter(xv, z_MC, color=color, s=35, marker="^", label=f"MC Z @ {y_name}={y_grid[j]:.3f}")

            axY.set_xlabel(x_name)

            # filename info
            slice_info_Y = f"{y_name}Y[{_fmt_slice_list(levels_Y)}]"
            slice_info_Z = f"{y_name}Z[{_fmt_slice_list(levels_Z)}]"
            file_info = f"2D_axis-y_{slice_info_Y}_{slice_info_Z}"

        else:  # axis == "x"
            # x-axis varies along y_grid; fix x at indices in levels_*
            xv = y_grid
            _check_levels(levels_Y, len(x_grid), x_name)
            _check_levels(levels_Z, len(x_grid), x_name)

            # Y slices
            for c, i in enumerate(levels_Y):
                color = cmapY(c)
                y_DO = arr_NY[i, :] if arr_NY is not None else None
                y_MC = arr_MY[i, :] if arr_MY is not None else None
                if y_DO is not None:
                    axY.plot(xv, y_DO, color=color, linewidth=2, label=f"DO Y @ {x_name}={x_grid[i]:.3f}")
                if y_MC is not None:
                    axY.scatter(xv, y_MC, color=color, s=35, marker="o", label=f"MC Y @ {x_name}={x_grid[i]:.3f}")

            # Z slices
            for c, i in enumerate(levels_Z):
                color = cmapZ(c)
                z_DO = arr_NZ[i, :] if arr_NZ is not None else None
                z_MC = arr_MZ[i, :] if arr_MZ is not None else None
                if z_DO is not None:
                    axZ.plot(xv, z_DO, color=color, linewidth=2, label=f"DO Z @ {x_name}={x_grid[i]:.3f}")
                if z_MC is not None:
                    axZ.scatter(xv, z_MC, color=color, s=35, marker="^", label=f"MC Z @ {x_name}={x_grid[i]:.3f}")

            axY.set_xlabel(y_name)

            # filename info
            slice_info_Y = f"{x_name}Y[{_fmt_slice_list(levels_Y)}]"
            slice_info_Z = f"{x_name}Z[{_fmt_slice_list(levels_Z)}]"
            file_info = f"2D_axis-x_{slice_info_Y}_{slice_info_Z}"

        # labels, grid, ticks
        axY.set_ylabel("Y₀", color="tab:blue")
        axZ.set_ylabel("Z₀", color="tab:orange")
        axY.tick_params(axis="y", labelcolor="tab:blue")
        axZ.tick_params(axis="y", labelcolor="tab:orange")
        axY.grid(True, linestyle=":", alpha=0.7)
        axY.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axY.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axZ.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

    # ------------- 3-D MODE -------------
    elif len(names) == 3:
        assert vary in names, f"For 3-D, 'vary' must be one of {names}."
        idx_of = {n: i for i, n in enumerate(names)}
        vary_idx = idx_of[vary]
        vary_grid = grids[vary_idx]

        fixed_names = [n for n in names if n != vary]
        f1, f2 = fixed_names
        f1_grid, f2_grid = grids[idx_of[f1]], grids[idx_of[f2]]

        def _to_indices(which_name, spec):
            if spec is None:
                return []
            arr = np.atleast_1d(spec)
            # values -> nearest indices; ints in-range -> direct
            if np.issubdtype(arr.dtype, np.floating):
                return _nearest_indices(grids[idx_of[which_name]], arr)
            else:
                # if any value >= len(grid), treat as coordinate values
                if np.any(arr >= len(grids[idx_of[which_name]])):
                    return _nearest_indices(grids[idx_of[which_name]], arr.astype(float))
                return [int(i) for i in arr]

        # Build index lists for Y and Z
        idxsY_f1 = _to_indices(f1, fixed_Y.get(f1, [])) if fixed_Y else []
        idxsY_f2 = _to_indices(f2, fixed_Y.get(f2, [])) if fixed_Y else []
        idxsZ_f1 = _to_indices(f1, fixed_Z.get(f1, [])) if fixed_Z else []
        idxsZ_f2 = _to_indices(f2, fixed_Z.get(f2, [])) if fixed_Z else []

        # Y slices
        cmapY = plt.colormaps[cmap_Y].resampled(max(1, len(idxsY_f1)*len(idxsY_f2) or 1))
        color_i = 0
        for i, j in product(idxsY_f1, idxsY_f2):
            color = cmapY(color_i); color_i += 1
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
            if y_DO is not None: axY.plot(vary_grid, y_DO, color=color, linewidth=2, label=f"DO Y {lbl}")
            if y_MC is not None: axY.scatter(vary_grid, y_MC, color=color, s=35, marker="o", label=f"MC Y {lbl}")

        # Z slices
        cmapZ = plt.colormaps[cmap_Z].resampled(max(1, len(idxsZ_f1)*len(idxsZ_f2) or 1))
        color_i = 0
        for i, j in product(idxsZ_f1, idxsZ_f2):
            color = cmapZ(color_i); color_i += 1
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
            if z_DO is not None: axZ.plot(vary_grid, z_DO, color=color, linewidth=2, label=f"DO Z {lbl}")
            if z_MC is not None: axZ.scatter(vary_grid, z_MC, color=color, s=35, marker="^", label=f"MC Z {lbl}")

        axY.set_xlabel(vary)
        axY.set_ylabel("Y₀", color="tab:blue")
        axZ.set_ylabel("Z₀", color="tab:orange")
        axY.tick_params(axis="y", labelcolor="tab:blue")
        axZ.tick_params(axis="y", labelcolor="tab:orange")
        axY.grid(True, linestyle=":", alpha=0.7)
        axY.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axY.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axZ.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

        # filename info
        def _fmt_fixed(fixed_dict):
            if not fixed_dict:
                return "none"
            parts = []
            for nm in (f1, f2):
                spec = fixed_dict.get(nm, [])
                # try to show indices if ints, else values to 3dp
                arr = np.atleast_1d(spec)
                if arr.size == 0:
                    parts.append(f"{nm}[none]")
                elif np.issubdtype(arr.dtype, np.integer):
                    parts.append(f"{nm}[{_fmt_slice_list(arr)}]")
                else:
                    parts.append(f"{nm}[" + "-".join(f"{float(v):.3f}" for v in arr) + "]")
            return "_".join(parts)

        file_info = f"3D_vary-{vary}_fixedY_{_fmt_fixed(fixed_Y)}_fixedZ_{_fmt_fixed(fixed_Z)}"

    else:
        raise ValueError("param_dict must have 2 (2-D) or 3 (3-D) parameters.")

    # Titles and legends
    # Title only when showing (not saving)
    title = f"{option_title}: Y₀ and Z₀ slices"
    if not save:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    # Merge legends from both axes, place below
    linesY, labelsY = axY.get_legend_handles_labels()
    linesZ, labelsZ = axZ.get_legend_handles_labels()
    if linesY or linesZ:
        axY.legend(linesY + linesZ, labelsY + labelsZ,
                   loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=2, fontsize=9, frameon=False)

    plt.tight_layout()

    # Save or show
    if save:
        folder = folder or "."
        _ensure_folder(folder)
        base = _sanitize_name(option_title)
        fname = f"{base}_{file_info}.png"
        path = os.path.join(folder, fname)
        # no title in saved figure (already omitted)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print(f"Saved {path}")
    else:
        plt.show()


import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

def _to_np(a):
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

def _nearest_index(grid_1d, value):
    grid = np.asarray(grid_1d)
    return int(np.argmin(np.abs(grid - float(value))))

def _format_axes_3d(ax, X, Y, title, xlab, ylab, zlab="",
                    view_elev=None, view_azim=None):
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    if zlab:
        ax.set_zlabel(zlab)
    # 5 ticks per axis
    ax.set_xticks(np.linspace(X.min(), X.max(), 5))
    ax.set_yticks(np.linspace(Y.min(), Y.max(), 5))
    ax.set_zticks(np.linspace(ax.get_zlim()[0], ax.get_zlim()[1], 5))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.zaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    if view_elev is not None or view_azim is not None:
        ax.view_init(elev=(view_elev if view_elev is not None else ax.elev),
                     azim=(view_azim if view_azim is not None else ax.azim))
    ax.set_title(title)

def plot_surfaces_fix1_3d_side_by_side(
    MC, NN, param_dict, option_name, variable,
    fix_name,                   # parameter to fix (key in param_dict)
    fix_value=None,             # value to fix at (nearest index if provided)
    fix_index=None,             # OR explicit index to fix at
    show_colorbar=True,
    view_elev=None, view_azim=None,
    save=False, folder=".", filename_stub=None, verbose=True
):
    """
    Plot DO vs MC 2D surfaces (side-by-side) for a 3D option by fixing one parameter.

    Args:
        MC, NN          : arrays/tensors of shape (len(p0), len(p1), len(p2)), in the order of param_dict keys
        param_dict      : ordered dict-like with exactly 3 entries: {name0: grid0, name1: grid1, name2: grid2}
        option_name     : title stub (underscores replaced with spaces for display)
        variable        : 'Y' or 'Z' (used for z-axis title)
        fix_name        : which parameter to fix (string key)
        fix_value       : coordinate value to fix at (nearest index used) [optional]
        fix_index       : explicit integer index to fix at [optional; overrides fix_value]
        show_colorbar   : bool, whether to show colorbars
        view_elev/azim  : optional 3D view angles (degrees)
        save            : if True, saves a single PNG containing both surfaces; no titles in panels
        folder          : folder to save into (created if missing)
        filename_stub   : optional override for saved filename (without extension)
        verbose         : print a "Saved: ..." message when saving

    Returns:
        dict with {'fix_name', 'fix_index', 'fix_value'} actually used.
    """
    names = list(param_dict.keys())
    if len(names) != 3:
        raise ValueError("param_dict must have exactly 3 parameters for 3D options.")
    if fix_name not in names:
        raise ValueError(f"'fix_name' must be one of {names}")

    grids = [np.asarray(param_dict[n]) for n in names]
    arr_MC = _to_np(MC)
    arr_NN = _to_np(NN)

    idx_of = {n: i for i, n in enumerate(names)}
    kfix   = idx_of[fix_name]
    grid_fix = grids[kfix]

    # resolve fixed index/value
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

    # remaining axes become X,Y for plotting
    rem_names = [n for n in names if n != fix_name]
    i0, i1 = idx_of[rem_names[0]], idx_of[rem_names[1]]
    x_grid, y_grid = grids[i0], grids[i1]
    X, Y = np.meshgrid(x_grid, y_grid)

    # slice into (len(y_grid), len(x_grid))
    if kfix == 0:
        surf_NN = arr_NN[sel_idx, :, :]
        surf_MC = arr_MC[sel_idx, :, :]
    elif kfix == 1:
        surf_NN = arr_NN[:, sel_idx, :]
        surf_MC = arr_MC[:, sel_idx, :]
    else:
        surf_NN = arr_NN[:, :, sel_idx]
        surf_MC = arr_MC[:, :, sel_idx]

    # Figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8),
                             subplot_kw={"projection": "3d"},
                             constrained_layout=True)

    option_title = option_name.replace("_", " ")
    panel_title_DO = f"{option_title}: DO for {variable}\u2080 (fix {fix_name}={sel_val:.3f})"
    panel_title_MC = f"{option_title}: MC for {variable}\u2080 (fix {fix_name}={sel_val:.3f})"

    # DO surface
    s1 = axes[0].plot_surface(X, Y, surf_NN, cmap="viridis")
    if show_colorbar:
        fig.colorbar(s1, ax=axes[0], shrink=0.65, aspect=12, pad=0.08)
    _format_axes_3d(
        axes[0], X, Y,
        ("" if save else panel_title_DO),
        rem_names[0], rem_names[1],
        zlab=f"{variable}\u2080",
        view_elev=view_elev, view_azim=view_azim
    )

    # MC surface
    s2 = axes[1].plot_surface(X, Y, surf_MC, cmap="viridis")
    if show_colorbar:
        fig.colorbar(s2, ax=axes[1], shrink=0.65, aspect=12, pad=0.08)
    _format_axes_3d(
        axes[1], X, Y,
        ("" if save else panel_title_MC),
        rem_names[0], rem_names[1],
        zlab=f"{variable}\u2080",
        view_elev=view_elev, view_azim=view_azim
    )

    if save:
        os.makedirs(folder, exist_ok=True)
        if filename_stub is None:
            # build a compact filename
            fname_stub = f"{option_name}_fix-{fix_name}={sel_val:.3f}_{variable}"
        else:
            fname_stub = filename_stub
        path = os.path.join(folder, f"{fname_stub}_DO_vs_MC.png")
        plt.savefig(path, bbox_inches="tight", dpi=200)
        if verbose:
            print(f"Saved: {path}")
        plt.close(fig)
    else:
        plt.show()

    return {"fix_name": fix_name, "fix_index": sel_idx, "fix_value": sel_val}