import torch
import torch.nn as nn
import math

"""
The MultiLevelNet code is taken from "Numerically Solving Parametric Families of High-Dimensional Kolmogorov Partial Differential Equations via Deep Learning"
https://github.com/juliusberner/deep_kolmogorov
"""

# ---- Norms & Activations -----------------------------------------------------

class FP32SafeLayerNorm(nn.LayerNorm):
    """
    LayerNorm that:
      - checks last dim matches normalized_shape
      - does the normalization in float32 (more stable), then casts back
    """
    def __init__(self, normalized_shape, eps=1e-4, elementwise_affine=True):
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ns = self.normalized_shape
        expected = ns if isinstance(ns, int) else ns[0]
        # sanity check — catches silent shape mismatches early
        assert x.shape[-1] == expected, f"LayerNorm expected last dim {expected}, got {x.shape[-1]}"
        y = super().forward(x.float())   # do math in fp32
        return y.to(x.dtype)             # but keep original dtype outside (e.g., bf16/fp16)

NORMLAYERS = {
    "layernorm": FP32SafeLayerNorm,  # default to the fp32-safe version
    "batchnorm": nn.BatchNorm1d,
    "none": nn.Identity,
}

ACTIVATION = {
    "ReLU": nn.ReLU(),
    "Tanh": nn.Tanh(),
}

EPSILON = 1e-4  # single place to tweak LayerNorm eps if needed


# ---- Simple MLP operator (with input standardization) ------------------------

class MLP_Operator(nn.Module):
    """
    Plain MLP. Hidden width = floor(factor * in_size), depth = number of hidden layers.
    Inputs are standardized with stored mean/std (no gradients).
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None):
        super().__init__()
        factor   = float(config["factor"])
        depth    = int(config["levels"])
        act_name = config["activation"]
        act_type = type(ACTIVATION[act_name])  # new instance per layer

        hidden = math.floor(factor * in_size)

        layers = []
        if depth == 0:
            layers.append(nn.Linear(in_size, out_size))
        else:
            layers += [nn.Linear(in_size, hidden), act_type()]
            for _ in range(depth - 1):
                layers += [nn.Linear(hidden, hidden), act_type()]
            layers += [nn.Linear(hidden, out_size)]

        self.net = nn.Sequential(*layers)

        # keep param groups similar to other models (optimizer code expects it)
        self.params_groups = [{"params": self.net.parameters()}]

        # store stats as buffers so .to(device) and state_dict are handled for me
        self.register_buffer("input_mean", mean if mean is not None else torch.zeros(in_size))
        self.register_buffer("input_std",  std  if std  is not None else torch.ones(in_size))

    def forward(self, tensor):
        # standardize per-feature (safe even if mean/std are zeros/ones by default)
        tensor = (tensor - self.input_mean) / self.input_std
        return self.net(tensor)


# ---- Multilevel building blocks ---------------------------------------------

class LevelNet(nn.Module):
    """
    One “level” of the multilevel net.
    I use 2^level residual taps; bias=False in the trunk to pair nicely with norms.
    """
    def __init__(self, in_size, out_size, dim, level, norm_layer, activation):
        super().__init__()
        self.level = level

        # first projection to 'dim'
        self.dense_layers = nn.ModuleList([nn.Linear(in_size, dim, bias=False)])
        # internal stack: 2^level - 1 layers at width 'dim'
        self.dense_layers += [nn.Linear(dim, dim, bias=False) for _ in range(2 ** level - 1)]
        # final projection to out_size
        self.dense_layers.append(nn.Linear(dim, out_size))

        # per-block normalization
        self.norm_layers = nn.ModuleList(
            [NORMLAYERS[norm_layer](dim, eps=EPSILON) for _ in range(2 ** level)]
        )
        self.act = ACTIVATION[activation]

    def forward(self, tensor, res_tensors=None):
        out_tensors = []
        tensor = self.dense_layers[0](tensor)
        # walk through internal blocks, adding residuals if provided
        for i, dense in enumerate(self.dense_layers[1:]):
            tensor = self.norm_layers[i](tensor)
            tensor = self.act(tensor)
            tensor = dense(tensor)
            if res_tensors:           # late fusion of previous level’s outputs
                tensor = tensor + res_tensors[i]
            # export every other block (and all when level=0)
            if i % 2 or self.level == 0:
                out_tensors.append(tensor)
        return out_tensors


class MultilevelNet(nn.Module):
    """
    Stack LevelNet(level=0..L-1), feed in reverse order (coarse-to-fine).
    Per-feature standardization just like the MLP_Operator.
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None):
        super().__init__()
        dim = math.floor(config["factor"] * in_size)
        self.nets = nn.ModuleList([
            LevelNet(in_size, out_size, dim, level, config["norm_layer"], config["activation"])
            for level in range(int(config["levels"]))
        ])
        self.params_groups = [{"params": net.parameters()} for net in self.nets]

        self.register_buffer("input_mean", mean if mean is not None else torch.zeros(in_size))
        self.register_buffer("input_std",  std  if std  is not None else torch.ones(in_size))

    def forward(self, tensor):
        tensor = (tensor - self.input_mean) / self.input_std
        res_tensors = None
        # reverse pass: last level first
        for net in self.nets[::-1]:
            res_tensors = net(tensor, res_tensors)
        return res_tensors[-1]  # final prediction


# ---- Late-fusion variants ----------------------------------------------------

class LateFusionModel(nn.Module):
    """
    Late-fusion MLP:
      - trunk on chaos part (first 'chaos_dim' features)
      - inject x (last 'x_dim' features) via concat/residual/FiLM
      - small head on top; optional affine sum on x for linear shortcut
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None, *, chaos_dim=None, x_dim=None):
        super().__init__()
        assert chaos_dim is not None and x_dim is not None, "Provide chaos_dim and x_dim."
        assert chaos_dim + x_dim == in_size, "in_size must equal chaos_dim + x_dim"

        self.chaos_dim, self.x_dim = int(chaos_dim), int(x_dim)
        self.has_x = self.x_dim > 0

        factor   = float(config["factor"])
        levels   = int(config["levels"])
        act_type = type(ACTIVATION[config["activation"]])
        Norm     = NORMLAYERS.get(config.get("norm_layer", "none"), nn.Identity)

        self.inject_at = int(config.get("inject_at", levels))  # inject after this trunk block
        self.x_mode    = config.get("x_mode", "residual")      # {"concat","residual","film"}
        x_proj_w       = int(config.get("x_proj", min(64, self.x_dim if self.x_dim > 0 else 1)))
        head_lvls      = int(config.get("head_levels", 1))
        head_fact      = float(config.get("head_factor", 1.0))
        self.affine_sum = bool(config.get("affine_sum", False)) and self.has_x

        trunk_hidden = max(1, math.floor(factor * self.chaos_dim))

        # trunk over chaos
        self.trunk = nn.ModuleList()
        in_w = self.chaos_dim
        for _ in range(levels):
            self.trunk.append(nn.Sequential(
                nn.Linear(in_w, trunk_hidden, bias=(Norm is nn.Identity)),
                Norm(trunk_hidden),
                act_type(),
            ))
            in_w = trunk_hidden

        # adapters for x + head input dim
        if self.x_mode == "concat":
            if self.has_x:
                self.x_adapter = nn.Linear(self.x_dim, x_proj_w)
            head_in = trunk_hidden + (x_proj_w if self.has_x else 0)
        elif self.x_mode == "residual":
            if self.has_x:
                self.x_adapter = nn.Sequential(
                    nn.Linear(self.x_dim, x_proj_w), act_type(),
                    nn.Linear(x_proj_w, trunk_hidden)
                )
            head_in = trunk_hidden
        elif self.x_mode == "film":
            if self.has_x:
                self.x_gamma = nn.Linear(self.x_dim, trunk_hidden)
                self.x_beta  = nn.Linear(self.x_dim, trunk_hidden)
            head_in = trunk_hidden
        else:
            raise ValueError("x_mode must be one of {'concat','residual','film'}")

        # head
        head_hidden = max(1, math.floor(head_fact * head_in))
        head_layers = []
        if head_lvls == 0:
            head_layers.append(nn.Linear(head_in, out_size))
        else:
            head_layers += [nn.Linear(head_in, head_hidden, bias=(Norm is nn.Identity)),
                            Norm(head_hidden), act_type()]
            for _ in range(head_lvls - 1):
                head_layers += [nn.Linear(head_hidden, head_hidden, bias=(Norm is nn.Identity)),
                                Norm(head_hidden), act_type()]
            head_layers += [nn.Linear(head_hidden, out_size)]
        self.head = nn.Sequential(*head_layers)

        # optional linear shortcut in x (helps when target has a linear-in-x component)
        if self.affine_sum:
            self.affine_out = nn.Linear(self.x_dim, out_size, bias=True)

        # param groups for the optimizer (so I can tune LR per block if needed)
        groups = [{"params": [p for m in self.trunk for p in m.parameters()], "name": "trunk"}]
        if self.has_x:
            if self.x_mode in ("concat", "residual"):
                groups.append({"params": self.x_adapter.parameters(), "name": "x_adapter"})
            else:
                groups.append({"params": list(self.x_gamma.parameters()) + list(self.x_beta.parameters()),
                               "name": "x_adapter"})
        groups.append({"params": self.head.parameters(), "name": "head"})
        if self.affine_sum:
            groups.append({"params": self.affine_out.parameters(), "name": "affine_out"})
        self.params_groups = groups

        # separate stats for chaos vs x
        if mean is None: mean = torch.zeros(in_size)
        if std  is None: std  = torch.ones(in_size)
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std  = torch.as_tensor(std,  dtype=torch.float32)
        assert mean.numel() == in_size and std.numel() == in_size
        self.register_buffer("input_mean_chaos", mean[:self.chaos_dim].clone())
        self.register_buffer("input_std_chaos",  std[:self.chaos_dim].clone())
        self.register_buffer("input_mean_x",     mean[self.chaos_dim:].clone())
        self.register_buffer("input_std_x",      std[self.chaos_dim:].clone())

    @staticmethod
    def _standardize(x, mean, std):
        # add small epsilon for safety
        return (x - mean) / (std + 1e-8)

    def forward(self, tensor):
        # split [chaos | x]
        chaos = tensor[:, :self.chaos_dim]
        x     = tensor[:, self.chaos_dim:]

        chaos = self._standardize(chaos, self.input_mean_chaos, self.input_std_chaos)
        if self.has_x:
            x_std = self._standardize(x, self.input_mean_x, self.input_std_x)

        # run chaos trunk; inject x at the chosen block
        h = chaos
        for li, block in enumerate(self.trunk, start=1):
            h = block(h)
            if li == self.inject_at and self.has_x:
                if self.x_mode == "concat":
                    h = torch.cat([h, self.x_adapter(x_std)], dim=-1)
                elif self.x_mode == "residual":
                    h = h + self.x_adapter(x_std)
                elif self.x_mode == "film":
                    h = self.x_gamma(x_std) * h + self.x_beta(x_std)

        y = self.head(h)
        if self.affine_sum:
            y = y + self.affine_out(x_std)
        return y


class LateFusionMultilevelNet(nn.Module):
    """
    Multilevel trunk on chaos + late fusion of x; then a small head.
    Optional affine skip from x/h/fused features to output (controlled via config).
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None, *, chaos_dim=None, x_dim=None):
        super().__init__()
        assert chaos_dim is not None and x_dim is not None
        assert chaos_dim + x_dim == in_size

        self.chaos_dim, self.x_dim = int(chaos_dim), int(x_dim)
        self.has_x = self.x_dim > 0

        levels   = int(config["levels"])
        factor   = float(config["factor"])
        act_type = type(ACTIVATION[config["activation"]])
        norm_key = config.get("norm_layer", "none")
        Norm     = NORMLAYERS[norm_key]

        dim       = max(1, math.floor(factor * self.chaos_dim))
        trunk_out = int(config.get("trunk_out", dim))

        self.x_mode  = config.get("x_mode", "residual")  # {"concat","residual","film"}
        x_proj_w     = int(config.get("x_proj", min(64, self.x_dim if self.x_dim > 0 else 1)))
        head_lvls    = int(config.get("head_levels", 1))
        head_fact    = float(config.get("head_factor", 1.0))

        # affine “parallel head” (good cheap bias toward linearity)
        self.affine_skip = bool(config.get("affine_skip", True))
        self.affine_from = config.get("affine_from", "x")  # {"x","h","fuse","x_and_h"}

        # multilevel trunk over chaos, reverse-composed later
        self.nets = nn.ModuleList([
            LevelNet(self.chaos_dim, trunk_out, dim, level, norm_key, config["activation"])
            for level in range(levels)
        ])
        self.params_groups = [{"params": net.parameters()} for net in self.nets]

        # adapters / fusion
        if self.x_mode == "concat":
            if self.has_x:
                self.x_adapter = nn.Linear(self.x_dim, x_proj_w)
            head_in = trunk_out + (x_proj_w if self.has_x else 0)
        elif self.x_mode == "residual":
            if self.has_x:
                self.x_adapter = nn.Sequential(
                    nn.Linear(self.x_dim, x_proj_w), act_type(),
                    nn.Linear(x_proj_w, trunk_out)
                )
            head_in = trunk_out
        elif self.x_mode == "film":
            if self.has_x:
                self.x_gamma = nn.Linear(self.x_dim, trunk_out)
                self.x_beta  = nn.Linear(self.x_dim, trunk_out)
            head_in = trunk_out
        else:
            raise ValueError("x_mode must be 'concat', 'residual', or 'film'.")

        # small head
        head_hidden = max(1, math.floor(head_fact * head_in))
        head_layers = []
        if head_lvls == 0:
            head_layers.append(nn.Linear(head_in, out_size))
        else:
            head_layers += [nn.Linear(head_in, head_hidden, bias=(Norm is nn.Identity)),
                            Norm(head_hidden), act_type()]
            for _ in range(head_lvls - 1):
                head_layers += [nn.Linear(head_hidden, head_hidden, bias=(Norm is nn.Identity)),
                                Norm(head_hidden), act_type()]
            head_layers += [nn.Linear(head_hidden, out_size)]
        self.head = nn.Sequential(*head_layers)

        # register adapters/head to param groups (optimizer convenience)
        if self.has_x:
            if self.x_mode in ("concat", "residual"):
                self.params_groups.append({"params": self.x_adapter.parameters()})
            else:
                self.params_groups.append({"params": list(self.x_gamma.parameters()) + list(self.x_beta.parameters())})
        self.params_groups.append({"params": self.head.parameters()})

        # optional affine parallel path
        if self.affine_skip:
            if self.affine_from == "x":
                aff_in = self.x_dim
            elif self.affine_from == "h":
                aff_in = trunk_out
            elif self.affine_from == "fuse":
                aff_in = head_in
            elif self.affine_from == "x_and_h":
                aff_in = self.x_dim + trunk_out
            else:
                raise ValueError("affine_from must be one of {'x','h','fuse','x_and_h'}")

            if aff_in == 0:
                # edge case: no x but asked for x-based affine — just emit zeros
                self.affine = nn.Identity()
                self.register_buffer("_affine_zero", torch.zeros(out_size))
                self._affine_is_identity = True
            else:
                self.affine = nn.Linear(aff_in, out_size)
                self.params_groups.append({"params": self.affine.parameters()})
                self._affine_is_identity = False

        # separate input stats (chaos vs x)
        if mean is None: mean = torch.zeros(in_size)
        if std  is None: std  = torch.ones(in_size)
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std  = torch.as_tensor(std,  dtype=torch.float32)
        assert mean.numel() == in_size and std.numel() == in_size
        self.register_buffer("input_mean_chaos", mean[:self.chaos_dim].clone())
        self.register_buffer("input_std_chaos",  std[:self.chaos_dim].clone())
        self.register_buffer("input_mean_x",     mean[self.chaos_dim:].clone())
        self.register_buffer("input_std_x",      std[self.chaos_dim:].clone())

    @staticmethod
    def _standardize(x, mean, std):
        return (x - mean) / (std + 1e-8)

    def forward(self, tensor):
        # split + standardize
        chaos = tensor[:, :self.chaos_dim]
        x     = tensor[:, self.chaos_dim:]

        chaos = self._standardize(chaos, self.input_mean_chaos, self.input_std_chaos)
        if self.has_x:
            x = self._standardize(x, self.input_mean_x, self.input_std_x)

        # multilevel trunk (reverse order)
        res_tensors = None
        for li in range(len(self.nets) - 1, -1, -1):
            res_tensors = self.nets[li](chaos, res_tensors)
        h = res_tensors[-1]  # (N, trunk_out)

        # fuse x
        if self.has_x:
            if self.x_mode == "concat":
                x_emb  = self.x_adapter(x)
                h_fuse = torch.cat([h, x_emb], dim=-1)
            elif self.x_mode == "residual":
                h_fuse = h + self.x_adapter(x)
            elif self.x_mode == "film":
                h_fuse = self.x_gamma(x) * h + self.x_beta(x)
        else:
            h_fuse = h

        y_mlp = self.head(h_fuse)

        # affine parallel path (if enabled)
        if self.affine_skip:
            if self._affine_is_identity:
                y_aff = self._affine_zero.expand_as(y_mlp)
            else:
                if self.affine_from == "x":
                    v = x
                elif self.affine_from == "h":
                    v = h
                elif self.affine_from == "fuse":
                    v = h_fuse
                elif self.affine_from == "x_and_h":
                    v = torch.cat([x, h], dim=-1) if self.has_x else h
                y_aff = self.affine(v)
            return y_mlp + y_aff

        return y_mlp