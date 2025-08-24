# ComfyUI-EmbDeltaAdapter — full node file (v2-capable, with safe gate + aux)
# Supports checkpoints with:
#   v1: {"state_dict": {...}, "d_model": D, "rank": r}
#   v2: {"state_dict": {...}, "config": {"d_model": D, "rank": r, "cap": C}, ...}
#   step/raw: {...} with keys like "up.weight", "down.weight", "gate.*"
# Applies: y = x + gate(.) * V(U(x)) with optional per-token cap on ||Δ||.
# Works on WANVIDEOTEXTEMBEDS (kijai wrapper) and native CONDITIONING.
# Includes deep Probe & Compare, and an Inspect node.
# Optional token_mask input can be wired from your encoder (attention mask).
#
# Place this file at:
#   ComfyUI/custom_nodes/ComfyUI-EmbDeltaAdapter/nodes/nodes_embdelta.py

import os, json, time, math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- Runtime module --------------------

class EmbDeltaRuntime(nn.Module):
    """
    x: [..., D]
    U: (r, D)  projects D->r    (Linear(in=D, out=r, bias=False))
    V: (D, r)  projects r->D    (Linear(in=r, out=D, bias=False))

    Optional gate MLP:
      - gate0: Linear(in=Din, out=H)
      - gate2: Linear(in=H,   out=1 or D)
      - gate_on: "x" (use x) / "u" (use U(x)) / "none" (skip)
      - extra_need: 0/1/2 → if 1 or 2, concatenate [mask] and optionally [pos] to the base
        so gate0.in_features matches (Din + extra_need).

    y = x + gate(.) * V(U(x)), with optional per-token cap on ||Δ||.

    At runtime we:
      - compute in fp32 if requested,
      - only apply gate if its expected input size matches the constructed gate input,
      - never crash on mismatch (skip gate gracefully),
      - can accept an external token_mask; otherwise we infer/synthesize (ones + normalized position).
    """
    def __init__(self, d_model: int, rank: int,
                 gate0: nn.Linear | None = None,
                 gate2: nn.Linear | None = None,
                 gate_on: str = "none",          # "x", "u", or "none"
                 cap_from_ckpt: float | None = None):
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.U = nn.Linear(d_model, rank, bias=False)   # weight shape (r, D)
        self.V = nn.Linear(rank, d_model, bias=False)   # weight shape (D, r)
        self.gate0 = gate0
        self.gate2 = gate2
        self.gate_on = gate_on
        self.cap_from_ckpt = cap_from_ckpt
        self._extra_need = 0   # filled by loader (0/1/2)

    def _make_extras(self, base: torch.Tensor, token_mask: torch.Tensor | None, need: int) -> torch.Tensor | None:
        """
        Build per-token extras to append to 'base' along the feature axis.
        Returns shape [..., L, need] where need in {1,2}.
          - mask: 1.0 for valid tokens, 0.0 for padding (if unknown, infer by row-norm or assume ones)
          - pos:  normalized [0..1] token index
        """
        if need <= 0:
            return None
        assert base.ndim >= 2, "base must be [..., L, Din]"
        L = base.shape[-2]

        # mask
        if token_mask is not None:
            m = token_mask
            # accept [..., L] or [B,L]; broadcast to base leading dims
            while m.ndim < base.ndim - 1:
                m = m.unsqueeze(0)
            # align length
            if m.shape[-1] != L:
                if m.shape[-1] > L:
                    m = m[..., :L]
                else:
                    pad = torch.ones(*m.shape[:-1], L - m.shape[-1], device=m.device, dtype=m.dtype)
                    m = torch.cat([m, pad], dim=-1)
            m = m.to(dtype=base.dtype, device=base.device).unsqueeze(-1)  # [..., L, 1]
        else:
            # infer or assume ones
            with torch.no_grad():
                rown = base.norm(dim=-1)  # [..., L]
            m = (rown > 1e-7).to(base.dtype).unsqueeze(-1)

        # pos in [0,1]
        if L > 1:
            pos = torch.arange(L, device=base.device, dtype=base.dtype) / (L - 1)
        else:
            pos = torch.zeros(L, device=base.device, dtype=base.dtype)
        pos = pos.view(*([1] * (base.ndim - 2)), L, 1).expand(*base.shape[:-1], 1)

        if need == 1:
            # prefer mask if we have it; fall back to pos only if needed
            return m
        return torch.cat([m, pos], dim=-1)

    @torch.no_grad()
    def forward(self,
                x: torch.Tensor,
                alpha: float = 1.0,
                max_token_shift: float = 0.75,
                compute_in_fp32: bool = True,
                collect_stats: bool = False,
                enable_gate: bool = True,
                token_mask: torch.Tensor | None = None):
        """
        Returns y (same dtype as x), and optionally a stats dict.
        """
        orig_dtype = x.dtype
        work = x.float() if compute_in_fp32 else x.to(dtype=self.U.weight.dtype)

        # Low-rank projection
        u = F.linear(work, self.U.weight)      # [..., r]
        v = F.linear(u,    self.V.weight)      # [..., D]
        delta_raw = v * alpha

        # Optional gate (only if enabled AND dims match)
        gate_applied = False
        chosen_in_dim = None
        if enable_gate and self.gate0 is not None and self.gate2 is not None and self.gate_on != "none":
            base = u if (self.gate_on == "u") else work   # choose base
            need = int(getattr(self, "_extra_need", 0))
            gate_in = base
            if need > 0:
                extras = self._make_extras(base, token_mask, need)
                if extras is not None:
                    gate_in = torch.cat([base, extras], dim=-1)
            chosen_in_dim = gate_in.shape[-1]
            if chosen_in_dim == self.gate0.in_features:
                h = F.silu(self.gate0(gate_in))
                g = self.gate2(h)
                # scalar (1) or feature-wise (D)
                if g.shape[-1] == 1 or g.shape[-1] == self.d_model:
                    delta_raw = delta_raw * torch.sigmoid(g)
                    gate_applied = True
            # else mismatch → silently skip

        # Per-token cap on ||Δ||
        dn_raw = delta_raw.norm(dim=-1)                     # pre-cap token norms
        if max_token_shift and max_token_shift > 0:
            scale = (max_token_shift / dn_raw.clamp_min(1e-8)).unsqueeze(-1).clamp(max=1.0)
            delta = delta_raw * scale
            frac_capped = float((dn_raw > max_token_shift).float().mean().item())
        else:
            delta = delta_raw
            frac_capped = 0.0

        y = work + delta
        dn_scaled = delta.norm(dim=-1)                      # post-cap norms

        stats = None
        if collect_stats:
            xn = work.norm(dim=-1).clamp_min(1e-8)
            stats = {
                "shape": list(work.shape),
                "dtype": str(orig_dtype).replace("torch.", ""),
                "device": str(work.device),
                "alpha": float(alpha),
                "max_token_shift": float(max_token_shift),
                "delta_raw": {
                    "mean_norm": float(dn_raw.mean().item()),
                    "p50_norm": float(dn_raw.median().item()),
                    "p90_norm": float(torch.quantile(dn_raw.flatten(), 0.90).item()),
                    "max_norm": float(dn_raw.max().item()),
                },
                "base": {
                    "mean_norm": float(xn.mean().item()),
                    "p50_norm": float(xn.median().item()),
                    "p90_norm": float(torch.quantile(xn.flatten(), 0.90).item()),
                },
                "delta_scaled": {
                    "mean_norm": float(dn_scaled.mean().item()),
                    "p50_norm": float(dn_scaled.median().item()),
                    "p90_norm": float(torch.quantile(dn_scaled.flatten(), 0.90).item()),
                    "max_norm": float(dn_scaled.max().item()),
                },
                "frac_tokens_capped": float(frac_capped),
                "mean_delta_to_base_norm_ratio": float((dn_scaled / xn).mean().item()),
                "gate": {
                    "present": bool(self.gate0 is not None and self.gate2 is not None),
                    "gate_on": self.gate_on,
                    "enable_gate": bool(enable_gate),
                    "need_extras": int(getattr(self, "_extra_need", 0)),
                    "gate0_in_features": (None if self.gate0 is None else int(self.gate0.in_features)),
                    "chosen_in_dim": chosen_in_dim,
                    "applied": bool(gate_applied),
                }
            }

        return y.to(dtype=orig_dtype), stats

# -------------------- Loader helpers --------------------

def _safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

def _extract_embdelta(ckpt: dict):
    """
    Supports:
      v1: {"state_dict": {...}, "d_model": D, "rank": r}
      v2: {"state_dict": {...}, "config": {"d_model": D, "rank": r, "cap": C}}
      step/raw: {...} (state_dict itself)
    Returns: dict with U,V, optional gate (gate0, gate2), D, r, cap_from_ckpt, gate_on, extra_need
    """
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        sd = ckpt["state_dict"]
        cfg = ckpt.get("config", {})
    else:
        sd = ckpt
        cfg = {}

    # Prefer explicit "down"/"up" naming if present
    up = sd.get("up.weight", None)     # expected shape (D, r)
    down = sd.get("down.weight", None) # expected shape (r, D)

    if up is None or down is None:
        # Fallback: shape pairing
        mats = [(k, v) for k, v in sd.items() if torch.is_tensor(v) and v.ndim == 2]
        best = None
        for k1, t1 in mats:
            a, b = t1.shape
            for k2, t2 in mats:
                if k1 == k2: continue
                c, d = t2.shape
                dims = sorted({a, b, c, d})
                if len(dims) != 2:
                    continue
                small, large = dims
                if (a, b) in [(small, large), (large, small)] and (c, d) in [(small, large), (large, small)]:
                    best = (t1, t2, small, large)
                    break
            if best: break
        if best is None:
            raise RuntimeError("EmbDelta: could not locate U/V in state_dict")
        tA, tB, small, large = best
        # Map to U(down, r x D) and V(up, D x r)
        if tA.shape[0] < tA.shape[1]:
            U_w = tA             # (r, D)
            V_w = tB             # (D, r)
        else:
            U_w = tB
            V_w = tA
        D = int(max(U_w.shape[1], V_w.shape[0]))
        r = int(min(U_w.shape[0], V_w.shape[1]))
    else:
        U_w = down
        V_w = up
        r, D = U_w.shape
        if V_w.shape != (D, r):
            raise RuntimeError(f"EmbDelta: up/down shapes mismatch: down={tuple(U_w.shape)} up={tuple(V_w.shape)}")

    # Optional gate
    gate0_w = sd.get("gate.0.weight", None)
    gate0_b = sd.get("gate.0.bias", None)
    gate2_w = sd.get("gate.2.weight", None)
    gate2_b = sd.get("gate.2.bias", None)
    gate0 = gate2 = None
    gate_on = "none"
    extra_need = 0

    if gate0_w is not None and gate2_w is not None and torch.is_tensor(gate0_w) and torch.is_tensor(gate2_w):
        g0_out, g0_in = gate0_w.shape
        g2_out, g2_in = gate2_w.shape
        gate0 = nn.Linear(g0_in, g0_out, bias=(gate0_b is not None))
        gate2 = nn.Linear(g2_in, g2_out, bias=(gate2_b is not None))
        with torch.no_grad():
            gate0.weight.copy_(gate0_w.float()); gate2.weight.copy_(gate2_w.float())
            if gate0_b is not None: gate0.bias.copy_(gate0_b.float())
            if gate2_b is not None: gate2.bias.copy_(gate2_b.float())

        # Decide what the gate expects as input and how many extras we need to append
        if   g0_in == D:      gate_on, extra_need = "x", 0
        elif g0_in == D + 1:  gate_on, extra_need = "x", 1
        elif g0_in == D + 2:  gate_on, extra_need = "x", 2
        elif g0_in == r:      gate_on, extra_need = "u", 0
        elif g0_in == r + 1:  gate_on, extra_need = "u", 1
        elif g0_in == r + 2:  gate_on, extra_need = "u", 2
        else:                 gate_on, extra_need = "none", 0

    cap = cfg.get("cap", None)
    return {
        "U": U_w.float().cpu(),
        "V": V_w.float().cpu(),
        "D": int(D),
        "r": int(r),
        "gate0": gate0,
        "gate2": gate2,
        "gate_on": gate_on,
        "extra_need": extra_need,
        "cap": (float(cap) if cap is not None else None),
    }

# -------------------- Caching and bundle --------------------

_ADAPTER_CACHE: Dict[Tuple[str, float], "AdapterBundle"] = {}

class AdapterBundle:
    def __init__(self, path: str, ck: dict):
        self.path = os.path.abspath(path)
        self.mtime = os.path.getmtime(path)

        parts = _extract_embdelta(ck)
        self.d_model = parts["D"]
        self.rank = parts["r"]
        self.cap_from_ckpt = parts["cap"]

        self.model = EmbDeltaRuntime(self.d_model, self.rank,
                                     gate0=parts["gate0"], gate2=parts["gate2"],
                                     gate_on=parts["gate_on"],
                                     cap_from_ckpt=self.cap_from_ckpt)
        # attach extra_need (0/1/2) so runtime can build extras
        self.model._extra_need = parts["extra_need"]

        with torch.no_grad():
            self.model.U.weight.copy_(parts["U"])   # (r, D)
            self.model.V.weight.copy_(parts["V"])   # (D, r)
        self.model.eval()

    def to(self, device: torch.device, dtype: torch.dtype):
        self.model.to(device=device, dtype=dtype)
        return self

def _load_adapter(path: str) -> AdapterBundle:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"EmbDelta adapter not found: {path}")
    mtime = os.path.getmtime(path)
    key = (os.path.abspath(path), mtime)
    if key in _ADAPTER_CACHE:
        return _ADAPTER_CACHE[key]
    # Invalidate older versions for same path
    for k in list(_ADAPTER_CACHE.keys()):
        if k[0] == key[0]:
            _ADAPTER_CACHE.pop(k, None)
    ck = _safe_load(path)
    bundle = AdapterBundle(path, ck)
    _ADAPTER_CACHE[key] = bundle
    return bundle

# -------------------- Apply helpers (WAN + Conditioning) --------------------

_WAN_POS_KEYS = ("prompt_embeds", "pooled_prompt_embeds")
_WAN_NEG_KEYS = ("negative_prompt_embeds", "negative_pooled_prompt_embeds")
_PREFER_NAME_HINTS = ("prompt", "embed", "text", "cond", "context", "pooled")
_AVOID_NAME_HINTS  = ("mask", "attn", "id", "ids", "weight", "index", "offset")

def _name_score(key: str) -> int:
    k = key.lower()
    s = 0
    for h in _PREFER_NAME_HINTS: s += (h in k)
    for h in _AVOID_NAME_HINTS:  s -= (h in k)
    return s

def _is_embedding_tensor(t: torch.Tensor, d_model: int) -> bool:
    return t.is_floating_point() and t.ndim >= 2 and t.shape[-1] == d_model

def _apply_one_tensor(x: torch.Tensor, adapter: AdapterBundle,
                      alpha: float, max_token_shift: float,
                      compute_in_fp32: bool, collect_stats: bool,
                      enable_gate: bool, token_mask: torch.Tensor | None):
    dev, xdt = x.device, x.dtype
    model_dtype = torch.float32 if compute_in_fp32 else xdt
    adapter.to(device=dev, dtype=model_dtype)
    y, stats = adapter.model(
        x,
        alpha=alpha,
        max_token_shift=max_token_shift,
        compute_in_fp32=compute_in_fp32,
        collect_stats=collect_stats,
        enable_gate=enable_gate,
        token_mask=token_mask,
    )
    return y, stats or {}

def _apply_to_wan_dict_explicit(
    embeds_dict: dict, adapter: AdapterBundle,
    alpha: float, max_token_shift: float,
    apply_to_negative: bool, apply_to_pooled: bool,
    compute_in_fp32: bool, collect_stats: bool,
    enable_gate: bool, token_mask: torch.Tensor | None
):
    """
    Handles standard keys AND list-of-tensors under those keys.
    """
    out = dict(embeds_dict)
    report = {"positive": {}, "negative": {}}
    modified = 0

    def apply_value(key, val, rep_bucket):
        nonlocal modified
        if isinstance(val, torch.Tensor):
            if key.endswith("pooled_prompt_embeds") and not apply_to_pooled:
                return val
            if _is_embedding_tensor(val, adapter.d_model):
                y, stats = _apply_one_tensor(val, adapter, alpha, max_token_shift,
                                             compute_in_fp32, collect_stats, enable_gate, token_mask)
                if collect_stats:
                    rep_bucket[key] = stats
                modified += 1
                return y
            return val
        elif isinstance(val, (list, tuple)):
            new_list = list(val)
            for i, t in enumerate(new_list):
                if torch.is_tensor(t) and _is_embedding_tensor(t, adapter.d_model):
                    y, stats = _apply_one_tensor(t, adapter, alpha, max_token_shift,
                                                 compute_in_fp32, collect_stats, enable_gate, token_mask)
                    new_list[i] = y
                    if collect_stats:
                        rep_bucket[f"{key}[{i}]"] = stats
                    modified += 1
            return type(val)(new_list) if isinstance(val, tuple) else new_list
        else:
            return val

    # Positive
    if "prompt_embeds" in out:
        out["prompt_embeds"] = apply_value("prompt_embeds", out["prompt_embeds"], report["positive"])
    if "pooled_prompt_embeds" in out and apply_to_pooled:
        out["pooled_prompt_embeds"] = apply_value("pooled_prompt_embeds", out["pooled_prompt_embeds"], report["positive"])

    # Negative
    if apply_to_negative:
        if "negative_prompt_embeds" in out:
            out["negative_prompt_embeds"] = apply_value("negative_prompt_embeds", out["negative_prompt_embeds"], report["negative"])
        if "negative_pooled_prompt_embeds" in out and apply_to_pooled:
            out["negative_pooled_prompt_embeds"] = apply_value("negative_pooled_prompt_embeds", out["negative_pooled_prompt_embeds"], report["negative"])

    return out, report, modified

def _deep_apply_auto(obj, adapter: AdapterBundle, d_model: int,
                     alpha: float, max_token_shift: float,
                     compute_in_fp32: bool, collect_stats: bool,
                     path="root", out_report=None, allow_negative=True,
                     enable_gate: bool = True, token_mask: torch.Tensor | None = None):
    """
    Walk dicts/lists/tuples and apply to any tensor whose last dim == d_model.
    Skips branches with 'negative' when allow_negative=False.
    """
    if out_report is None:
        out_report = {"touched": []}

    # Skip negative subtrees if disabled
    lower = str(path).lower()
    if not allow_negative and (".negative" in lower or "negative_" in lower or ".neg" in lower):
        return obj, 0

    if torch.is_tensor(obj):
        if _is_embedding_tensor(obj, d_model):
            y, stats = _apply_one_tensor(obj, adapter, alpha, max_token_shift,
                                         compute_in_fp32, collect_stats, enable_gate, token_mask)
            out_report["touched"].append({
                "path": path,
                "shape": list(obj.shape),
                "dtype": str(obj.dtype).replace("torch.", ""),
                **({"stats": stats} if collect_stats else {}),
            })
            return y, 1
        return obj, 0

    if isinstance(obj, dict):
        keys = list(obj.keys())
        try:
            keys.sort(key=lambda k: -_name_score(str(k)))
        except Exception:
            pass
        changed = 0
        newd = dict(obj)
        for k in keys:
            v = obj[k]
            y, c = _deep_apply_auto(
                v, adapter, d_model, alpha, max_token_shift,
                compute_in_fp32, collect_stats, f"{path}.{k}", out_report, allow_negative,
                enable_gate=enable_gate, token_mask=token_mask
            )
            if c:
                newd[k] = y
            changed += c
        return newd, changed

    if isinstance(obj, (list, tuple)):
        changed = 0
        out_seq = []
        for i, v in enumerate(obj):
            y, c = _deep_apply_auto(
                v, adapter, d_model, alpha, max_token_shift,
                compute_in_fp32, collect_stats, f"{path}[{i}]", out_report, allow_negative,
                enable_gate=enable_gate, token_mask=token_mask
            )
            out_seq.append(y)
            changed += c
        if isinstance(obj, tuple):
            out_seq = tuple(out_seq)
        return out_seq, changed

    return obj, 0

def _apply_to_conditioning(
    conditioning: List[Tuple[Any, Dict[str, Any]]],
    adapter: AdapterBundle,
    alpha: float,
    max_token_shift: float,
    compute_in_fp32: bool,
    collect_stats: bool,
    enable_gate: bool,
    token_mask: torch.Tensor | None,
) -> Tuple[List[Tuple[Any, Dict[str, Any]]], List[Dict[str, Any]]]:
    out_list = []
    reports: List[Dict[str, Any]] = []
    for entry in conditioning:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            payload, meta = entry
            meta_out = dict(meta) if isinstance(meta, dict) else meta

            if torch.is_tensor(payload):
                if _is_embedding_tensor(payload, adapter.d_model):
                    y, stats = _apply_one_tensor(payload, adapter, alpha, max_token_shift,
                                                 compute_in_fp32, collect_stats, enable_gate, token_mask)
                    out_list.append((y, meta_out)); reports.append(stats)
                else:
                    out_list.append((payload, meta_out)); reports.append({})
            elif isinstance(payload, dict):
                payload_out = dict(payload)
                stats_dict = {}
                for k, v in list(payload_out.items()):
                    if torch.is_tensor(v) and _is_embedding_tensor(v, adapter.d_model):
                        y, stats = _apply_one_tensor(v, adapter, alpha, max_token_shift,
                                                     compute_in_fp32, collect_stats, enable_gate, token_mask)
                        payload_out[k] = y
                        stats_dict[k] = stats
                out_list.append((payload_out, meta_out)); reports.append(stats_dict)
            else:
                out_list.append(entry); reports.append({})
        else:
            out_list.append(entry); reports.append({})
    return out_list, reports

# -------------------- Probe & Compare (deep) --------------------

def _deep_probe(obj, path="root", out=None):
    if out is None:
        out = {}
    if torch.is_tensor(obj):
        if obj.ndim >= 2:
            out[path] = {
                "shape": list(obj.shape),
                "dtype": str(obj.dtype).replace("torch.", ""),
                "device": str(obj.device),
                "mean_token_norm": float(obj.norm(dim=-1).mean().item()),
            }
        else:
            out[path] = {
                "shape": list(obj.shape),
                "dtype": str(obj.dtype).replace("torch.", ""),
                "device": str(obj.device),
                "l2": float(obj.norm().item()),
            }
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _deep_probe(v, f"{path}.{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _deep_probe(v, f"{path}[{i}]", out)
    return out

def _deep_compare(before, after, path="root", out=None):
    if out is None:
        out = {}
    if torch.is_tensor(before) and torch.is_tensor(after) and before.shape == after.shape:
        d = (after - before)
        if d.ndim >= 2:
            dn = d.norm(dim=-1)
            out[path] = {
                "shape": list(d.shape),
                "mean_norm": float(dn.mean().item()),
                "p50_norm": float(dn.median().item()),
                "p90_norm": float(torch.quantile(dn.flatten(), 0.90).item()),
                "max_norm": float(dn.max().item()),
            }
        else:
            out[path] = {
                "shape": list(d.shape),
                "l2": float(d.norm().item()),
            }
        return out
    if isinstance(before, dict) and isinstance(after, dict):
        for k in set(before.keys()).intersection(after.keys()):
            _deep_compare(before[k], after[k], f"{path}.{k}", out)
        return out
    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        for i in range(min(len(before), len(after))):
            _deep_compare(before[i], after[i], f"{path}[{i}]", out)
        return out
    return out

# -------------------- Nodes --------------------

class LoadEmbDeltaAdapter:
    CATEGORY = "Conditioning/EmbDelta"
    FUNCTION = "load"
    RETURN_TYPES = ("EMBDELTA",)
    RETURN_NAMES = ("adapter",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "adapter_path": ("STRING", {"multiline": False, "default": "embdelta_adapter.pt"}),
        }}

    def load(self, adapter_path: str):
        bundle = _load_adapter(adapter_path)
        return (bundle,)

class ApplyEmbDeltaWANTextEmbeds:
    """
    Place between WanVideoTextEncode and WanVideoSampler.
    Uses explicit known keys; falls back to auto-detect if needed.
    """
    CATEGORY = "Conditioning/EmbDelta"
    FUNCTION = "apply"
    RETURN_TYPES = ("WANVIDEOTEXTEMBEDS", "STRING")
    RETURN_NAMES = ("text_embeds", "debug_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_embeds": ("WANVIDEOTEXTEMBEDS",),
                "adapter": ("EMBDELTA",),
                "enabled": ("BOOLEAN", {"default": True}),
                "strength_alpha": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.01}),
            },
            "optional": {
                "max_token_shift": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 100.0, "step": 0.01}),
                "use_ckpt_cap": ("BOOLEAN", {"default": True}),
                "apply_to_negative": ("BOOLEAN", {"default": False}),
                "apply_to_pooled": ("BOOLEAN", {"default": True}),
                "compute_in_fp32": ("BOOLEAN", {"default": True}),
                "enable_gate": ("BOOLEAN", {"default": True}),
                "token_mask": ("TENSOR",),  # optional, shape [..., L] or [B,L]
                "debug_print": ("BOOLEAN", {"default": True}),
                "debug_save_json": ("BOOLEAN", {"default": False}),
                "debug_save_dir": ("STRING", {"default": "temp/embdelta_logs"}),
                "force_auto_detect": ("BOOLEAN", {"default": False}),
            }
        }

    def apply(self, text_embeds: dict, adapter: AdapterBundle, enabled: bool,
              strength_alpha: float, max_token_shift: float = 0.75, use_ckpt_cap: bool = True,
              apply_to_negative: bool=False, apply_to_pooled: bool=True,
              compute_in_fp32: bool=True, enable_gate: bool=True,
              token_mask: torch.Tensor | None = None,
              debug_print: bool=True, debug_save_json: bool=False, debug_save_dir: str="temp/embdelta_logs",
              force_auto_detect: bool=False):
        if not enabled:
            report = {"enabled": False, "note": "Adapter bypassed."}
            return (text_embeds, json.dumps(report, indent=2))

        # choose cap
        cap_used = float(adapter.cap_from_ckpt) if (use_ckpt_cap and adapter.cap_from_ckpt is not None) else float(max_token_shift)

        # 1) Try explicit keys first
        exp_out, exp_rep, exp_mod = (text_embeds, {"positive": {}, "negative": {}}, 0)
        if not force_auto_detect:
            exp_out, exp_rep, exp_mod = _apply_to_wan_dict_explicit(
                text_embeds, adapter, strength_alpha, cap_used,
                apply_to_negative, apply_to_pooled,
                compute_in_fp32, True,
                enable_gate, token_mask
            )

        # 2) Fallback to deep auto-detect
        if force_auto_detect or exp_mod == 0:
            auto_rep = {"touched": []}
            out_auto, auto_mod = _deep_apply_auto(
                text_embeds, adapter, adapter.d_model, strength_alpha, cap_used,
                compute_in_fp32, True, "text_embeds", auto_rep, allow_negative=apply_to_negative,
                enable_gate=enable_gate, token_mask=token_mask
            )
            used = "auto"; final = out_auto; stats = {"explicit": exp_rep, "auto": auto_rep}; modified = auto_mod
        else:
            used = "explicit"; final = exp_out; stats = {"explicit": exp_rep, "auto": {"touched": []}}; modified = exp_mod

        model_dtype = str(next(adapter.model.parameters()).dtype).replace("torch.", "")
        report = {
            "enabled": True,
            "mode_used": used,
            "adapter_path": adapter.path,
            "d_model": adapter.d_model,
            "rank": adapter.rank,
            "cap_from_ckpt": adapter.cap_from_ckpt,
            "cap_used": cap_used,
            "strength_alpha": strength_alpha,
            "apply_to_negative": apply_to_negative,
            "apply_to_pooled": apply_to_pooled,
            "compute_in_fp32": compute_in_fp32,
            "enable_gate": enable_gate,
            "model_dtype": model_dtype,
            "modified_tensor_count": int(modified),
            "stats": stats,
            "top_level_keys": list(text_embeds.keys()) if isinstance(text_embeds, dict) else str(type(text_embeds)),
        }

        if debug_print:
            print("[EmbDelta] Apply (WAN) report:")
            print(json.dumps(report, indent=2))
        if debug_save_json:
            try:
                os.makedirs(debug_save_dir, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                p = os.path.join(debug_save_dir, f"embdelta_apply_wan_{ts}.json")
                with open(p, "w") as f:
                    json.dump(report, f, indent=2)
                print(f"[EmbDelta] Debug JSON saved to: {p}")
            except Exception as e:
                print(f"[EmbDelta] Failed to save debug JSON: {e}")

        return (final, json.dumps(report, indent=2))