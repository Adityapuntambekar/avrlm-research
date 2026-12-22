"""Per-layer operation and energy accounting for spiking networks (spec phase A1).

Why this exists: v1's profiler counted only the OUTPUT layer's spikes and
treated every neuron that did not fire as "a MAC avoided". That ignores the
hidden layers (where nearly all the work is), the T timesteps, and the fact
that the first layer receives real-valued input and therefore does full
multiply-accumulates at every timestep. This module counts what actually
happens, layer by layer, and compares it with the matched ANN twin (the same
layers run once, with ReLU instead of LIF).

Counting rules (per forward pass, reported per sample):
  * Synaptic layer (Conv1d / Conv2d / Linear) called T times.
      - Spiking (binary) input - detected as "every value is 0 or 1" on every
        timestep, so an analog input that happens to be all 0/1 is counted as spikes:  AC = sum_t nnz(input_t) * fan_out
        where fan_out = out_channels * kernel_area (1x1 conv: out_channels).
      - Analog input: MAC = sum_t dense_ops(layer)
        dense_ops = in_ch * out_ch * kernel_area * output_positions.
        If `cache_static_input` is set and the input is identical at every
        timestep, the product is computed once: MAC = dense_ops (reported
        separately as a legitimate optimisation).
  * Spiking neuron layer (snntorch Leaky): one membrane update per neuron per
    timestep, counted as one MAC (decay multiply + add).
  * ANN twin: dense_ops once per synaptic layer, all MACs.
  * Memory (simple, documented): one 32-bit weight read per synaptic op
    (MAC or AC) and one membrane read + one write per neuron per timestep.
    The ANN twin gets one weight read per MAC.

Energy constants (45 nm, 32-bit; Horowitz, ISSCC 2014):
  E_MAC = 4.6 pJ, E_AC = 0.9 pJ, E_SRAM32 = 5.0 pJ per 32-bit access to an
  8 KB SRAM (half of the 10 pJ quoted per 64-bit access).

Break-even firing rate for a spiking-input layer (operations + weight reads,
ignoring membrane costs, so the true break-even is lower):
  r* = (E_MAC + E_SRAM) / (T * (E_AC + E_SRAM))
A layer whose measured input firing rate is above r* would be cheaper as an ANN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

try:
    import snntorch as snn
    _SPIKING_TYPES = (snn.Leaky,)
except Exception:  # pragma: no cover - snntorch is a hard dependency of the repo
    _SPIKING_TYPES = ()

CONSTANTS = {
    "E_MAC_pJ": 4.6,
    "E_AC_pJ": 0.9,
    "E_SRAM32_pJ": 5.0,
    "source": "Horowitz, 'Computing's Energy Problem', IEEE ISSCC 2014 (45 nm, 32-bit); "
              "SRAM = half of 10 pJ per 64-bit 8 KB SRAM access",
}

# 8-bit deployment variant (same source, 45 nm): int8 weights and activations, int32 accumulators
# and membranes. MAC = 8-bit mult 0.2 + 32-bit add 0.1; AC = 32-bit add 0.1; weight read = 8 bits
# of the 10 pJ / 64-bit SRAM access; membrane read/write stays 32-bit (5.0 pJ). A neuron update
# (decay multiply + add on a 32-bit membrane) is priced as a 32-bit int mult + add (3.1 + 0.1),
# which is conservative for the SNN. Activation reads are not counted (as in the 32-bit model).
CONSTANTS_INT8 = dict(CONSTANTS, **{
    "E_MAC_pJ": 0.3, "E_AC_pJ": 0.1, "E_WEIGHT_READ_pJ": 1.25, "E_NEURON_pJ": 3.2,
    "source": "Horowitz ISSCC 2014 (45 nm): 8b mult 0.2, 32b add 0.1, 32b mult 3.1 pJ; "
              "SRAM 10 pJ per 64-bit 8 KB access (1.25 pJ per 8-bit weight, 5.0 pJ per 32-bit membrane word)",
})

_SYNAPTIC_TYPES = (nn.Conv1d, nn.Conv2d, nn.Linear)


def _kernel_area(m: nn.Module) -> int:
    if isinstance(m, nn.Linear):
        return 1
    return int(math.prod(m.kernel_size))


def _in_out(m: nn.Module):
    if isinstance(m, nn.Linear):
        return m.in_features, m.out_features
    return m.in_channels // m.groups, m.out_channels


MAX_SPIKE_LEVEL = 3   # multi-level spiking layers emit 0..3 spikes per timestep


def _is_binary(x: torch.Tensor) -> bool:
    """Spike input: every value is a spike count 0..MAX_SPIKE_LEVEL (0/1 for ordinary spikes)."""
    return bool(((x >= 0) & (x <= MAX_SPIKE_LEVEL) & (x == torch.round(x))).all())


def _count_scale(x: torch.Tensor, scales=()):
    """1.0 for spike counts (see _is_binary). For a tensor whose values are all c * s with integer
    c in 0..MAX_SPIKE_LEVEL and s one of `scales`, the learned steps of the model's own 2-bit
    activations (avrlm.models.twins.LSQAct): s, since such an input times W equals the counts c
    times (s W), an exact rewrite, so it costs c accumulates per value like a spike count. Only those
    exact steps are accepted, so an analog input is never mistaken for counts. None otherwise."""
    if _is_binary(x):
        return 1.0
    if not scales or not bool((x >= 0).all()):
        return None
    for s in scales:
        q = x / s
        if bool(((q - torch.round(q)).abs() <= 1e-3).all()) and float(q.max()) <= MAX_SPIKE_LEVEL + 1e-3:
            return s
    return None


@dataclass
class _LayerCalls:
    name: str
    kind: str  # "synaptic" or "neuron"
    module: nn.Module
    calls: list = field(default_factory=list)


class EnergyMeter:
    """Attach once to a model; every later forward pass is recorded.

    meter = EnergyMeter(model)          # registers hooks
    out = model(x)                       # normal forward
    report = meter.report()              # per-layer table + totals for that forward
    """

    def __init__(self, model: nn.Module, cache_static_input: bool = False, constants: dict | None = None):
        self.model = model
        self.cache_static_input = cache_static_input
        self.k = dict(CONSTANTS, **(constants or {}))
        # learned steps of 2-bit activations (LSQAct) in the model: their outputs are priced as counts
        self._scales = [float(m.scale) for m in model.modules() if type(m).__name__ == "LSQAct"]
        self._layers: list[_LayerCalls] = []
        self._handles = []
        self._batch = None
        self._handles.append(model.register_forward_pre_hook(self._on_model_start))
        for name, m in model.named_modules():
            if isinstance(m, _SYNAPTIC_TYPES):
                rec = _LayerCalls(name, "synaptic", m)
                self._layers.append(rec)
                self._handles.append(m.register_forward_hook(self._make_syn_hook(rec)))
            elif _SPIKING_TYPES and isinstance(m, _SPIKING_TYPES):
                rec = _LayerCalls(name, "neuron", m)
                self._layers.append(rec)
                self._handles.append(m.register_forward_hook(self._make_neuron_hook(rec)))
            elif hasattr(m, "count_macs"):      # parameter-free arithmetic, e.g. interpolation
                rec = _LayerCalls(name, "extra", m)
                self._layers.append(rec)
                self._handles.append(m.register_forward_hook(self._make_extra_hook(rec)))

    # ---------------- hooks ----------------
    def _on_model_start(self, _module, args):
        for rec in self._layers:
            rec.calls.clear()
        x = args[0] if args else None
        self._batch = int(x.shape[0]) if isinstance(x, torch.Tensor) and x.dim() > 0 else 1

    def _make_syn_hook(self, rec: _LayerCalls):
        def hook(m, inputs, output):
            x = inputs[0].detach()
            # output[0] is ONE sample: (C_out, L...) for conv, (out_features,) for linear
            out_positions = output[0].numel() // _in_out(m)[1]
            sc = _count_scale(x, self._scales)
            rec.calls.append({
                "nnz": int(torch.count_nonzero(x)),
                "spike_sum": float(x.sum()) / sc if sc else None,   # a count of c = c accumulates
                "numel": int(x.numel()),
                "binary": sc is not None,
                "out_positions": int(out_positions),
                "first_input": x if not rec.calls else None,
                "same_as_first": bool(rec.calls) and torch.equal(x, rec.calls[0]["first_input"]),
            })
        return hook

    def _make_neuron_hook(self, rec: _LayerCalls):
        def hook(m, inputs, output):
            spk = output[0] if isinstance(output, tuple) else output
            spk = spk.detach()
            rec.calls.append({"neurons": int(spk.numel()), "spikes": float(spk.sum())})
        return hook

    def _make_extra_hook(self, rec: _LayerCalls):
        def hook(m, inputs, output):
            rec.calls.append({"macs": int(m.count_macs(inputs, output))})
        return hook

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ---------------- report ----------------
    def report(self, constants: dict | None = None, weight_reads_per_op: float = 1.0,
               membrane_in_register: bool = False) -> dict:
        """Per-layer table + totals for the last forward. `constants` (e.g. CONSTANTS_INT8) prices
        the same counts with another energy table. Layers with count_macs (no weights) add their
        MACs per call to the SNN and once to the ANN twin, with one 32-bit operand read per MAC.
        `weight_reads_per_op` < 1 models weight reuse (e.g. 1/16: each fetched weight serves 16 ops);
        it scales the weight-read energy of both networks equally and nothing else.
        `membrane_in_register` (only valid at T=1): the membrane is reset every frame and used once,
        so it can stay in a register: no membrane SRAM reads/writes are priced (the neuron update
        itself still is). Default False = the conservative accounting (one read + one write per
        neuron per timestep). totals["parts_pJ"] splits both energies with memory into their terms."""
        B = max(self._batch or 1, 1)
        k = dict(self.k, **(constants or {}))
        e_wr = k.get("E_WEIGHT_READ_pJ", k["E_SRAM32_pJ"]) * weight_reads_per_op
        e_nu = k.get("E_NEURON_pJ", k["E_MAC_pJ"])
        extra = {"snn_mac": 0.0, "ann_mac": 0.0}
        nz_ops = 0.0
        layers = []
        T = max((len(r.calls) for r in self._layers if r.kind == "synaptic"), default=0)
        tot = {"snn_mac": 0.0, "snn_ac": 0.0, "snn_neuron_updates": 0.0, "snn_weight_reads": 0.0,
               "snn_membrane_accesses": 0.0, "ann_mac": 0.0}
        for rec in self._layers:
            if not rec.calls:
                continue
            if rec.kind == "extra":
                snn_m = sum(c["macs"] for c in rec.calls) / B
                ann_m = rec.calls[0]["macs"] / B
                layers.append({"layer": rec.name, "type": type(rec.module).__name__, "timesteps": len(rec.calls),
                               "input": "parameter-free MACs", "snn_mac": snn_m, "snn_ac": 0.0, "ann_mac": ann_m})
                extra["snn_mac"] += snn_m
                extra["ann_mac"] += ann_m
                continue
            if rec.kind == "synaptic":
                m = rec.module
                cin, cout = _in_out(m)
                ka = _kernel_area(m)
                c0 = rec.calls[0]
                dense = cin * cout * ka * c0["out_positions"]  # per sample, one timestep
                binary = all(c["binary"] for c in rec.calls)
                static = all(c["same_as_first"] for c in rec.calls[1:]) if len(rec.calls) > 1 else True
                if binary:
                    ac = sum(c["spike_sum"] for c in rec.calls) * cout * ka / B
                    mac = 0.0
                    rate = sum(c["spike_sum"] for c in rec.calls) / max(sum(c["numel"] for c in rec.calls), 1)
                else:
                    ac = 0.0
                    mac = dense * (1 if (self.cache_static_input and static) else len(rec.calls))
                    rate = None
                r_star = (k["E_MAC_pJ"] + e_wr) / (len(rec.calls) * (k["E_AC_pJ"] + e_wr))
                layers.append({
                    "layer": rec.name, "type": type(m).__name__, "timesteps": len(rec.calls),
                    "input": "spikes" if binary else ("analog, static" if static else "analog"),
                    "input_firing_rate": rate, "break_even_rate": r_star if binary else None,
                    "snn_mac": mac, "snn_ac": ac, "ann_mac": dense,
                    "cached_static_input": bool(not binary and self.cache_static_input and static),
                })
                tot["snn_mac"] += mac
                tot["snn_ac"] += ac
                tot["snn_weight_reads"] += mac + ac
                tot["ann_mac"] += dense
                # synaptic ops whose input is non-zero, every call (for an ANN run at T=1: the MACs a
                # zero-skipping accelerator would do; not used in any energy formula above)
                nz_ops += sum(c["nnz"] for c in rec.calls) * cout * ka / B
            else:
                updates = sum(c["neurons"] for c in rec.calls) / B
                rate = sum(c["spikes"] for c in rec.calls) / max(sum(c["neurons"] for c in rec.calls), 1)
                layers.append({"layer": rec.name, "type": type(rec.module).__name__, "timesteps": len(rec.calls),
                               "neuron_updates": updates, "output_firing_rate": rate})
                tot["snn_neuron_updates"] += updates
                tot["snn_membrane_accesses"] += 2 * updates

        if membrane_in_register and T > 1:
            raise ValueError("membrane_in_register is only valid at T=1 (the membrane carries over between timesteps)")
        e_mem_word = 0.0 if membrane_in_register else k["E_SRAM32_pJ"]
        parts_snn = {"mac": tot["snn_mac"] * k["E_MAC_pJ"], "ac": tot["snn_ac"] * k["E_AC_pJ"],
                     "neuron_update": tot["snn_neuron_updates"] * e_nu,
                     "weight_reads": e_wr * tot["snn_weight_reads"],
                     "membrane_sram": e_mem_word * tot["snn_membrane_accesses"],
                     "parameter_free": extra["snn_mac"] * (k["E_MAC_pJ"] + k["E_SRAM32_pJ"])}
        parts_ann = {"mac": tot["ann_mac"] * k["E_MAC_pJ"], "weight_reads": e_wr * tot["ann_mac"],
                     "parameter_free": extra["ann_mac"] * (k["E_MAC_pJ"] + k["E_SRAM32_pJ"])}
        e_snn_ops = (tot["snn_mac"] * k["E_MAC_pJ"] + tot["snn_neuron_updates"] * e_nu + tot["snn_ac"] * k["E_AC_pJ"]
                     + extra["snn_mac"] * k["E_MAC_pJ"])
        e_snn_mem = (e_snn_ops + e_wr * tot["snn_weight_reads"] + e_mem_word * tot["snn_membrane_accesses"]
                     + k["E_SRAM32_pJ"] * extra["snn_mac"])
        e_ann_ops = (tot["ann_mac"] + extra["ann_mac"]) * k["E_MAC_pJ"]
        e_ann_mem = e_ann_ops + e_wr * tot["ann_mac"] + k["E_SRAM32_pJ"] * extra["ann_mac"]
        tot["parts_pJ"] = {"snn": parts_snn, "ann": parts_ann}
        tot["membrane_in_register"] = bool(membrane_in_register)
        tot["snn_mac_parameter_free"] = extra["snn_mac"]
        tot["nonzero_input_ops"] = nz_ops
        tot["ann_mac_parameter_free"] = extra["ann_mac"]
        hidden = [l for l in layers if "output_firing_rate" in l]
        totals = dict(tot, timesteps=T,
                      snn_energy_ops_pJ=e_snn_ops, snn_energy_mem_pJ=e_snn_mem,
                      ann_energy_ops_pJ=e_ann_ops, ann_energy_mem_pJ=e_ann_mem,
                      snn_over_ann_ops=e_snn_ops / e_ann_ops if e_ann_ops else None,
                      snn_over_ann_mem=e_snn_mem / e_ann_mem if e_ann_mem else None,
                      mean_firing_rate=(sum(l["output_firing_rate"] for l in hidden) / len(hidden)) if hidden else None)
        return {"per_sample": True, "batch_size": B, "constants": k, "layers": layers, "totals": totals}
