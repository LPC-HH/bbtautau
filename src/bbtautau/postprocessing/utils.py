"""
General utilities for postprocessing.

Authors: Raghav Kansal, Ludovico Mori
"""

from __future__ import annotations

import copy
import dataclasses
import re
import warnings
from collections.abc import Iterable
from pathlib import Path

import hist
import numpy as np
import pandas as pd
import vector
from boostedhh import utils
from boostedhh.hh_vars import data_key
from boostedhh.utils import PAD_VAL, Sample, ShapeVar
from hist import Hist
from joblib import Parallel, delayed

from bbtautau.HLTs import HLTs
from bbtautau.postprocessing import Samples
from bbtautau.postprocessing.bbtautau_types import Channel, LoadedSample
from bbtautau.postprocessing.bdt_utils import (
    DATASET_ID_COLUMN,
    compute_or_load_bdt_preds,
    dataset_id,
)
from bbtautau.postprocessing.Samples import CHANNELS
from bbtautau.userConfig import (
    APPLY_BB_JMSR,
    BDT_EVAL_DIR,
    DATA_PATHS,
    LEPTON_CONE_DR,
    MODEL_DIR,
    TRIGGER_MATCH_LEG2,
)

base_filters_default = [
    [
        ("('ak8FatJetPt', '0')", ">=", 250),
        ("('ak8FatJetPNetmassLegacy', '0')", ">=", 50),
        ("('ak8FatJetPt', '1')", ">=", 200),
        # ("('ak8FatJetMsd', '0')", ">=", msd_cut),
        # ("('ak8FatJetMsd', '1')", ">=", msd_cut),
        # ("('ak8FatJetPNetXbb', '0')", ">=", 0.8),
    ]
]


def concatenate_loaded_samples(
    loaded_samples: list[LoadedSample], out_sample: Sample = None
) -> LoadedSample:
    """Concatenate multiple LoadedSample objects. Checks if the Samples are the same, or raises an error."""

    # check if the samples are the same
    if out_sample is None and not all(
        ls.sample.label == loaded_samples[0].sample.label for ls in loaded_samples
    ):
        raise ValueError(
            "Samples are not all the same, need to indicate the Sample object for the output"
        )

    # check if the masks exist
    if not all(ls.bb_mask is not None for ls in loaded_samples):
        raise ValueError("bb_masks are not set for some samples")
    if not all(ls.tt_mask is not None for ls in loaded_samples):
        raise ValueError("tt_masks are not set for some samples")

    new_events = pd.concat([ls.events for ls in loaded_samples])
    new_bb_mask = np.concatenate([ls.bb_mask for ls in loaded_samples])
    new_tt_mask = np.concatenate([ls.tt_mask for ls in loaded_samples])

    return LoadedSample(
        sample=out_sample if out_sample is not None else loaded_samples[0].sample,
        events=new_events,
        bb_mask=new_bb_mask,
        tt_mask=new_tt_mask,
    )


def concatenate_years(
    events_dict: dict[str, dict[str, LoadedSample]], years: list[str] = None
) -> dict[str, dict[str, LoadedSample]]:
    """Collapse typical events_dict[year][sample] = LoadedSample into events_dict[sample] = LoadedSample."""

    if years is None:
        years = list(events_dict.keys())

    # Check that all years have the same set of samples
    sample_sets = [set(events_dict[year].keys()) for year in years]
    first_set = sample_sets[0]
    for i, sset in enumerate(sample_sets[1:], 1):
        if sset != first_set:
            raise ValueError(
                f"Sample sets differ between years: {years[0]} has {first_set}, {years[i]} has {sset}"
            )

    new_events_dict = {}

    # Get all sample keys (can take from any year)
    all_samples = list(sample_sets[0])

    for sample in all_samples:
        loaded_samples = []
        for year in years:
            loaded_samples.append(events_dict[year][sample])
        new_events_dict[sample] = concatenate_loaded_samples(loaded_samples)

    return new_events_dict


def extract_base_signal_key(sig_key_with_channel: str) -> str:
    """Extract base signal key from signal key with channel suffix.

    Examples:
        "ggfbbtthh" -> "ggfbbtt"
        "vbfbbtthm" -> "vbfbbtt"
    """
    # Check longer names first so "vbfbbtt-k2v0hh" doesn't match "vbfbbtt"
    for base_sig in [
        "ggfbbtt-kl5p00",
        "ggfbbtt-kl2p45",
        "ggfbbtt-kl0p00",
        "ggfbbtt",
        "vbfbbtt-kvm1p6-k2v2p72-klm1p36",
        "vbfbbtt-kvm0p962-k2v0p959-klm1p43",
        "vbfbbtt-kvm0p758-k2v1p44-klm19p3",
        "vbfbbtt-kv1p74-k2v1p37-kl14p4",
        "vbfbbtt-k2v0",
        "vbfbbtt",
    ]:
        if sig_key_with_channel.startswith(base_sig):
            return base_sig
    # If no match, assume it's already a base key
    return sig_key_with_channel


def base_filter(test_mode: bool = False):
    """
    Returns per-sample-type kinematic filter lists (fat-jet pT, mass, …) for load_sample.
    """

    base_filters = copy.deepcopy(base_filters_default)
    if test_mode:
        for i in range(len(base_filters)):
            base_filters[i] += [
                ("('ak8FatJetPhi', '0')", ">=", 2.9),
                # ("('ak8FatJetParTXbbvsQCD', '0')", ">=", 0.7),
            ]

    return {"data": base_filters, "signal": base_filters, "bg": base_filters}


def bb_filters(
    in_filters: dict[str, list[tuple]] = None, num_fatjets: int = 3, bb_cut: float = 0.3
):
    """
    0.3 corresponds to roughly, 85% signal efficiency, 2% QCD efficiency (pT: 250-400, mSD:0-250, mRegLegacy:40-250)
    """
    if in_filters is None:
        in_filters = base_filter()

    filters = {}
    for dtype, ifilters_bydtype in in_filters.items():
        filters[dtype] = [
            ifilter + [(f"('ak8FatJetParTXbbvsQCDTop', '{n}')", ">=", bb_cut)]
            for n in range(num_fatjets)
            for ifilter in ifilters_bydtype
        ]

    return filters


def tt_filters(
    channel: Channel = None,
    in_filters: dict[str, list[tuple]] = None,
    num_fatjets: int = 3,
    tt_cut: float = 0.1,
    qcd_only: bool = True,
    agnostic: bool = True,
):
    if in_filters is None:
        in_filters = base_filter()

    filters = {}

    bkgstr = "QCD" if qcd_only else "QCDTop"

    # Agnostic selection: at least one jet with ParT score in any channel is required. Note that cannot sum scores together at this stage.
    if channel is None or agnostic:
        for dtype, ifilters_bydtype in in_filters.items():
            filters[dtype] = [
                ifilter + [(f"('ak8FatJetParTX{ch.tagger_label}vs{bkgstr}', '{n}')", ">=", tt_cut)]
                for n in range(num_fatjets)
                for ifilter in ifilters_bydtype
                for ch in CHANNELS.values()
            ]
    else:
        for dtype, ifilters_bydtype in in_filters.items():
            filters[dtype] = [
                ifilter
                + [(f"('ak8FatJetParTX{channel.tagger_label}vs{bkgstr}', '{n}')", ">=", tt_cut)]
                for n in range(num_fatjets)
                for ifilter in ifilters_bydtype
            ]

    return filters


def _normalize_hlts_channels(
    channels: Channel | Iterable[Channel] | None,
) -> list[Channel] | None:
    """Single channel or iterable → list; ``None`` stays ``None``."""
    if channels is None:
        return None
    if isinstance(channels, Channel):
        return [channels]
    return list(channels)


def get_columns(
    year: str,
    *,
    hlts_channels: Channel | Iterable[Channel] | None = None,
    legacy_taggers: bool = True,
    ParT_taggers: bool = True,
    leptons: bool = True,
    other: bool = True,
    lowercase_jetaway: bool = False,
    vbf: bool = True,
    all_hlts: bool = False,
    gen_leptons=False,
    trig_match=False,
):
    """
    Build per-sample-type column lists for :func:`load_samples`.

    Parameters
    ----------
    hlts_channels
        If set, add HLT decision branches for the union of ``ch.menu_triggers(...)`` over these
        physics channels (one :class:`Channel` or several) -- i.e. just the analysis menu paths.
        MC vs data trigger lists are handled like the former single-channel case. If ``None``,
        no per-path HLT columns are added. Ignored when ``all_hlts=True``.
    all_hlts
        If True, load *every* HLT path in the :class:`~bbtautau.HLTs.HLTs` study registry for the
        year (data/MC split via ``check_year``), regardless of ``hlts_channels``. Used by the
        trigger study, which inspects all trigger classes. Cheap since the study loads signal only.
        This also covers the Parking paths, so no special-casing is needed for them.
    """

    hlts_ch_list = _normalize_hlts_channels(hlts_channels)

    columns_data = [
        ("weight", 1),
        ("ak8FatJetPt", 3),
        ("ak8FatJetEta", 3),
        ("ak8FatJetPhi", 3),
        ("ak8FatJetTau3OverTau2", 3),
        ("ak4JetPt", 3),
        ("ak4JetEta", 3),
        ("ak4JetPhi", 3),
        ("ak4JetMass", 3),
    ]
    if lowercase_jetaway:
        columns_data += [
            ("ak4JetAwayPt", 2),
            ("ak4JetAwayEta", 2),
            ("ak4JetAwayPhi", 2),
            ("ak4JetAwayMass", 2),
        ]
    else:
        columns_data += [
            ("AK4JetAwayPt", 2),
            ("AK4JetAwayEta", 2),
            ("AK4JetAwayPhi", 2),
            ("AK4JetAwayMass", 2),
        ]

    # common columns
    if legacy_taggers:
        columns_data += [
            ("ak8FatJetPNetXbbLegacy", 3),
            ("ak8FatJetPNetQCDLegacy", 3),
            ("ak8FatJetPNetmassLegacy", 3),
            ("ak8FatJetParTmassResApplied", 3),
            ("ak8FatJetParTmassVisApplied", 3),
            ("ak8FatJetCAglobalParT_massVisApplied_with_delta_axis_merged", 3),
            ("ak8FatJetMsd", 3),
            ("ak8FatJetCAglobalParT_massVisApplied", 3),  # old CA mass, BDT input until retraining
        ]

    if ParT_taggers:
        # 2024 skim doesn't have these fine-grained raw sub-branches (verified 2026-08-18);
        # everything else raw (Xbb, QCD, Top, Xtauhtau*) is present.
        missing_2024_raw = (
            {"QCD0HF", "QCD1HF", "QCD2HF", "TopW", "TopbW"} if year == "2024" else set()
        )
        for branch in (
            [
                f"ak8FatJetParT{key}"
                for key in Samples.qcdouts + Samples.topouts + Samples.sigouts
                if key not in missing_2024_raw
            ]
            + [
                f"ak8FatJetParT{key}vsQCD" for key in Samples.sigouts
            ]  # remove exception in muon channel, was only necessary in old ntuples
            + [f"ak8FatJetParT{key}vsQCDTop" for key in Samples.sigouts]
        ):
            columns_data.append((branch, 3))

    if leptons:
        columns_data += [
            ("ElectronPt", 2),
            ("ElectronEta", 2),
            ("ElectronPhi", 2),
            ("Electroncharge", 2),
            ("ElectronMass", 2),
            ("MuonPt", 2),
            ("MuonEta", 2),
            ("MuonPhi", 2),
            ("Muoncharge", 2),
            ("MuonMass", 2),
            ("TauPt", 2),  # ditau trigger SF
        ]

    if vbf:
        columns_data += [
            ("VBFJetPt", 2),
            ("VBFJetEta", 2),
            ("VBFJetPhi", 2),
            ("VBFJetMass", 2),
        ]

    if trig_match or TRIGGER_MATCH_LEG2:  # leg-2 match flags, one per stored lepton/tau slot
        columns_data += [(col, 2) for col in LEG2_MATCH_COLS.values()]
        # TODO after the re-skim: add (DITAU_L1PT_COL, 2) here (leg2_match_masks applies the ditau
        # L1 pT cut only if the column is loaded; the systematics loader reads all columns)

    if trig_match:
        columns_data += [
            ("TriggerObjectMatched_ak8FatJet0", 4),
            ("TriggerObjectMatched_ak8FatJet1", 4),
            ("TriggerObjectPt", 4),
            ("TriggerObjectEta", 4),
            ("TriggerObjectPhi", 4),
            ("TriggerObjectBit", 4),
        ]

    if other:
        columns_data += [
            ("nFatJets", 1),
            ("METPt", 1),
            ("METPhi", 1),
            ("METsignificance", 1),
            ("ht", 1),
            ("nElectrons", 1),
            ("nMuons", 1),
            ("nTaus", 1),
            ("nBoostedTaus", 1),
            ("run", 1),
            ("event", 1),
            ("luminosityBlock", 1),
        ]
    columns_mc = copy.deepcopy(columns_data)
    if leptons:  # tau ID SF of the ditau trigger leg (corrections._leg2_effs), MC only
        columns_mc += [(f"TauVSjetSF{sfx}", 2) for sfx in ("", "Up", "Down")]

    if all_hlts:
        # Trigger-study mode: load every HLT path in the registry for this year
        # (includes Parking). Data/MC split handled by check_year.
        hlt_data = sorted(HLTs.hlt_list(as_str=True, data_only=True)[year])
        hlt_mc = sorted(HLTs.hlt_list(as_str=True, mc_only=True)[year])
        for branch in hlt_data:
            columns_data.append((branch, 1))
        for branch in hlt_mc:
            columns_mc.append((branch, 1))
    elif hlts_ch_list is not None:
        hlt_data = sorted(
            {hlt for ch in hlts_ch_list for hlt in ch.menu_triggers(year, data_only=True)}
        )
        hlt_mc = sorted(
            {hlt for ch in hlts_ch_list for hlt in ch.menu_triggers(year, mc_only=True)}
        )
        for branch in hlt_data:
            columns_data.append((branch, 1))
        for branch in hlt_mc:
            columns_mc.append((branch, 1))

    # signal-only columns
    columns_signal = copy.deepcopy(columns_mc)

    columns_signal += [
        ("GenTauhh", 1),
        ("GenTauhm", 1),
        ("GenTauhe", 1),
        ("GenHiggsEta", 2),
        ("GenHiggsPhi", 2),
        ("GenHiggsPt", 2),
        ("GenHiggsMass", 2),
        ("GenHiggsChildren", 2),
    ]

    if gen_leptons:
        columns_signal += [
            ("GenTauLepEta", 2),
            ("GenTauLepPhi", 2),
            ("GenTauLepMass", 2),
            ("GenTauLepPt", 2),
            ("GenTauLepId", 2),
            ("GenTauDecay", 2),
            ("GenTauNProng", 2),
        ]

    columns = {
        "data": utils.format_columns(columns_data),
        "signal": utils.format_columns(columns_signal),
        "bg": utils.format_columns(columns_mc),
    }

    return columns


# ---------------------------------------------------------------------------------------------
# Stitching of the open-ended 2024 V->qq samples (method: HH4b 0b1c94f, PtqqStitch(mode="range")).
#
# The 2024 (Summer24, NanoAOD v15) {W,Z}to2Q-2Jets_PTQQ-X samples are generated with LHE V pT > X
# and NO upper edge, so they overlap; summing them double counts V->qq above 200 GeV. (2022-2023
# have closed PTQQ-XtoY bins and are not touched.) Here each sample keeps only the events with
# LHE V pT (GenVLHEPt) in its own range [X, next threshold) (the highest: >= X), and is normalised
# to sigma_X x f, f = its fraction of generated events (sum of genWeight) in that range, using the
# skimmer's per-LHE-V-pT-bin totals (bbtautauSkimmer.lhevpt_totals, over all generated events).
#
# After boostedhh's _normalize_weights, the events of the range sum to sigma_X L F, with
# F = sum_range np_nominal_lhevpt / np_nominal (np includes pileup/PS weights, so F != f), hence
# the weights are multiplied by f / F. A norm-preserving variation s normalised by its own total
# np_s gets f / F_s (F_s from np_s_lhevpt), so it keeps the same normalisation as the nominal.
#
# Wto2Q-2Jets_PTQQ-600 (2024) is not used (range None: all its events are dropped): it was
# generated with the LHE V pT filter at 400 GeV, not 600 (INVALID in DAS, as found in HH4b; here
# 49% of its generated events have LHE V pT in [400, 600)). W above 400 GeV comes from W-400 alone.
# ---------------------------------------------------------------------------------------------
PTQQ_STITCH_RANGES = {
    "2024": {
        "Wto2Q-2Jets_PTQQ-100": (100.0, 200.0),
        "Wto2Q-2Jets_PTQQ-200": (200.0, 400.0),
        "Wto2Q-2Jets_PTQQ-400": (400.0, np.inf),
        "Wto2Q-2Jets_PTQQ-600": None,
        "Zto2Q-2Jets_PTQQ-100": (100.0, 200.0),
        "Zto2Q-2Jets_PTQQ-200": (200.0, 400.0),
        "Zto2Q-2Jets_PTQQ-400": (400.0, 600.0),
        "Zto2Q-2Jets_PTQQ-600": (600.0, np.inf),
    }
}
LHEVPT_EDGES = np.arange(0.0, 2001.0, 10.0)  # = bbtautauSkimmer.LHEVPT_EDGES
LHEVPT_COLUMN = "GenVLHEPt"


def needs_ptqq_stitch(year: str, dataset: str) -> bool:
    return dataset in PTQQ_STITCH_RANGES.get(year, {})


def apply_ptqq_stitch(
    events: pd.DataFrame, year: str, dataset: str, totals: dict, own_total: Iterable[str] = ()
) -> pd.DataFrame:
    """Range stitch of one open-ended 2024 PTQQ sample (see the comment above); a no-op for any
    other dataset. Call after boostedhh's ``_normalize_weights``. ``own_total``: the variation
    labels (e.g. "pileupUp") that ``_normalize_weights`` divided by their own np_<label>.
    Returns the events in the sample's LHE V pT range, with rescaled weights."""
    if not needs_ptqq_stitch(year, dataset):
        return events
    if PTQQ_STITCH_RANGES[year][dataset] is None:
        print(f"PTQQ stitch {year} {dataset}: sample not used, all its events dropped")
        return events.iloc[:0]
    lo, hi = PTQQ_STITCH_RANGES[year][dataset]

    # totals bins: [0] underflow, [k] = [edges[k-1], edges[k]), [-1] overflow (>= 2000)
    k_lo = int(np.searchsorted(LHEVPT_EDGES, lo, side="right"))
    k_hi = (
        len(LHEVPT_EDGES) + 1 if np.isinf(hi) else int(np.searchsorted(LHEVPT_EDGES, hi, "right"))
    )
    if "genweight_lhevpt" not in totals:
        raise ValueError(f"{dataset}: no per-LHE-V-pT-bin totals in the pickles, cannot stitch")
    gen = np.asarray(totals["genweight_lhevpt"], dtype=np.float64)
    f = gen[k_lo:k_hi].sum() / gen.sum()

    factor = {}
    for label in ["nominal", *own_total]:
        per_bin = np.asarray(totals[f"np_{label}_lhevpt"], dtype=np.float64)
        factor[label] = f / (per_bin[k_lo:k_hi].sum() / totals[f"np_{label}"])

    v = events[LHEVPT_COLUMN].to_numpy().reshape(len(events), -1)[:, 0]
    events = events.loc[(v >= lo) & (v < hi)].reset_index(drop=True)

    # every xsec-scaled weight column (not the unscaled "weight_noxsec"/"weight_nonorm" checks)
    for col in events.columns.get_level_values(0).unique():
        if col in {"weight", "finalWeight"} or (
            col.startswith("weight_") and "noxsec" not in col and "nonorm" not in col
        ):
            label = col.removeprefix("weight_")
            events[col] = events[col].to_numpy() * factor.get(label, factor["nominal"])

    print(
        f"PTQQ stitch {year} {dataset}: LHE V pT [{lo:g}, {hi:g}), f={f:.4g}, "
        f"factor={factor['nominal']:.4g}, {len(events)} events kept"
    )
    return events


# 2022-2023 W->qq PTQQ: the XSDB cross sections used at skim time (boostedhh xsecs.py) are 2x the
# physical ones, because the MadGraph cards list each W charge twice (HH4b commit 0b1c94f). Seen
# here too: the 2022 bins sum to ~2.05x the 2024 W->qq cross section above the same V pT. Applied
# at load time (the skims are not changed); to re-check if the samples/gridpacks get fixed.
W_XSEC_FIX_YEARS = ("2022", "2022EE", "2023", "2023BPix")
W_XSEC_FIX_FACTOR = 0.5


def apply_w_xsec_correction(events: pd.DataFrame, year: str, dataset: str) -> pd.DataFrame:
    """Scale the xsec-normalised weights of 2022-2023 Wto2Q-2Jets_PTQQ-* by W_XSEC_FIX_FACTOR."""
    if year not in W_XSEC_FIX_YEARS or not dataset.startswith("Wto2Q-2Jets_PTQQ-"):
        return events
    # same columns as apply_ptqq_stitch: every xsec-scaled weight, not weight_noxsec / weight_nonorm
    for col in events.columns.get_level_values(0).unique():
        if col in {"weight", "finalWeight"} or (
            col.startswith("weight_") and "noxsec" not in col and "nonorm" not in col
        ):
            events[col] = events[col] * W_XSEC_FIX_FACTOR
    return events


def _own_total_labels(events: pd.DataFrame, weight_shifts) -> list[str]:
    """Variations that boostedhh's ``_normalize_weights`` divides by their own np_<label>."""
    if not weight_shifts:
        return []
    return [
        wvar + shift
        for wvar in weight_shifts
        if f"weight_{wvar}Up" in events and wvar in utils.norm_preserving_weights
        for shift in ["Up", "Down"]
    ]


def load_sample_with_dataset_id(
    sample: Sample,
    year: str,
    paths: dict[str],
    filters: list = None,
) -> pd.DataFrame | None:
    """``boostedhh.utils.load_sample``, plus a per-event column ``bdt_utils.DATASET_ID_COLUMN``
    identifying the dataset directory each event comes from (``bdt_utils.dataset_id``; part of
    the BDT event identifiers, since (luminosityBlock, event) repeat across MC datasets).

    Loads the datasets matched by ``sample`` one at a time, in the order and from the path that
    ``load_sample`` uses, so the events are the same as ``load_sample(sample, ...)``.
    """
    if sample.isData:
        sample_paths = paths["data"]
    elif sample.isSignal:
        sample_paths = paths["signal"]
    else:
        sample_paths = paths["bg"]
    if not isinstance(sample_paths, list):
        sample_paths = [sample_paths]

    # same directory search as load_sample: the first path with a matching dataset
    datasets = []
    for sp in sample_paths:
        datasets = [
            d.name for d in (Path(sp) / year).iterdir() if sample.get_selector(year).match(d.name)
        ]
        if datasets:
            break

    events_list = []
    for dataset in datasets:
        single = dataclasses.replace(sample, selector=f"^{re.escape(dataset)}$")
        stitch = needs_ptqq_stitch(year, dataset) and not sample.isData
        extra_col = utils.format_columns([(LHEVPT_COLUMN, 1)])
        if stitch and single.load_columns is not None and extra_col[0] not in single.load_columns:
            # the stitch needs the LHE V pT; loaded for this dataset only, dropped afterwards
            single.load_columns = single.load_columns + extra_col
        else:
            extra_col = []
        events = utils.load_sample(single, year, paths, filters)
        if events is None:
            continue
        if stitch:
            totals = utils.get_pickles(Path(sp) / year / dataset / "pickles", year, dataset)
            own_total = _own_total_labels(
                events, single.weight_shifts if single.variations else None
            )
            events = apply_ptqq_stitch(events, year, dataset, totals["totals"], own_total)
            if extra_col:
                events = events.drop(columns=LHEVPT_COLUMN, level=0)
        if not sample.isData:
            events = apply_w_xsec_correction(events, year, dataset)
        events[DATASET_ID_COLUMN] = dataset_id(year, dataset)
        events_list.append(events)

    return pd.concat(events_list) if events_list else None


def load_samples(
    year: str,
    paths: dict[str],
    signals: list[str],
    channels: list[Channel],
    samples: dict[str, Sample] = None,
    additional_samples: dict[str, Sample] = None,
    restrict_data_to_channel: bool = True,
    filters_dict: dict[str, list[list[tuple]]] = None,
    load_columns: dict[str, list[tuple]] = None,
    load_bgs: bool = False,
    load_data: bool = True,
    loaded_samples: bool = True,
    multithread: bool = True,
    loader_n_jobs: int | None = None,
    restrict_signal_to_channel_gen: bool = True,
    split_signals_by_channel: bool = True,
    load_systematics: bool = False,
    weight_sources: tuple = (),
    background_keys: Iterable[str] | None = None,
    defer_systematic_filters: bool = False,
    skip_empty_mc_subsamples: bool = False,
) -> dict[str, LoadedSample | pd.DataFrame]:
    """
    Loads and preprocesses physics event samples for a given year and analysis channel.

    This function is designed to flexibly load datasets for different physics samples (signal, background, data)
    according to user-specified filters, columns, and channel restrictions. It supports returning results either
    as plain DataFrames (legacy behavior) or as `LoadedSample` objects for enhanced data encapsulation.

    Parameters
    ----------
    year : str
        The data-taking year for which to load the samples (e.g., "2018").
    channels : list[Channel]
        The analysis channel definition, containing metadata and configuration. Indicates which signal channel samples are desired in the output. Can affect the data loading if restrict_data_to_channel is True.
    paths : dict[str]
        Dictionary mapping sample names to input file paths. First level keys are "data", "signal", "bg". Second level keys are years.
    samples : dict[str, Sample], optional
        Dictionary of sample objects to load. If None, uses the default `Samples.SAMPLES`. If samples are provided, the flags load_bgs, load_data, restrict_data_to_channel are ignored.
    additional_samples : dict[str, Sample], optional
        Dictionary of additional samples to load, without overriding the default samples. Useful when not using `samples` arg, and taking channel-specific samples from `CHANNELS`.
    restrict_data_to_channel : bool, optional
        If True, loads only the data samples of the specified channels (the union over them;
        default: True). Practical to be used without providing samples.
    filters_dict : dict[str, list[list[tuple]]], optional
        Dictionary of filter definitions to be applied per sample type. If not provided or not a dictionary, no filters are applied.
    load_columns : dict[str, list[tuple]], optional
        Specifies which columns to load for each sample type. If provided, limits data loading to these columns.
    load_bgs : bool, optional
        If True, includes background samples in the loading process (default: False).
    load_data : bool, optional
        If True, includes data samples in the loading process (default: True).
    load_just_ggf : bool, optional
        If True, loads only the "ggf" signal samples, excluding "vbf" (default: False). Used for specialized studies.
    loaded_samples : bool, optional
        If True, returns results as `LoadedSample` objects. If False, returns plain DataFrames (deprecated).
    restrict_signal_to_channel_gen : bool, optional
        If True (default), each `f"{signal}{channel.key}"` sample is restricted to events whose
        gen-truth tau decay mode matches that channel (`GenTau{channel.key}`) -- the historical
        behavior, appropriate for tagger training/characterization against ground truth (e.g.
        `bdt.py`, ROC studies). If False, each `f"{signal}{channel.key}"` sample instead gets the
        *full*, unsplit signal sample (all decay modes), so that channel membership is determined
        purely by reco-level selection + cross-channel vetoes downstream -- same treatment as
        data/background. Used by the final-template and sensitivity-optimization paths
        (`postprocessing.py`, `SensitivityStudy.py`) to avoid losing/hiding signal that migrates
        across channels at reco level. See untracked_utils channel migration diagnostic notebook.
    split_signals_by_channel : bool, optional
        If True (default), each signal is copied per channel as `f"{signal}{channel.key}"` (see
        `restrict_signal_to_channel_gen`). If False, each signal is kept once, unsplit, under its
        own key (moved to the end of the dict, where the per-channel copies would be); used by
        `load_data_all_channels`, with `split_channel` making the per-channel copies later.

    Returns
    -------
    dict[str, LoadedSample | pd.DataFrame]
        Dictionary mapping sample names (or signal-channel keys) to either `LoadedSample` objects
        or pandas DataFrames, depending on `loaded_samples`.

    Notes
    -----
    - **Deprecation warning:** The legacy DataFrame-based output (when `loaded_samples=False`) is deprecated and will be removed in the future. It is recommended to use `LoadedSample` outputs for better compatibility.
    - If filtering or column selection is not provided, the function loads all available data for the relevant samples.
    - When `restrict_to_channel` is True, only channel-specific samples are loaded.
    - The function automatically adjusts for specific study types, such as restricting to GGF-only signals.
    - Signal samples are remapped by channel at the end of the function for downstream compatibility.


    """

    # Legacy check from when samples was a single channel
    if not isinstance(channels, list):
        warnings.warn(
            "Deprecation warning: Should switch to using a list of channels in the future!",
            stacklevel=1,
        )
        channels = [channels]

    if not loaded_samples:
        warnings.warn(
            "Deprecation warning: Should switch to using the LoadedSample class in the future, by setting loaded_samples=True!",
            stacklevel=1,
        )

    if not isinstance(filters_dict, dict):
        print("Warning: filters_dict is not a dictionary. Not applying filters.")
        filters_dict = None

    events_dict = {}

    if samples is None:
        samples = Samples.SAMPLES.copy()

        if not load_bgs or background_keys is not None:
            keep = set(background_keys or ()) if load_bgs else set()
            for key in set(Samples.BGS) - keep:
                samples.pop(key, None)

        if not load_data:
            for key in Samples.DATASETS:
                if key in samples:
                    del samples[key]

        for key, sample in copy.deepcopy(samples).items():
            if sample.isSignal and key not in signals:
                del samples[key]

    else:
        print("Note: samples are provided. Ignoring load_samples kwargs load_bgs, load_data.")

    if restrict_data_to_channel:
        # remove data samples not used by any of the channels
        for key in Samples.DATASETS:
            if key in samples and not any(key in channel.data_samples for channel in channels):
                del samples[key]

    if additional_samples is not None:
        for key, sample in additional_samples.items():
            samples[key] = sample

    print(
        f"Loading year {year}, samples",
        [key for key in samples if samples[key].selector is not None],
    )

    # load only the specified columns
    if load_columns is not None:
        for sample in samples.values():
            sample.load_columns = load_columns[sample.get_type()]

    def _load_sample(sample: Sample):
        filters = filters_dict[sample.get_type()] if filters_dict is not None else None
        if load_systematics:
            from bbtautau.postprocessing.systematics import load_sample_with_systematics

            return load_sample_with_systematics(
                sample,
                year,
                paths,
                filters,
                weight_sources,
                defer_filters=defer_systematic_filters,
                skip_empty_mc_subsamples=skip_empty_mc_subsamples,
            )
        return load_sample_with_dataset_id(sample, year, paths, filters)

    if multithread:
        if not loaded_samples:
            warnings.warn(
                "Deprecation warning: Switch to using the LoadedSample class. Loading failed.",
                stacklevel=1,
            )
            return None

        # Threaded loading avoids process pickling overhead; cap workers sensibly
        import os

        n_jobs = loader_n_jobs
        if n_jobs is None:
            n_jobs = min(max(1, 2 * len(samples)), os.cpu_count() or 1)

        def _load_loaded_sample(sample: Sample) -> LoadedSample:
            events = _load_sample(sample)
            if events is None:
                raise ValueError(
                    f"No events loaded for {sample.label}; inspect the input paths/schema"
                )
            return LoadedSample(sample=sample, events=events)

        data_ = Parallel(n_jobs=n_jobs, backend="threading", prefer="threads")(
            delayed(_load_loaded_sample)(sample)
            for sample in samples.values()
            if sample.selector is not None  # this line is key to only load bbtt once
        )

        keys = [key for key, sample in samples.items() if sample.selector is not None]
        events_dict = dict(zip(keys, data_))

    else:
        # load samples (legacy)
        for key, sample in samples.items():
            if sample.selector is not None:
                events = _load_sample(sample)
                print("Loaded sample", key, "in year", year)

                if not loaded_samples:
                    events_dict[key] = events
                else:
                    events_dict[key] = LoadedSample(sample=sample, events=events)

    # keep only the specified signal channels
    for signal in signals:
        if signal not in events_dict:
            print(f"Warning: Signal {signal} was not loaded, skipping channel splitting")
            print(f"  Available keys in events_dict: {list(events_dict.keys())}")
            print(f"  Signals requested: {signals}")
            continue
        if not split_signals_by_channel:
            events_dict[signal] = events_dict.pop(signal)
            continue
        for channel in channels:
            if not loaded_samples:
                # quick fix due to old naming still in samples
                if restrict_signal_to_channel_gen:
                    events_dict[f"{signal}{channel.key}"] = events_dict[signal][
                        events_dict[signal][f"GenTau{channel.key}"][0]
                    ]
                else:
                    events_dict[f"{signal}{channel.key}"] = events_dict[signal].copy()
                del events_dict[signal]
            else:
                if restrict_signal_to_channel_gen:
                    channel_events = events_dict[signal].events[
                        events_dict[signal].get_var(f"GenTau{channel.key}")
                    ]
                else:
                    # Full, unsplit signal sample: channel membership is decided purely by
                    # reco-level selection + cross-channel vetoes downstream, same as data/bg.
                    channel_events = events_dict[signal].events.copy()
                events_dict[f"{signal}{channel.key}"] = LoadedSample(
                    sample=Samples.SAMPLES[f"{signal}{channel.key}"],
                    events=channel_events,
                )
        del events_dict[signal]

    return events_dict


def trigger_masks_data(
    events_dict: dict[str, LoadedSample], year: str, channel: Channel
) -> dict[str, np.ndarray]:
    """Trigger masks for the data samples of ``channel``, removing the overlap between datasets
    due to multiple triggers fired in an event. Data samples not in ``channel.data_samples``
    (e.g. other channels' PDs in ``load_data_all_channels``) get no mask."""
    ldataset = channel.lepton_dataset

    # storing triggers fired per dataset
    # "tau" PD is only present for channels whose menu has a Tau-dataset trigger
    # (currently only hh); hm/he dropped it (see Samples.py data_samples).
    trigdict = {"jetmet": {}}
    if "tau" in events_dict and "tau" in channel.data_samples:
        trigdict["tau"] = {}
    if channel.isLepton:
        trigdict[ldataset] = {}
        lepton_triggers = utils.list_intersection(
            channel.lepton_triggers(year), channel.menu_triggers(year, data_only=True)
        )

    # JetMET triggers considered in this channel
    jet_triggers = utils.list_intersection(
        HLTs.hlts_by_dataset(year, "JetMET", data_only=True),
        channel.menu_triggers(year, data_only=True),
    )

    # Tau triggers considered in this channel
    tau_triggers = utils.list_intersection(
        HLTs.hlts_by_dataset(year, "Tau", data_only=True),
        channel.menu_triggers(year, data_only=True),
    )

    masks = {}
    for key, d in trigdict.items():
        d["jets"] = np.sum([events_dict[key].get_var(hlt) for hlt in jet_triggers], axis=0).astype(
            bool
        )
        if key == "jetmet":
            masks[key] = d["jets"]
            continue

        d["taus"] = np.sum([events_dict[key].get_var(hlt) for hlt in tau_triggers], axis=0).astype(
            bool
        )
        d["taunojets"] = ~d["jets"] & d["taus"]

        if key == "tau":
            masks[key] = d["taunojets"]
            continue

        if channel.isLepton:
            d[ldataset] = np.sum(
                [events_dict[key].get_var(hlt) for hlt in lepton_triggers], axis=0
            ).astype(bool)

            d[f"{ldataset}noothers"] = ~d["jets"] & ~d["taus"] & d[ldataset]
            masks[key] = d[f"{ldataset}noothers"]

    return masks


def trigger_masks(
    events_dict: dict[str, LoadedSample],
    year: str,
    channel: Channel | None = None,
) -> dict[str, np.ndarray]:
    """Trigger masks per sample: MC = OR of the channel's menu triggers (of all channels if
    ``channel`` is None, i.e. agnostic, used for BDT training); data = see
    ``trigger_masks_data``."""

    masks = {}
    channels = CHANNELS.values() if channel is None else [channel]
    for skey, sample in events_dict.items():
        if not sample.sample.isData:
            masks[skey] = np.sum(
                [
                    sample.get_var(hlt)
                    for ch in channels
                    for hlt in ch.menu_triggers(year, mc_only=True)
                ],
                axis=0,
            ).astype(bool)

    if any(sample.sample.isData for sample in events_dict.values()):
        if channel is None:
            raise ValueError("Channel is required to apply triggers to data")
        masks.update(trigger_masks_data(events_dict, year, channel))

    return masks


# Leg-2 trigger-match flags of the skim per stored slot (2 slots, same order as the Muon* /
# Electron* / Tau* columns). The flag already includes "path fired" (objects.trig_match_sel).
LEG2_MATCH_COLS = {
    "muiso24": "MuonTrigMatchMuon",
    "ele30": "ElectronTrigMatchEGamma",
    "ditau": "TauTrigMatchDiTau",
}
# Ditau L1 fix (TAU POG, Dec 2026): the L1 tau pT thresholds of the DoubleTau triggers differ
# between data and MC in Run 3 (data/MC disagreement near the Z->tautau peak, mostly 3-prong);
# fix: require the L1 pT (NanoAOD TrigObj_l1pt) of each matched trigger object >= 34 GeV, in data
# and MC. Per stored tau slot, the l1pt of its matched ditau trigger object; NOT in the skims yet
# (to be added to the skimmer, objects.good_taus): applied only if the column is present.
DITAU_L1PT_COL = "TauTrigMatchDiTauL1Pt"
DITAU_L1PT_MIN = 34.0
_WARNED_ONCE: set[str] = set()  # warnings issued once per process


def _menu_fired(sample: LoadedSample, year: str, menu_key: str) -> np.ndarray:
    """OR of the HLT path(s) of one ``HLTs.MENU`` key (data or MC variants)."""
    kw = {"data_only": True} if sample.sample.isData else {"mc_only": True}
    hlts = HLTs.resolve_menu(year, menu_key, **kw)
    return np.sum([sample.get_var(hlt) for hlt in hlts], axis=0).astype(bool)


def leg2_match_masks(
    events_dict: dict[str, LoadedSample], year: str, channel: Channel
) -> dict[str, np.ndarray]:
    """Per sample: PNetBB fired OR (leg 2 fired AND matched), see userConfig.TRIGGER_MATCH_LEG2.

    Matched: hm/he = the lepton assigned to the tautau jet (``m_mask`` / ``e_mask``, the lepton of
    ``corrections._channel_lepton``; the leading stored one if none is assigned); hh = both leading
    stored taus (slots 0 and 1, the taus of the ditau SF). PNetBB is not matched. Meant to be ANDed
    with ``trigger_masks``, which keeps its data PD-overlap removal (a lepton / tau PD event is
    then kept if leg 2 fired and matched and no jet trigger fired). Requires ``leptons_assignment``.
    """
    (leg2,) = (key for key in channel.hlt_menu if key != "pnetbb")
    masks = {}
    for key, sample in events_dict.items():
        flags = sample.get_var(LEG2_MATCH_COLS[leg2]).reshape(len(sample.events), 2) == 1
        if leg2 == "ditau":
            matched = flags[:, 0] & flags[:, 1]
            if DITAU_L1PT_COL in sample.events:
                l1pt = sample.get_var(DITAU_L1PT_COL).reshape(len(sample.events), 2)
                matched &= (l1pt >= DITAU_L1PT_MIN).all(axis=1)
            elif DITAU_L1PT_COL not in _WARNED_ONCE:
                warnings.warn(
                    f"No {DITAU_L1PT_COL} in the skims: ditau L1 pT >= {DITAU_L1PT_MIN} GeV "
                    "fix NOT applied (needs a re-skim)",
                    stacklevel=2,
                )
                _WARNED_ONCE.add(DITAU_L1PT_COL)
        else:
            lep_mask = sample.m_mask if leg2 == "muiso24" else sample.e_mask
            idx = np.where(lep_mask.any(axis=1), np.argmax(lep_mask, axis=1), 0)
            matched = flags[np.arange(len(idx)), idx]
        masks[key] = _menu_fired(sample, year, "pnetbb") | (
            _menu_fired(sample, year, leg2) & matched
        )
    return masks


def apply_leg2_match(
    events_dict: dict[str, LoadedSample], year: str, channel: Channel
) -> dict[str, LoadedSample]:
    """``events_dict`` with the ``leg2_match_masks`` selection (new dict, masks kept); unchanged
    if ``TRIGGER_MATCH_LEG2`` is off."""
    if not TRIGGER_MATCH_LEG2:
        return events_dict
    masks = leg2_match_masks(events_dict, year, channel)
    return {key: sample.copy_from_selection(masks[key]) for key, sample in events_dict.items()}


def apply_triggers_data(events_dict: dict[str, LoadedSample], year: str, channel: Channel):
    """Apply triggers to data and remove overlap between datasets due to multiple triggers fired in an event."""
    for key, mask in trigger_masks_data(events_dict, year, channel).items():
        events_dict[key].apply_selection(mask)

    return events_dict


def apply_triggers(
    events_dict: dict[str, pd.DataFrame | LoadedSample],
    year: str,
    channel: Channel | None = None,
):
    """Apply triggers in MC and data, and remove overlap between datasets."""
    for key, mask in trigger_masks(events_dict, year, channel).items():
        events_dict[key].apply_selection(mask)

    return events_dict


def delete_columns(
    events_dict: dict[str, LoadedSample | pd.DataFrame],
    year: str,
    channels: list[Channel],
    triggers=True,
):
    if not isinstance(next(iter(events_dict.values())), LoadedSample):
        warnings.warn(
            "Deprecation warning: Should switch to using the LoadedSample class in the future!",
            stacklevel=1,
        )
        print("No action taken, events_dict is not a LoadedSample")
        return events_dict

    if not isinstance(channels, list):
        warnings.warn(
            "Deprecation warning: Should switch to using a list of channels in the future!",
            stacklevel=1,
        )
        channels = [channels]

    for sample in events_dict.values():
        isData = sample.sample.isData
        if triggers:
            sample.events.drop(
                columns=(
                    set(sample.events.columns)
                    - {
                        trigger
                        for channel in channels
                        for trigger in channel.menu_triggers(
                            year, data_only=isData, mc_only=not isData
                        )
                    }
                )
            )
    return events_dict


TRUTH_ORIGINS = [*CHANNELS, "other"]


def truth_origin_masks(sample: LoadedSample) -> dict[str, np.ndarray]:
    """Boolean masks splitting a signal ``LoadedSample`` by true tau decay mode, keyed by
    ``TRUTH_ORIGINS`` (``"hh"``/``"hm"``/``"he"`` from ``GenTau<channel>``, plus ``"other"``
    for events matching none of them, e.g. ee/emu/mumu decay topologies).

    Diagnostic only: used to *label* already reco-selected signal events for shape-effect
    inspection (see the channel-migration notes in CLAUDE.md), not to restrict which events
    are candidates for a channel's SR.
    """
    masks = {}
    any_match = np.zeros(len(sample.events), dtype=bool)
    for ch_key in CHANNELS:
        mask = sample.get_var(f"GenTau{ch_key}").astype(bool)
        masks[ch_key] = mask
        any_match |= mask
    masks["other"] = ~any_match
    return masks


def bbtautau_assignment(
    events_dict: dict[str, pd.DataFrame | LoadedSample],
    channel: Channel = None,
    ttvsbb: bool = True,  # This is now by default
    agnostic: bool = False,
):
    """Assign bb and tautau jets per each event."""

    if not isinstance(next(iter(events_dict.values())), LoadedSample):
        if agnostic:
            raise ValueError("Need to work with LoadedSample if agnostic is True")
        warnings.warn(
            "Deprecation warning: Should switch to using the LoadedSample class in the future!",
            stacklevel=1,
        )
        return bbtautau_assignment_old(events_dict, channel)

    for _skey, sample in events_dict.items():
        bbtt_masks = {
            "bb": np.zeros_like(sample.get_var("ak8FatJetParTXbb"), dtype=bool),
            "tt": np.zeros_like(sample.get_var("ak8FatJetParTXbb"), dtype=bool),
        }

        if ttvsbb:
            sig_labels = [ch.tagger_label for ch in CHANNELS.values()]
            num = (
                sample.get_var(f"ak8FatJetParTX{sig_labels[0]}")
                + sample.get_var(f"ak8FatJetParTX{sig_labels[1]}")
                + sample.get_var(f"ak8FatJetParTX{sig_labels[2]}")
            ) / 3
            denom = num + sample.get_var("ak8FatJetParTXbb")
            combined_score = np.divide(
                num, denom, out=np.zeros_like(num), where=((num != PAD_VAL) & (denom != 0))
            )
            tautau_pick = np.argmax(combined_score, axis=1)

        ### Legacy, not used anymore, keep for record
        # assign tautau jet as the one with the highest ParTtautauvsQCD score
        elif agnostic:
            sig_labels = [ch.tagger_label for ch in CHANNELS.values()]
            # 2024, v15, the ParT score is different from v12
            print(sig_labels)
            num = (
                sample.get_var(f"ak8FatJetParTX{sig_labels[0]}")
                + sample.get_var(f"ak8FatJetParTX{sig_labels[1]}")
                + sample.get_var(f"ak8FatJetParTX{sig_labels[2]}")
            ) / 3
            denom = num + sample.get_var("ak8FatJetParTQCD")
            combined_score = np.divide(
                num, denom, out=np.zeros_like(num), where=((num != PAD_VAL) & (denom != 0))
            )
            tautau_pick = np.argmax(combined_score, axis=1)
        else:
            tautau_pick = np.argmax(
                sample.get_var(f"ak8FatJetParTX{channel.tagger_label}vsQCD"), axis=1
            )

        # assign bb jet as the one with the highest ParTXbbvsQCD score, but prioritize tautau
        bb_sorted = np.argsort(sample.get_var("ak8FatJetParTXbbvsQCD"), axis=1)
        bb_highest = bb_sorted[:, -1]
        bb_second_highest = bb_sorted[:, -2]
        bb_pick = np.where(bb_highest == tautau_pick, bb_second_highest, bb_highest)

        # now convert into boolean masks
        bbtt_masks["bb"][range(len(bb_pick)), bb_pick] = True
        bbtt_masks["tt"][range(len(tautau_pick)), tautau_pick] = True

        sample.bb_mask = bbtt_masks["bb"]
        sample.tt_mask = bbtt_masks["tt"]


# decorators give problems
# @numba.vectorize(
#     [
#         numba.float32(numba.float32, numba.float32),
#         numba.float64(numba.float64, numba.float64),
#     ]
# )
def delta_phi(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


# @numba.vectorize(
#     [
#         numba.float32(numba.float32, numba.float32),
#         numba.float64(numba.float64, numba.float64),
#     ]
# )
def delta_eta(a, b):
    return a - b


def _get_lepton_mask(sample, lepton_type: str, dR_cut: float) -> np.ndarray:
    """
    Calculates a boolean mask to select the highest-pT lepton of a given type
    that is within a dR_cut of the ttFatJet.

    Returns a boolean array with at most one 'True' per row (event).
    """
    # Use .to_numpy() for efficient computation.
    # The jet's (N,) arrays are reshaped to (N, 1) to broadcast correctly
    # against the lepton's (N, M) arrays, where M is the number of leptons.

    lepton_eta = sample.get_var(f"{lepton_type}Eta")
    lepton_phi = sample.get_var(f"{lepton_type}Phi")
    jet_eta = sample.get_var("ttFatJetEta")[:, np.newaxis]
    jet_phi = sample.get_var("ttFatJetPhi")[:, np.newaxis]

    # print(sample.sample.label)
    # print(np.sum(lepton_eta != PAD_VAL, axis=0)/len(lepton_eta))

    # 1. Calculate dR for all leptons and create an initial mask
    dR = np.sqrt(delta_eta(lepton_eta, jet_eta) ** 2 + delta_phi(lepton_phi, jet_phi) ** 2)
    initial_mask = (dR < dR_cut) & (sample.get_var(f"{lepton_type}Pt") > 0)

    # 2. Find events that have at least one passing lepton
    events_with_any_pass = initial_mask.any(axis=1)

    # 3. Find the index of the *first* (highest-pT) passing lepton in each event
    # For events where none pass, np.argmax incorrectly returns 0.
    first_pass_idx = np.argmax(initial_mask, axis=1)

    # 4. Create the final mask, initialized to all False
    final_mask = np.zeros_like(initial_mask, dtype=bool)

    # 5. Use advanced indexing to set a single 'True' in the correct spot.
    # This clever line only sets final_mask[i, j] to True if events_with_any_pass[i]
    # is True, effectively ignoring the incorrect argmax result for non-passing events.
    row_indices = np.arange(len(final_mask))
    final_mask[row_indices, first_pass_idx] = events_with_any_pass

    return final_mask


def _get_ak4_mask(sample, fatjet_dR_cut: float = 0.9, lepton_dR_cut: float = 0.4) -> np.ndarray:
    # Parameters from https://github.com/LPC-HH/HH4b/blob/9d8038bcc31bf1872352e332eff84a4602934b3e/src/HH4b/processors/bbbbSkimmer.py#L170
    """
    Calculates a boolean mask to select the closest ak4 jet that is:
    1. Outside the ttFatJet cone (dR > fatjet_dR_cut)
    2. Not near any electrons (dR > lepton_dR_cut from all electrons)
    3. Not near any muons (dR > lepton_dR_cut from all muons)

    Among jets passing all criteria, selects the one closest to the ttFatJet.
    Returns a boolean array of shape (N_events, N_ak4jets) with at most one 'True' per event.
    """
    # Get ak4 jet coordinates
    ak4_eta = sample.get_var("ak4JetEta")  # Shape: (N_events, N_ak4jets)
    ak4_phi = sample.get_var("ak4JetPhi")  # Shape: (N_events, N_ak4jets)

    # Create mask for valid (non-padded) ak4 jets
    valid_ak4_mask = ak4_eta != PAD_VAL

    # Get fatjet coordinates
    fatjet_eta = sample.get_var("ttFatJetEta")[:, np.newaxis]  # Shape: (N_events, 1)
    fatjet_phi = sample.get_var("ttFatJetPhi")[:, np.newaxis]  # Shape: (N_events, 1)

    # 1. Calculate dR from fatjet and require ak4 jets to be OUTSIDE the cone
    dR_fatjet = np.sqrt(delta_eta(ak4_eta, fatjet_eta) ** 2 + delta_phi(ak4_phi, fatjet_phi) ** 2)
    outside_fatjet_mask = dR_fatjet > fatjet_dR_cut

    # 2. Check distance from electrons
    electron_eta = sample.get_var("ElectronEta")  # Shape: (N_events, N_electrons)
    electron_phi = sample.get_var("ElectronPhi")  # Shape: (N_events, N_electrons)
    valid_electron_mask = electron_eta != PAD_VAL  # Shape: (N_events, N_electrons)

    # Calculate dR between all ak4 jets and all electrons
    # Need to reshape for broadcasting: ak4 (N, M, 1) vs electrons (N, 1, L)
    ak4_eta_expanded = ak4_eta[:, :, np.newaxis]  # (N_events, N_ak4jets, 1)
    ak4_phi_expanded = ak4_phi[:, :, np.newaxis]  # (N_events, N_ak4jets, 1)
    electron_eta_expanded = electron_eta[:, np.newaxis, :]  # (N_events, 1, N_electrons)
    electron_phi_expanded = electron_phi[:, np.newaxis, :]  # (N_events, 1, N_electrons)

    dR_electrons = np.sqrt(
        delta_eta(ak4_eta_expanded, electron_eta_expanded) ** 2
        + delta_phi(ak4_phi_expanded, electron_phi_expanded) ** 2
    )  # Shape: (N_events, N_ak4jets, N_electrons)

    # Only consider valid electrons; set invalid electron distances to large value
    valid_electron_expanded = valid_electron_mask[:, np.newaxis, :]  # (N_events, 1, N_electrons)
    dR_electrons = np.where(valid_electron_expanded, dR_electrons, np.inf)

    # For each ak4 jet, check if it's far from ALL valid electrons (min distance > threshold)
    away_from_electrons_mask = np.all(dR_electrons > lepton_dR_cut, axis=2)  # (N_events, N_ak4jets)

    # 3. Check distance from muons
    muon_eta = sample.get_var("MuonEta")  # Shape: (N_events, N_muons)
    muon_phi = sample.get_var("MuonPhi")  # Shape: (N_events, N_muons)
    valid_muon_mask = muon_eta != PAD_VAL  # Shape: (N_events, N_muons)

    muon_eta_expanded = muon_eta[:, np.newaxis, :]  # (N_events, 1, N_muons)
    muon_phi_expanded = muon_phi[:, np.newaxis, :]  # (N_events, 1, N_muons)

    dR_muons = np.sqrt(
        delta_eta(ak4_eta_expanded, muon_eta_expanded) ** 2
        + delta_phi(ak4_phi_expanded, muon_phi_expanded) ** 2
    )  # Shape: (N_events, N_ak4jets, N_muons)

    # Only consider valid muons; set invalid muon distances to large value
    valid_muon_expanded = valid_muon_mask[:, np.newaxis, :]  # (N_events, 1, N_muons)
    dR_muons = np.where(valid_muon_expanded, dR_muons, np.inf)

    # For each ak4 jet, check if it's far from ALL valid muons (min distance > threshold)
    away_from_muons_mask = np.all(dR_muons > lepton_dR_cut, axis=2)  # (N_events, N_ak4jets)

    # 4. Combine all conditions, including validity of ak4 jets
    passing_mask = (
        valid_ak4_mask & outside_fatjet_mask & away_from_electrons_mask & away_from_muons_mask
    )

    # 5. Among passing jets, find the one closest to the fatjet (smallest dR)
    # For events where no jets pass, np.argmin incorrectly returns 0
    events_with_any_pass = passing_mask.any(axis=1)

    # Set dR to infinity for jets that don't pass, so they won't be selected as minimum
    dR_for_selection = np.where(passing_mask, dR_fatjet, np.inf)
    closest_jet_idx = np.argmin(dR_for_selection, axis=1)

    # 6. Create final mask with at most one True per event
    final_mask = np.zeros_like(passing_mask, dtype=bool)

    # Use advanced indexing to set only the closest jet to True, only for events that have passing jets
    row_indices = np.arange(len(final_mask))
    final_mask[row_indices, closest_jet_idx] = events_with_any_pass

    return final_mask


def leptons_assignment(
    events_dict: dict[str, LoadedSample],
    dR_cut: float = 1.5,
):
    """
    Assigns electrons and muons to the tt system.

    For each event, it identifies the highest-pT electron and muon within
    a cone of dR < 1.5 around the ttFatJet. The resulting boolean masks
    (e.g., sample.e_mask) will have at most one 'True' per event.
    """

    for sample in events_dict.values():
        sample.e_mask = _get_lepton_mask(sample, "Electron", dR_cut)
        sample.m_mask = _get_lepton_mask(sample, "Muon", dR_cut)


def assign_lepton_channel(events_dict: dict[str, LoadedSample]) -> None:
    """A priori hh/hm/he channel classification from lepton content (dev_channel_separation).

    hm: a tight muon was found within the tautau cone (``sample.m_mask``, set by
    ``leptons_assignment`` with ``dR_cut=LEPTON_CONE_DR``). he: no such muon, but a tight
    electron was found (``sample.e_mask``) -- muon takes precedence. hh: neither -- exhaustive
    by construction (every event gets exactly one label), unlike a whole-event lepton veto
    (see channel_separation_diagnostic.py for why that variant was not chosen: hh purity was
    nearly identical but ~14.6% of true-hh signal became unclassifiable "orphans").

    Requires ``leptons_assignment`` to have already been called (e.g. via ``load_data_channel``,
    which does this unconditionally). Sets a new ``"lepton_channel"`` column (values in
    ``{"hh","hm","he"}``) on each sample's ``events``, retrievable via ``get_var``.
    """
    for sample in events_dict.values():
        if sample.m_mask is None or sample.e_mask is None:
            raise ValueError(
                f"e_mask/m_mask not set for {sample.sample} -- call leptons_assignment first"
            )
        has_muon = sample.m_mask.any(axis=1)
        has_electron = sample.e_mask.any(axis=1)

        lepton_channel = np.full(len(sample.events), "hh", dtype=object)
        lepton_channel[has_muon] = "hm"
        lepton_channel[(~has_muon) & has_electron] = "he"
        sample.events["lepton_channel"] = lepton_channel


PRODUCTION_CATEGORY_COL = "isVBFCategory"


def assign_production_mode(
    events_dict: dict[str, LoadedSample],
    channel: Channel,
    method: str,
    mjj_cut: float = 500.0,
    deta_cut: float = 3.5,
) -> None:
    """A priori ggf/vbf production-mode classification, replacing the SIGNAL_ORDERING veto
    chain the same way ``assign_lepton_channel`` replaces the CHANNEL_ORDERING one.

    method="bdt": event assigned to whichever of {ggf, vbf} has the higher raw BDT class score
        for this channel -- ``BDTggfbb<channel.tagger_label>`` / ``BDTvbfbb<channel.tagger_label>``,
        the raw (pre-vsAll) per-class columns added by ``bdt_utils._add_bdt_scores``. Requires a
        *unified* ggf+vbf model's predictions already loaded on ``events_dict`` (e.g. by passing
        the same modelname to both ``--ggf-modelname``/``--vbf-modelname``, which
        ``load_data_channel`` dedupes into a single ``compute_or_load_bdt_preds`` call).
    method="kinematic": event assigned "vbf" if ``VBFMassjj > mjj_cut`` and
        ``|VBFJetDeltaEta| > deta_cut`` (from ``derive_vbf_variables``, always available), else
        "ggf". Simple, interpretable, no BDT dependency.

    Sets a new "production_mode" column (values in ``{"ggf","vbf"}``) on each sample's events,
    and its numeric twin ``PRODUCTION_CATEGORY_COL`` (1.0 = vbf, 0.0 = ggf).
    """
    if method not in ("bdt", "kinematic"):
        raise ValueError(f"Unknown production-mode assignment method: {method!r}")

    ggf_col = f"BDTggfbb{channel.tagger_label}"
    vbf_col = f"BDTvbfbb{channel.tagger_label}"

    for sample in events_dict.values():
        if method == "bdt":
            if ggf_col not in sample.events or vbf_col not in sample.events:
                raise ValueError(
                    f"{ggf_col}/{vbf_col} not found on {sample.sample} -- run a *unified* "
                    "ggf+vbf BDT model's predictions first (pass the same modelname to both "
                    "--ggf-modelname and --vbf-modelname)."
                )
            is_vbf = sample.get_var(vbf_col) > sample.get_var(ggf_col)
        else:
            mjj = sample.get_var("VBFMassjj")
            deta = sample.get_var("VBFJetDeltaEta")
            is_vbf = (mjj > mjj_cut) & (np.abs(deta) > deta_cut)

        production_mode = np.full(len(sample.events), "ggf", dtype=object)
        production_mode[is_vbf] = "vbf"
        # events_dict here is often already an a-priori-channel slice (copy_from_selection's
        # boolean-mask indexing always returns an independent copy, but pandas' internal
        # bookkeeping still flags plain assignment on it as a possible chained-indexing bug) --
        # known false positive, safe to silence rather than churn memory with an explicit
        # .copy() just to clear pandas' flag.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.SettingWithCopyWarning)
            sample.events["production_mode"] = production_mode
            # numeric copy, cuttable by make_selection (Regions adds it to the SR pass/veto cuts)
            sample.events[PRODUCTION_CATEGORY_COL] = is_vbf.astype(float)


def filter_samples_by_column(
    events_dict: dict[str, LoadedSample], column: str, value
) -> dict[str, LoadedSample]:
    """Return a new events_dict with each sample restricted to rows where ``get_var(column) ==
    value``.

    Non-mutating (``copy_from_selection`` makes a fresh copy per sample), so multiple disjoint
    subsets sharing the same source (e.g. ``production_mode`` "ggf" vs "vbf") can be derived
    from one loaded ``events_dict`` without stepping on each other.
    """
    return {
        key: sample.copy_from_selection(sample.get_var(column) == value)
        for key, sample in events_dict.items()
    }


def derive_variables(
    events_dict: dict[str, LoadedSample], channel: Channel = None, num_fatjets: int = 3
):
    """Derive variables for each event."""

    if channel is not None:
        print(
            "Warning (postprocessing.derive_variables): indicating the channel is deprecated and needed only for data with tag < 25Sep23AddVars_v12_private_signal. Consider switching to new data in userConfig.py"
        )

    for sample in events_dict.values():
        if "ak8FatJetPNetXbbvsQCDLegacy" not in sample.events:
            # get_var()'s .squeeze() collapses a genuine (1 event, num_fatjets) array down to
            # 1-D when the sample has exactly one row (can happen with small test-mode
            # samples); atleast_2d restores it. Safe here specifically because num_fatjets is
            # always 3 (never 1) throughout this codebase, so there's no axis ambiguity.
            Xbb = np.atleast_2d(sample.get_var("ak8FatJetPNetXbbLegacy"))
            QCD = np.atleast_2d(sample.get_var("ak8FatJetPNetQCDLegacy"))
            Xbb_vs_QCD = np.divide(Xbb, Xbb + QCD, out=np.zeros_like(Xbb), where=(Xbb + QCD) != 0)

            for n in range(num_fatjets):
                sample.events[("ak8FatJetPNetXbbvsQCDLegacy", str(n))] = Xbb_vs_QCD[:, n]

        if channel is not None:
            if channel.key == "hm" and "ak8FatJetParTXtauhtaumvsQCDTop" not in sample.events:
                tauhtaum = sample.get_var("ak8FatJetParTXtauhtaum")
                qcd = sample.get_var("ak8FatJetParTQCD")
                top = sample.get_var("ak8FatJetParTTop")
                tauhtaum_vs_QCDTop = np.divide(
                    tauhtaum,
                    tauhtaum + qcd + top,
                    out=np.zeros_like(tauhtaum),
                    where=(tauhtaum + qcd + top) != 0,
                )

                for n in range(num_fatjets):
                    sample.events[("ak8FatJetParTXtauhtaumvsQCDTop", str(n))] = tauhtaum_vs_QCDTop[
                        :, n
                    ]

            if channel.key == "hm" and "ak8FatJetParTXtauhtaumvsQCD" not in sample.events:
                tauhtaum_vs_QCD = np.divide(
                    tauhtaum,
                    tauhtaum + qcd,
                    out=np.zeros_like(tauhtaum),
                    where=(tauhtaum + qcd) != 0,
                )
                for n in range(num_fatjets):
                    sample.events[("ak8FatJetParTXtauhtaumvsQCD", str(n))] = tauhtaum_vs_QCD[:, n]


def derive_lepton_variables(events_dict: dict[str, LoadedSample]):
    for sample in events_dict.values():

        for n in range(sample.get_var("ElectronEta").shape[-1]):

            sample.events[("ElectronDeltaEta", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("ElectronPhi"))[:, n]
            )
            sample.events.loc[sample.e_mask[:, n], ("ElectronDeltaEta", str(n))] = delta_eta(
                sample.get_var("ElectronEta")[:, n], sample.get_var("ttFatJetEta")
            )[sample.e_mask[:, n]]

            sample.events[("ElectronDeltaPhi", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("ElectronPhi"))[:, n]
            )
            sample.events.loc[sample.e_mask[:, n], ("ElectronDeltaPhi", str(n))] = delta_phi(
                sample.get_var("ElectronPhi")[:, n], sample.get_var("ttFatJetPhi")
            )[sample.e_mask[:, n]]

        # need first to create the full branch before slicing
        for n in range(sample.get_var("ElectronEta").shape[-1]):

            sample.events[("Electron_dRak8Jet", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("ElectronPhi"))[:, n]
            )
            sample.events.loc[sample.e_mask[:, n], ("Electron_dRak8Jet", str(n))] = np.sqrt(
                sample.get_var("ElectronDeltaEta")[:, n] ** 2
                + sample.get_var("ElectronDeltaPhi")[:, n] ** 2
            )[sample.e_mask[:, n]]

        for n in range(sample.get_var("MuonEta").shape[-1]):

            sample.events[("MuonDeltaEta", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("MuonPhi"))[:, n]
            )
            sample.events.loc[sample.m_mask[:, n], ("MuonDeltaEta", str(n))] = delta_eta(
                sample.get_var("MuonEta")[:, n], sample.get_var("ttFatJetEta")
            )[sample.m_mask[:, n]]

            sample.events[("MuonDeltaPhi", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("MuonPhi"))[:, n]
            )
            sample.events.loc[sample.m_mask[:, n], ("MuonDeltaPhi", str(n))] = delta_phi(
                sample.get_var("MuonPhi")[:, n], sample.get_var("ttFatJetPhi")
            )[sample.m_mask[:, n]]

        for n in range(sample.get_var("MuonEta").shape[-1]):

            sample.events[("Muon_dRak8Jet", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("MuonPhi"))[:, n]
            )
            sample.events.loc[sample.m_mask[:, n], ("Muon_dRak8Jet", str(n))] = np.sqrt(
                sample.get_var("MuonDeltaEta")[:, n] ** 2
                + sample.get_var("MuonDeltaPhi")[:, n] ** 2
            )[sample.m_mask[:, n]]
    return


def derive_vbf_variables(events_dict: dict[str, LoadedSample]):
    for sample in events_dict.values():
        vbf_eta0 = sample.get_var("VBFJetEta")[:, 0]
        vbf_eta1 = sample.get_var("VBFJetEta")[:, 1]
        # Events with <2 VBF jets have PAD_VAL in one or both slots. Un-guarded, delta_eta on
        # two PAD_VAL entries (0 valid jets) evaluates to exactly 0 -- silently indistinguishable
        # from a genuine small-deta dijet, rather than landing safely out of range like the
        # 1-valid-jet case does. Explicitly mask both variables to PAD_VAL when <2 jets are valid.
        valid_vbf = (vbf_eta0 != PAD_VAL) & (vbf_eta1 != PAD_VAL)

        deta = delta_eta(vbf_eta0, vbf_eta1)
        sample.events[("VBFJetDeltaEta", 0)] = PAD_VAL * np.ones_like(vbf_eta0)
        sample.events.loc[valid_vbf, ("VBFJetDeltaEta", 0)] = deta[valid_vbf]

        # Compute invariant mass of the two VBF jets (mjj)
        vbf_jet0 = vector.array(
            {
                "pt": sample.get_var("VBFJetPt")[:, 0],
                "eta": vbf_eta0,
                "phi": sample.get_var("VBFJetPhi")[:, 0],
                "mass": sample.get_var("VBFJetMass")[:, 0],
            }
        )
        vbf_jet1 = vector.array(
            {
                "pt": sample.get_var("VBFJetPt")[:, 1],
                "eta": vbf_eta1,
                "phi": sample.get_var("VBFJetPhi")[:, 1],
                "mass": sample.get_var("VBFJetMass")[:, 1],
            }
        )

        # Add 4-vectors and compute invariant mass
        vbf_dijet = vbf_jet0 + vbf_jet1
        sample.events[("VBFMassjj", 0)] = PAD_VAL * np.ones_like(vbf_eta0)
        sample.events.loc[valid_vbf, ("VBFMassjj", 0)] = vbf_dijet.mass[valid_vbf]


def load_data_channel(
    years: list[str],
    signals: list[str],
    channel: Channel,
    test_mode: bool,
    tt_pres: bool,
    models: list[str] | None = None,
    model_dir: Path = MODEL_DIR,
    bdt_eval_dir: Path = BDT_EVAL_DIR,
    at_inference: bool = False,
    cutflow: bool = False,
    ttvsbb: bool = True,
    unbiased_mc_eval: bool = True,
    load_systematics: bool = False,
    event_sfs: tuple = (),
    weight_sources: tuple = (),
    data_paths: dict | None = None,
    **kwargs,
):
    """Load data for all years and signals for a given channel."""
    events_dict = {}
    for year in years:
        filters_dict = base_filter(test_mode)

        # Prefilters already applied in skimmer
        # filters_dict = bb_filters(filters_dict, num_fatjets=3, bb_cut=0.3)

        if tt_pres:
            filters_dict = tt_filters(
                channel=channel, in_filters=filters_dict, num_fatjets=3, qcd_only=False
            )

        columns = get_columns(year, hlts_channels=channel)

        events_dict[year] = load_samples(
            year=year,
            paths=(data_paths or DATA_PATHS)[year],
            signals=signals,
            channels=[channel],
            filters_dict=filters_dict,
            load_columns=columns,
            restrict_data_to_channel=True,
            loaded_samples=True,
            multithread=True,
            load_systematics=load_systematics,
            weight_sources=weight_sources,
            **kwargs,
        )

        if cutflow:
            cutflow = utils.Cutflow(samples=events_dict[year])
            cutflow.add_cut(events_dict[year], "Preselection", "finalWeight")
            print(cutflow.cutflow)
            print("\nTriggers")

        apply_triggers(events_dict[year], year, channel)

        if cutflow:
            cutflow.add_cut(events_dict[year], "Triggers", "finalWeight")
            print(cutflow.cutflow)

        delete_columns(events_dict[year], year, channels=[channel])

        derive_variables(events_dict[year])
        bbtautau_assignment(events_dict[year], ttvsbb=ttvsbb)
        if APPLY_BB_JMSR:  # bb-jet regressed-mass JMS/JMR (nominal correction + variations)
            from bbtautau.postprocessing.corrections import apply_bb_jmsr

            apply_bb_jmsr(events_dict[year])
        leptons_assignment(events_dict[year], dR_cut=LEPTON_CONE_DR)
        # leg-2 trigger matching needs the selected lepton, known only now
        events_dict[year] = apply_leg2_match(events_dict[year], year, channel)
        if cutflow and TRIGGER_MATCH_LEG2:
            cutflow.add_cut(events_dict[year], "Leg-2 trigger match", "finalWeight")
        derive_lepton_variables(events_dict[year])
        derive_vbf_variables(events_dict[year])
        if event_sfs:
            from bbtautau.postprocessing.systematics import apply_event_sfs

            for sample in events_dict[year].values():
                apply_event_sfs(sample, event_sfs)

    # Load or compute BDT predictions for every requested model.
    if models is not None:
        for model in models:
            compute_or_load_bdt_preds(
                events_dict=events_dict,
                modelname=model,
                model_dir=model_dir,
                tt_pres=tt_pres,
                channel=channel,
                bdt_preds_dir=bdt_eval_dir,
                test_mode=test_mode,
                at_inference=at_inference,
                unbiased_mc_eval=unbiased_mc_eval,
            )

    if cutflow:
        return events_dict, cutflow
    else:
        return events_dict


def load_data_all_channels(
    years: list[str],
    signals: list[str],
    channels: list[Channel],
    test_mode: bool,
    tt_pres: bool,
    ttvsbb: bool = True,
    load_systematics: bool = False,
    event_sfs: tuple = (),
    weight_sources: tuple = (),
    data_paths: dict | None = None,
    **kwargs,
) -> dict[str, dict[str, LoadedSample]]:
    """Load data for all years and signals once for several channels, with a priori channels.

    Returns ``{year: {sample: LoadedSample}}`` with the data samples of all ``channels``, the HLT
    columns of all their menus, each signal once (unsplit, key ``signal``), no trigger selection,
    and the a priori ``lepton_channel`` assigned. ``split_channel`` then makes each channel's
    events_dict from it, as ``load_data_channel`` + the ``lepton_channel`` selection would.
    Supports neither the CHANNEL_ORDERING veto chain nor the gen-truth signal split.
    """
    events_dict = {}
    for year in years:
        filters_dict = base_filter(test_mode)

        if tt_pres:
            # agnostic (not channel dependent), as in load_data_channel
            filters_dict = tt_filters(in_filters=filters_dict, num_fatjets=3, qcd_only=False)

        columns = get_columns(year, hlts_channels=channels)

        events_dict[year] = load_samples(
            year=year,
            paths=(data_paths or DATA_PATHS)[year],
            signals=signals,
            channels=channels,
            filters_dict=filters_dict,
            load_columns=columns,
            restrict_data_to_channel=True,
            loaded_samples=True,
            multithread=True,
            split_signals_by_channel=False,
            load_systematics=load_systematics,
            weight_sources=weight_sources,
            **kwargs,
        )

        derive_variables(events_dict[year])
        bbtautau_assignment(events_dict[year], ttvsbb=ttvsbb)
        if APPLY_BB_JMSR:  # bb-jet regressed-mass JMS/JMR (nominal correction + variations)
            from bbtautau.postprocessing.corrections import apply_bb_jmsr

            apply_bb_jmsr(events_dict[year])
        leptons_assignment(events_dict[year], dR_cut=LEPTON_CONE_DR)
        derive_lepton_variables(events_dict[year])
        derive_vbf_variables(events_dict[year])
        assign_lepton_channel(events_dict[year])
        if event_sfs:  # channel-agnostic, as in load_data_channel
            from bbtautau.postprocessing.systematics import apply_event_sfs

            for sample in events_dict[year].values():
                apply_event_sfs(sample, event_sfs)

    return events_dict


def split_channel(
    events_dict: dict[str, dict[str, LoadedSample]],
    channel: Channel,
    tt_pres: bool,
    test_mode: bool,
    models: list[str] | None = None,
    model_dir: Path = MODEL_DIR,
    bdt_eval_dir: Path = BDT_EVAL_DIR,
    select_lepton_channel: bool = True,
    **bdt_kwargs,
) -> dict[str, dict[str, LoadedSample]]:
    """``channel``'s events from the output of ``load_data_all_channels`` (not modified): its
    trigger selection, its data samples, signals renamed to ``f"{signal}{channel.key}"``, the BDT
    predictions with the channel's cache, then the a priori ``lepton_channel`` selection (skipped
    with ``select_lepton_channel=False``: postprocessing.py makes it per systematic view, so events
    migrating into the channel in a shifted view are kept)."""
    channel_events_dict = {}
    for year, year_events in events_dict.items():
        channel_samples = {
            key: sample
            for key, sample in year_events.items()
            if not sample.sample.isData or key in channel.data_samples
        }
        masks = trigger_masks(channel_samples, year, channel)
        if TRIGGER_MATCH_LEG2:
            match = leg2_match_masks(channel_samples, year, channel)
            masks = {key: mask & match[key] for key, mask in masks.items()}
        channel_events_dict[year] = {}
        for key, sample in channel_samples.items():
            channel_sample = sample.copy_from_selection(masks[key])
            if sample.sample.isSignal:  # same key and Sample as in load_samples
                channel_sample.sample = Samples.SAMPLES[f"{key}{channel.key}"]
                channel_events_dict[year][f"{key}{channel.key}"] = channel_sample
            else:
                channel_events_dict[year][key] = channel_sample
        print(
            f"{channel.key} {year} events after triggers:",
            {key: len(sample.events) for key, sample in channel_events_dict[year].items()},
        )

    if models is not None:
        # The channel's events are copies (boolean-mask indexing), but pandas flags adding the
        # BDT columns to them as a possible chained assignment while the union is alive: known
        # false positive (see assign_production_mode).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.SettingWithCopyWarning)
            for model in models:
                compute_or_load_bdt_preds(
                    events_dict=channel_events_dict,
                    modelname=model,
                    model_dir=model_dir,
                    tt_pres=tt_pres,
                    channel=channel,
                    bdt_preds_dir=bdt_eval_dir,
                    test_mode=test_mode,
                    **bdt_kwargs,
                )

    if select_lepton_channel:
        for year_events in channel_events_dict.values():
            for key, sample in year_events.items():
                year_events[key] = sample.copy_from_selection(
                    sample.get_var("lepton_channel") == channel.key
                )

    return channel_events_dict


def singleVarHist(
    events_dict: dict[str, pd.DataFrame | LoadedSample],
    shape_var: ShapeVar,
    channel: Channel,
    bbtt_masks: dict[str, pd.DataFrame] = None,
    weight_key: str = "finalWeight",
    selection: dict | None = None,
    transform: callable | None = None,
) -> Hist:
    """
    Makes and fills a histogram for variable `var` using data in the `events` dict.

    Args:
        events (dict): a dict of events of format
          {sample1: {var1: np.array, var2: np.array, ...}, sample2: ...}
        shape_var (ShapeVar): ShapeVar object specifying the variable, label, binning, and (optionally) a blinding window.
        weight_key (str, optional): which weight to use from events, if different from 'weight'
        blind_region (list, optional): region to blind for data, in format [low_cut, high_cut].
          Bins in this region will be set to 0 for data.
        selection (dict, optional): if performing a selection first, dict of boolean arrays for
          each sample
        transform (callable, optional): if given, applied to the raw variable values before
          filling. The ``shape_var`` axis must already be defined over the transformed range.
    """

    if not isinstance(next(iter(events_dict.values())), LoadedSample):
        warnings.warn(
            "Deprecation warning: Should switch to using the LoadedSample class in the future!",
            stacklevel=1,
        )
        return singleVarHistOld(events_dict, bbtt_masks, shape_var, channel, weight_key, selection)

    samples = list(events_dict.keys())

    h = Hist(
        hist.axis.StrCategory(samples + [data_key], name="Sample"),
        shape_var.axis,
        storage="weight",
    )

    var = shape_var.var

    for skey in samples:
        sample = events_dict[skey]

        if sample.sample.isData and shape_var.isVariation:
            fill_var = shape_var.var_no_variation()  # remove _up/_down
        else:
            fill_var = var

        fill_data = {var: sample.get_var(fill_var)}
        weight = sample.get_var(weight_key)

        if transform is not None and fill_data[var] is not None:
            fill_data[var] = transform(fill_data[var])

        if selection is not None:
            sel = selection[skey]
            fill_data[var] = fill_data[var][sel]
            weight = weight[sel]

        if fill_data[var] is not None:
            h.fill(Sample=skey, **fill_data, weight=weight)

    data_hist = sum(h[skey, ...] for skey in channel.data_samples)
    h.view(flow=True)[utils.get_key_index(h, data_key)].value = data_hist.values(flow=True)
    h.view(flow=True)[utils.get_key_index(h, data_key)].variance = data_hist.variances(flow=True)

    if shape_var.blind_window is not None:
        utils.blindBins(h, shape_var.blind_window, data_key)

    return h


def label_transform(classes: list[str], labels: list[str]) -> list[int]:
    """Transform labels to integers."""
    return np.array([classes.index(label) for label in labels])


def _ensure_dir(path: Path) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    path.mkdir(parents=True, exist_ok=True)
    return path


#### Legacy functions


def derive_httak4away(
    events_dict: dict[str, LoadedSample],
    fatjet_dR_cut: float = 0.9,
    lepton_dR_cut: float = 0.4,
):
    # Keep this for possible future use, but is already implementedin skimmer

    for sample in events_dict.values():
        ak4_mask = _get_ak4_mask(sample, fatjet_dR_cut, lepton_dR_cut)

        ak4away = vector.array(
            {
                "pt": sample.get_var("ak4JetPt")[ak4_mask].squeeze(),
                "eta": sample.get_var("ak4JetEta")[ak4_mask].squeeze(),
                "phi": sample.get_var("ak4JetPhi")[ak4_mask].squeeze(),
                "mass": sample.get_var("ak4JetMass")[ak4_mask].squeeze(),
            }
        )

        htt = vector.array(
            {
                "pt": sample.get_var("ttFatJetPt")[ak4_mask.any(axis=1)].squeeze(),
                "eta": sample.get_var("ttFatJetEta")[ak4_mask.any(axis=1)].squeeze(),
                "phi": sample.get_var("ttFatJetPhi")[ak4_mask.any(axis=1)].squeeze(),
                "mass": sample.get_var("ttFatJetParTmassVisApplied")[
                    ak4_mask.any(axis=1)
                ].squeeze(),
            }
        )

        httak4away = htt + ak4away

        for n in range(sample.get_var("ak4JetEta").shape[-1]):

            sample.events[("httak4away_dR", str(n))] = (
                PAD_VAL * np.ones_like(sample.get_var("ak4JetPt"))[:, n]
            )
            sample.events.loc[ak4_mask[:, n], ("httak4away_dR", str(n))] = httak4away.deltaR()


def bbtautau_assignment_old(events_dict: dict[str, pd.DataFrame], channel: Channel):
    """Assign bb and tautau jets per each event.

    Deprecation warning: Should switch to using the LoadedSample class in the future!
    """
    bbtt_masks = {}
    for sample_key, sample_events in events_dict.items():
        print(sample_key)
        bbtt_masks[sample_key] = {
            "bb": np.zeros_like(sample_events["ak8FatJetPt"].to_numpy(), dtype=bool),
            "tt": np.zeros_like(sample_events["ak8FatJetPt"].to_numpy(), dtype=bool),
        }

        # assign tautau jet as the one with the highest ParTtautauvsQCD score
        tautau_pick = np.argmax(
            sample_events[f"ak8FatJetParTX{channel.tagger_label}vsQCD"].to_numpy(), axis=1
        )

        # assign bb jet as the one with the highest ParTXbbvsQCD score, but prioritize tautau
        bb_sorted = np.argsort(sample_events["ak8FatJetParTXbbvsQCD"].to_numpy(), axis=1)
        bb_highest = bb_sorted[:, -1]
        bb_second_highest = bb_sorted[:, -2]
        bb_pick = np.where(bb_highest == tautau_pick, bb_second_highest, bb_highest)

        # now convert into boolean masks
        bbtt_masks[sample_key]["bb"][range(len(bb_pick)), bb_pick] = True
        bbtt_masks[sample_key]["tt"][range(len(tautau_pick)), tautau_pick] = True

    return bbtt_masks


# Leave to keep track but depends on deprecated standalone get_var that we removed from the framework


def get_var_old(events: pd.DataFrame, bbtt_mask: pd.DataFrame, feat: str):
    warnings.warn(
        "Deprecation warning: Should switch to using the LoadedSample class in the future!",
        stacklevel=1,
    )
    if feat in events:
        return events[feat].to_numpy().squeeze()
    elif feat.startswith(("bb", "tt")):
        jkey = feat[:2]
        return events[feat.replace(jkey, "ak8")].to_numpy()[bbtt_mask[jkey]]
    elif utils.is_int(feat[-1]):
        return events[feat[:-1]].to_numpy()[:, int(feat[-1])].squeeze()


def singleVarHistOld(
    events_dict: dict[str, pd.DataFrame | LoadedSample],
    bbtt_masks: dict[str, pd.DataFrame],
    shape_var: ShapeVar,
    channel: Channel,
    weight_key: str = "finalWeight",
    selection: dict | None = None,
) -> Hist:
    """
    Makes and fills a histogram for variable `var` using data in the `events` dict.

    Deprecated: use singleVarHist() with LoadedSample objects instead.

    Args:
        events (dict): a dict of events of format
          {sample1: {var1: np.array, var2: np.array, ...}, sample2: ...}
        shape_var (ShapeVar): ShapeVar object specifying the variable, label, binning, and (optionally) a blinding window.
        weight_key (str, optional): which weight to use from events, if different from 'weight'
        blind_region (list, optional): region to blind for data, in format [low_cut, high_cut].
          Bins in this region will be set to 0 for data.
        selection (dict, optional): if performing a selection first, dict of boolean arrays for
          each sample
    """
    samples = list(events_dict.keys())

    h = Hist(
        hist.axis.StrCategory(samples + [data_key], name="Sample"),
        shape_var.axis,
        storage="weight",
    )

    var = shape_var.var

    for sample in samples:
        events = events_dict[sample]
        if Samples.SAMPLES[sample].isData and var.endswith(("_up", "_down")):
            fill_var = "_".join(var.split("_")[:-2])  # remove _up/_down
        else:
            fill_var = var

        fill_data = {var: get_var_old(events, bbtt_masks[sample], fill_var)}
        weight = events[weight_key].to_numpy().squeeze()

        if selection is not None:
            sel = selection[sample]
            fill_data[var] = fill_data[var][sel]
            weight = weight[sel]

        if fill_data[var] is not None:
            h.fill(Sample=sample, **fill_data, weight=weight)

    data_hist = sum(h[skey, ...] for skey in channel.data_samples)
    h.view(flow=True)[utils.get_key_index(h, data_key)].value = data_hist.values(flow=True)
    h.view(flow=True)[utils.get_key_index(h, data_key)].variance = data_hist.variances(flow=True)

    if shape_var.blind_window is not None:
        utils.blindBins(h, shape_var.blind_window, data_key)

    return h


def prepare_systematic_view(events_dict, shift, year, channel, args, models):
    """An independent HH4b-style inference/selection pass for one nuisance.

    Overlay saved inputs, recompute assignments and derived quantities, then run
    the SAME trained model(s). Fixed analysis thresholds and vetoes are reused.
    """
    from bbtautau.postprocessing.systematics import apply_event_sfs, shifted_sample

    view = {
        key: shifted_sample(sample, shift) if shift and not sample.sample.isData else sample
        for key, sample in events_dict.items()
    }
    if shift:
        mc = {key: sample for key, sample in view.items() if not sample.sample.isData}
        bbtautau_assignment(mc)
        leptons_assignment(mc, dR_cut=LEPTON_CONE_DR)
        derive_lepton_variables(mc)
        derive_vbf_variables(mc)
        for sample in mc.values():
            if args.event_sfs:
                apply_event_sfs(sample, args.event_sfs)
        for model in dict.fromkeys(models or []):
            compute_or_load_bdt_preds(
                events_dict={year: mc},
                modelname=model,
                model_dir=args.model_dir,
                channel=channel,
                bdt_preds_dir=BDT_EVAL_DIR,
                tt_pres=args.tt_pres,
                test_mode=args.test_mode,
                unbiased_mc_eval=False,
                jshift=shift,
            )
    # Apply nominal parquet preselection independently on each view, after all
    # potential incoming MC events have survived loading and inference.
    from bbtautau.postprocessing.systematics import evaluate_filters

    for key, sample in list(view.items()):
        filters = sample.events.attrs.get("systematics_filters")
        if filters:
            view[key] = sample.copy_from_selection(evaluate_filters(sample.events, filters))
    if args.a_priori_channels:
        assign_lepton_channel(view)
        view = filter_samples_by_column(view, "lepton_channel", channel.key)
    if shift:  # leg-2 match with this view's selected lepton (nominal: done at loading)
        view = apply_leg2_match(view, year, channel)
    if args.a_priori_production_mode is not None:
        assign_production_mode(
            view,
            channel,
            args.a_priori_production_mode,
            args.vbf_mjj_cut,
            args.vbf_deta_cut,
        )
    if getattr(args, "trigger_sf", False):
        # Trigger SF on this view's channel events and (re-assigned, shifted) bb/tt jets, after the
        # event SFs. A shifted view starts from a copy of the nominal pool: with --event-sfs,
        # apply_event_sfs already rebuilt finalWeight without the trigger SF; otherwise undo the
        # copied nominal SF via the weight it was applied to.
        from bbtautau.postprocessing import corrections

        for sample in view.values():
            if sample.sample.isData or not len(sample.events):
                continue
            rebuilt = bool(shift and args.event_sfs)
            if not rebuilt and corrections.TRIGGER_SF_BASE_COL in sample.events:
                sample.events["finalWeight"] = sample.get_var(corrections.TRIGGER_SF_BASE_COL)
            corrections.apply_trigger_sfs(sample, year, channel)
    return view
