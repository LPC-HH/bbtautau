"""
Creates datacards for Higgs Combine using hist.Hist templates output from postprocessing.py
(1) Adds systematics for all samples,
(2) Sets up the default data-driven QCD background estimate ('rhalphabet' method)

Based on https://github.com/rkansal47/HHbbVV/blob/main/src/HHbbVV/postprocessing/CreateDatacard.py

Authors: Raghav Kansal
"""

from __future__ import annotations

# from utils import add_bool_arg
import argparse
import json
import logging
import pickle
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import rhalphalib as rl
from boostedhh.hh_vars import (
    LUMI,
    data_key,
    jmsr_keys,
    qcd_key,
)
from boostedhh.hh_vars import years as hh_years
from hist import Hist

from bbtautau.postprocessing.bbtautau_types import Channel
from bbtautau.postprocessing.corrections import txbb_pt_labels
from bbtautau.postprocessing.datacardHelpers import (
    ShapeVar,
    Syst,
    add_bool_arg,
    combine_templates,
    floor_empty_bins,
    get_effect_updown,
    rem_neg,
    sum_templates,
)
from bbtautau.postprocessing.Samples import (
    CHANNELS,
    SIGNALS,
    SM_SIGNALS,
    single_h_keys,
    ttbar_keys,
)
from bbtautau.postprocessing.systematics import (
    load_manifest,
    matched_template_tag,
    template_variation,
)
from bbtautau.userConfig import SHAPE_VAR

try:
    rl.util.install_roofit_helpers()
    rl.ParametericSample.PreferRooParametricHist = False
except Exception as e:
    logging.warning(f"RooFit helpers install failed (not an issue for VBF): {e}")

# logging.basicConfig(level=logging.DEBUG)
logging.basicConfig(level=logging.INFO)
adjust_posdef_yields = False


warnings.filterwarnings("ignore", message="CMS_bbtautau_boosted_.*mcstat.*")

parser = argparse.ArgumentParser()
parser.add_argument(
    "--templates-dir",
    default="",
    type=str,
    help="Template output directory containing the bmin_<N> folders",
)
parser.add_argument(
    "--ak8-matched-only",
    action="store_true",
    help="Read diagnostic templates written with --ak8-matched-only",
)
parser.add_argument(
    "--lepton-matched-only",
    action="store_true",
    help="Read diagnostic templates written with --lepton-matched-only",
)

add_bool_arg(parser, "sig-separate", "separate templates for signals and bgs", default=False)

parser.add_argument("--cards-dir", default="cards", type=str, help="output card directory")

add_bool_arg(
    parser,
    "template-systematics",
    "Read generated systematics manifests and attach their nuisances",
    default=True,
)
parser.add_argument(
    "--syst-correlations",
    type=str,
    default=None,
    help="JSON source -> 'all' or 'year'; overrides provisional manifest correlations",
)
parser.add_argument(
    "--shape-empty-bin-floor",
    type=float,
    default=1e-6,
    help="Positive nominal floor only for bins populated by shape variations",
)

parser.add_argument("--mcstats-threshold", default=100, type=float, help="mcstats threshold n_eff")
parser.add_argument(
    "--epsilon",
    default=1e-2,
    type=float,
    help="epsilon to avoid numerical errs - also used to decide whether to add mc stats error",
)
parser.add_argument(
    "--scale-templates", default=None, type=float, help="scale all templates for bias tests"
)
parser.add_argument(
    "--min-qcd-val", default=1e-3, type=float, help="clip the pass QCD to above a minimum value"
)
parser.add_argument(
    "--sigs",
    default=SM_SIGNALS,
    nargs="*",
    type=str,
    help="specify signals",
)
parser.add_argument(
    "--bgs",
    nargs="+",
    help=(
        "Background sample keys to include. Defaults to the full datacard background list. "
        "Include qcd to use the simulated QCD template."
    ),
)

parser.add_argument(
    "--channels",
    default="all",
    nargs="*",
    choices=list(CHANNELS.keys()) + ["all"],
    type=str,
    help="specify channels",
)

parser.add_argument(
    "--nTF",
    default=[0],
    type=int,
    nargs="*",
    help="order of polynomial for TF (used when --nTF-per-channel not set).",
)
parser.add_argument(
    "--nTF-per-channel",
    default=None,
    type=str,
    help='Per-channel TF orders: JSON file path or inline JSON. Format: {"ggfbbtt": {"hh": 0, "he": 1, "hm": 0}, "vbfbbtt": {...}}. Overrides --nTF when set.',
)
parser.add_argument(
    "--region",
    default="sr",
    choices=["sr", "vr"],
    type=str,
    help="'sr' (default): SR fit cards, <sig><ch>pass from template 'sr', <sig><ch>fail from "
    "'cr' + 'vr' summed (+ MCBlinded copies). "
    "'vr': VR fit cards, vr<ch>pass from 'vr', vr<ch>fail from 'cr', always unblinded, one model 'vr' per bmin "
    "(channels vr<ch>pass / vr<ch>fail, own TF from --nTF / --nTF-per-channel key 'vr'), "
    "no TXbb or tautau SF (error if given). Use a separate --model-name, e.g. <TAG>-vr-nTF0.",
)
parser.add_argument("--model-name", default=None, type=str, help="output model name")
parser.add_argument(
    "--bmin",
    default=None,
    type=int,
    help="Process only this bmin value (e.g. 10 → bmin_10). If omitted, process all bmin dirs.",
)
parser.add_argument(
    "-y",
    "--yes",
    action="store_true",
    help="Non-interactive: process all signal regions without prompting",
)
parser.add_argument(
    "--year",
    type=str,
    default="2022-2023",
    choices=hh_years + ["2022-2023"] + ["all"],
    help="years to make datacards for",
)
add_bool_arg(parser, "dd-dyjets", "use data-driven DY jets estimate", default=True)
add_bool_arg(parser, "mcstats", "add mc stats nuisances", default=True)
add_bool_arg(parser, "bblite", "use barlow-beeston-lite method", default=True)
add_bool_arg(parser, "unblinded", "unblinded so skip blinded parts", default=False)
add_bool_arg(parser, "jmsr", "Do JMS/JMR uncertainties", default=False)
add_bool_arg(parser, "jesr", "Do JES/JER uncertainties", default=False)
add_bool_arg(
    parser, "thu-hh", "Add THU_HH uncertainty; remove for HH inference framework", default=True
)
add_bool_arg(
    parser,
    "txbb-sf",
    "Add per-pT-bin TXbb SF shape nuisances (templates must be made with postprocessing.py --txbb-sf)",
    default=True,
)
add_bool_arg(
    parser,
    "trigger-sf",
    "Add trigger SF shape nuisances, pnetbb leg + one per second leg (templates must be made with "
    "postprocessing.py --trigger-sf)",
    default=True,
)
add_bool_arg(
    parser,
    "tautau-sf",
    "Apply a rate-only tautau tagger SF to all MC in the pass regions: scale by --tautau-sf-value "
    "and add one correlated asymmetric lnN from --tautau-sf-unc-{up,down}",
    default=False,
)
parser.add_argument("--tautau-sf-value", type=float, default=0.808, help="tautau SF central value")
parser.add_argument(
    "--tautau-sf-unc-up", type=float, default=0.039, help="absolute up uncertainty on the tautau SF"
)
parser.add_argument(
    "--tautau-sf-unc-down",
    type=float,
    default=0.036,
    help="absolute down uncertainty on the tautau SF",
)
parser.add_argument(
    "--lnN-template-samples",
    nargs="*",
    default=["wjets"],
    help="Samples (base names, e.g. wjets) whose template systematics (kinematic and weight shifts) "
    "enter as normalisation only: per channel, the clipped sum(up or down) / sum(nominal) scales the "
    "nominal shape. For low-MC-statistics samples, where single events make the varied shapes noisy",
)
args = parser.parse_args()

if (args.ak8_matched_only or args.lepton_matched_only) and args.sig_separate:
    parser.error("Matched-only modes require templates with signal and backgrounds in one file")

VR_MODE = args.region == "vr"
if VR_MODE:
    # VR fit: unblinded, no SFs (decided 2026-10-13, untracked_utils/notes/control_region_plan.md)
    if args.txbb_sf or args.tautau_sf:
        parser.error("--region vr: --txbb-sf / --tautau-sf are not applied in the VR; drop them")
    if args.model_name is None:
        parser.error("--region vr: give a separate VR card tag, e.g. --model-name <TAG>-vr-nTF0")
    if not args.unblinded:
        logging.info("--region vr: unblinded cards (no MCBlinded copies)")
    args.unblinded = True

# Parse --nTF-per-channel if provided
nTF_per_channel: dict | None = None
if args.nTF_per_channel is not None:
    raw = args.nTF_per_channel.strip()
    if raw.startswith("{"):
        nTF_per_channel = json.loads(raw)
    else:
        with Path.open(raw) as f:
            nTF_per_channel = json.load(f)
    logging.info(f"Per-channel TF orders: {nTF_per_channel}")
    for sr_key, ch_orders in nTF_per_channel.items():
        for ch_key, order in ch_orders.items():
            if ch_key not in CHANNELS:
                raise ValueError(
                    f"nTF-per-channel: unknown channel '{ch_key}' for {sr_key}. "
                    f"Valid: {list(CHANNELS.keys())}"
                )
            if not isinstance(order, int) or order < 0:
                raise ValueError(
                    f"nTF-per-channel: order for {sr_key}/{ch_key} must be non-negative int, got {order}"
                )


CMS_PARAMS_LABEL = "CMS_bbtautau_boosted"
MCB_LABEL = "MCBlinded"
qcd_data_key = "qcd_datadriven"
blind_window = SHAPE_VAR["blind_window"]

print("Transfer factors:", args.nTF)
if nTF_per_channel is not None:
    print("Per-channel TF orders (overrides --nTF):", nTF_per_channel)

# Card pass region(s) (fit-role keys, see fit_role_templates). VR fit: "vrpass" (from template
# "vr"); note "pass" in "vrpass" is True, so it is treated as a pass region everywhere below
# (signal kept, pass_only systs - none active in the VR).
signal_regions = ["vrpass"] if VR_MODE else ["pass"]


def card_region(region: str) -> str:
    """Region name used in card channel / parameter names. Identity for the SR; in the VR the
    model prefix is already 'vr', so template region 'vrpass' becomes 'pass' (vr<ch>pass)."""
    return region.replace("vrpass", "pass") if VR_MODE else region


channels = (
    list(CHANNELS.values()) if args.channels == "all" else [CHANNELS[ch] for ch in args.channels]
)

# (name in templates, name in cards)
mc_samples = OrderedDict(
    [
        ("ttbarsl", "ttbarsl"),
        ("ttbarll", "ttbarll"),
        ("ttbarhad", "ttbarhad"),
        # ("dyjets", "dyjets"),
        ("wjets", "wjets"),
        ("zjets", "zjets"),
        ("hbb", "hbb"),
    ]
)

mc_samples_sig = OrderedDict(
    [
        ("ggfbbtt", "ggHH_kl_1_kt_1_13p6TeV_hbbhtt"),
        ("ggfbbtt-kl0p00", "ggHH_kl_0_kt_1_13p6TeV_hbbhtt"),
        ("ggfbbtt-kl2p45", "ggHH_kl_2p45_kt_1_13p6TeV_hbbhtt"),
        ("ggfbbtt-kl5p00", "ggHH_kl_5_kt_1_13p6TeV_hbbhtt"),
        ("vbfbbtt", "qqHH_CV_1_C2V_1_kl_1_13p6TeV_hbbhtt"),
        ("vbfbbtt-k2v0", "qqHH_CV_1_C2V_0_kl_1_13p6TeV_hbbhtt"),
        ("vbfbbtt-kv1p74-k2v1p37-kl14p4", "qqHH_CV_1p74_C2V_1p37_kl_14p4_13p6TeV_hbbhtt"),
        ("vbfbbtt-kvm0p012-k2v0p03-kl10p2", "qqHH_CV_m0p012_C2V_0p03_kl_10p2_13p6TeV_hbbhtt"),
        ("vbfbbtt-kvm0p758-k2v1p44-klm19p3", "qqHH_CV_m0p758_C2V_1p44_kl_m19p3_13p6TeV_hbbhtt"),
        (
            "vbfbbtt-kvm0p962-k2v0p959-klm1p43",
            "qqHH_CV_m0p962_C2V_0p959_kl_m1p43_13p6TeV_hbbhtt",
        ),
        ("vbfbbtt-kvm1p21-k2v1p94-klm0p94", "qqHH_CV_m1p21_C2V_1p94_kl_m0p94_13p6TeV_hbbhtt"),
        ("vbfbbtt-kvm1p6-k2v2p72-klm1p36", "qqHH_CV_m1p6_C2V_2p72_kl_m1p36_13p6TeV_hbbhtt"),
        ("vbfbbtt-kvm1p83-k2v3p57-klm3p39", "qqHH_CV_m1p83_C2V_3p57_kl_m3p39_13p6TeV_hbbhtt"),
        ("vbfbbtt-kvm2p12-k2v3p87-klm5p96", "qqHH_CV_m2p12_C2V_3p87_kl_m5p96_13p6TeV_hbbhtt"),
    ]
)

if args.bgs is not None:
    if qcd_key in args.bgs:
        mc_samples[qcd_key] = qcd_key
    unknown_bgs = sorted(set(args.bgs) - mc_samples.keys())
    if unknown_bgs:
        parser.error(f"Unknown background(s) for --bgs: {', '.join(unknown_bgs)}")
    mc_samples = OrderedDict((key, name) for key, name in mc_samples.items() if key in args.bgs)

bg_keys = list(mc_samples.keys())
if qcd_key in bg_keys:
    logging.info("Using the simulated QCD template")

# Signal processes in the cards: the samples of SIGNALS selected by --sigs (default SM_SIGNALS),
# one process per channel, named <sample><channel> (e.g. ggfbbtthh) as in the HH combination.
sig_keys = []
hist_names = {}  # names of hist files for the samples

for key in SIGNALS:
    if args.sigs is None or key in args.sigs:
        for channel in channels:
            mc_samples[f"{key}{channel.key}"] = mc_samples_sig[key]
            sig_keys.append(f"{key}{channel.key}")

# The same card signal processes split by production mode, for the ggF-/VBF-only theory
# uncertainties below (pdf_Higgs_ggHH / THU_HH vs pdf_Higgs_qqHH / QCDscale_qqHH).
ggf_sig_keys = [key for key in sig_keys if key.startswith("ggf")]
vbf_sig_keys = [key for key in sig_keys if key.startswith("vbf")]


all_mc = list(mc_samples.keys())


if args.year == "all":
    years = hh_years
elif args.year == "2022-2023":
    years = [year for year in hh_years if year != "2024"]
else:
    years = [args.year]

full_lumi = np.sum([LUMI[y] for y in years])

# jmsr_keys = sig_keys + ["vhtobb", "zz", "nozzdiboson"]


br_hbb_values = {key: 1.0124**2 for key in sig_keys}
br_hbb_values.update({key: 1.0124 for key in single_h_keys})
br_hbb_values_down = {key: 0.9874**2 for key in sig_keys}
br_hbb_values_down.update({key: 0.9874 for key in single_h_keys})
# dictionary of nuisance params -> (modifier, samples affected by it, value)
nuisance_params = {
    # https://gitlab.cern.ch/hh/naming-conventions#experimental-uncertainties
    # https://gitlab.cern.ch/hh/naming-conventions#theory-uncertainties
    "BR_hbb": Syst(
        prior="lnN",
        samples=sig_keys + single_h_keys,
        value=br_hbb_values,
        value_down=br_hbb_values_down,
        diff_samples=True,
    ),
    "pdf_gg": Syst(prior="lnN", samples=ttbar_keys, value=1.042),
    # "pdf_qqbar": Syst(prior="lnN", samples=["ST"], value=1.027),
    "pdf_Higgs_ggHH": Syst(prior="lnN", samples=ggf_sig_keys, value=1.030),
    "pdf_Higgs_qqHH": Syst(prior="lnN", samples=vbf_sig_keys, value=1.021),
    # TODO: add these for single Higgs backgrounds
    # "pdf_Higgs_gg": Syst(prior="lnN", samples=ggfh_keys, value=1.019),
    "QCDscale_ttbar": Syst(
        prior="lnN",
        samples=ttbar_keys,
        # value={"ST": 1.03, "ttbar": 1.024},
        value={"ttbarhad": 1.03, "ttbarsl": 1.03, "ttbarll": 1.03},
        # value_down={"ST": 0.978, "ttbar": 0.965},
        value_down={"ttbarhad": 0.978, "ttbarsl": 0.978, "ttbarll": 0.978},
        diff_samples=True,
    ),
    "QCDscale_qqHH": Syst(prior="lnN", samples=vbf_sig_keys, value=1.0003, value_down=0.9996),
    "THU_HH": Syst(
        prior="lnN",
        samples=ggf_sig_keys,
        value={
            "ggfbbtt": 1.06,
            "ggfbbtt-kl0p00": 1.08,
            "ggfbbtt-kl2p45": 1.06,
            "ggfbbtt-kl5p00": 1.18,
        },
        value_down={
            "ggfbbtt": 0.77,
            "ggfbbtt-kl0p00": 0.82,
            "ggfbbtt-kl2p45": 0.75,
            "ggfbbtt-kl5p00": 0.87,
        },
        diff_samples=True,
    ),
    # apply 2022 uncertainty to all MC (until 2023 rec.)
    "lumi_2022": Syst(prior="lnN", samples=all_mc, value=1.014),
}
if not args.thu_hh:
    del nuisance_params["THU_HH"]

# rate-only tautau tagger SF on all MC in the pass regions; the central value scales the
# templates in fill_regions, the lnN carries the relative uncertainty
TAUTAU_SF = args.tautau_sf_value if args.tautau_sf else 1.0
if args.tautau_sf:
    nuisance_params[f"{CMS_PARAMS_LABEL}_tautau_sf"] = Syst(
        prior="lnN",
        samples=all_mc,
        value=1 + args.tautau_sf_unc_up / args.tautau_sf_value,
        value_down=1 - args.tautau_sf_unc_down / args.tautau_sf_value,
        pass_only=True,
    )

nuisance_params_dict = {
    param: rl.NuisanceParameter(param, syst.prior) for param, syst in nuisance_params.items()
}

# dictionary of correlated shape systematics: name in templates -> name in cards, etc.
corr_year_shape_systs = {
    # "JES": Syst(name="CMS_scale_j", prior="shape", samples=all_mc),
    # "FSRPartonShower": Syst(name="ps_fsr", prior="shape", samples=sig_keys, samples_corr=True),
    # "ISRPartonShower": Syst(name="ps_isr", prior="shape", samples=sig_keys, samples_corr=True),
    "scale": Syst(
        name=f"{CMS_PARAMS_LABEL}_QCDScaleacc",
        prior="shape",
        samples=sig_keys,  # + ["ttbar"],  # FIXME: add back ttbar later
        samples_corr=True,
        separate_prod_modes=True,
    ),
    "pdf": Syst(
        name=f"{CMS_PARAMS_LABEL}_PDFacc",
        prior="shape",
        samples=sig_keys,
        samples_corr=True,
        separate_prod_modes=True,
    ),
}

if args.txbb_sf:
    # one shape nuisance per calibration pT bin, correlated across years/channels
    # (template variations named "<sample>_txbb_<ptlabel>_{up,down}", see corrections.py).
    # SR pass only: the templates have no TXbb SF (and no variations) in the fail region.
    for pt_label in txbb_pt_labels(years[0]):
        corr_year_shape_systs[f"txbb_{pt_label}"] = Syst(
            name=f"{CMS_PARAMS_LABEL}_txbb_sf_{pt_label}",
            prior="shape",
            samples=sig_keys + single_h_keys,
            pass_only=True,
        )

# second trigger leg (HLTs.MENU key) of each channel: its nuisance only acts in that channel
# (+ the tau ID SF of the ditau leg, corrections.TAU_ID_SYST)
TRIGGER_LEG2_CHANNEL = {
    "trigger_ditau": "hh",
    "trigger_muiso24": "hm",
    "trigger_ele30": "he",
    "trigger_ditau_tauid": "hh",
}

if args.trigger_sf:
    # as HH4b: one shape nuisance on all MC, correlated across years, samples and regions
    # (template variations "<sample>_trigger_{up,down}", see corrections.apply_trigger_sfs)
    corr_year_shape_systs["trigger"] = Syst(
        name=f"{CMS_PARAMS_LABEL}_trigger", prior="shape", samples=all_mc
    )
    for skey in TRIGGER_LEG2_CHANNEL:
        corr_year_shape_systs[skey] = Syst(
            name=f"{CMS_PARAMS_LABEL}_{skey}", prior="shape", samples=all_mc
        )

uncorr_year_shape_systs = {
    # "pileup": Syst(name="CMS_pileup", prior="shape", samples=all_mc),
    "JER": Syst(
        name="CMS_res_j",
        prior="shape",
        samples=all_mc,
        convert_shape_to_lnN=True,
        uncorr_years={
            "2022": ["2022"],
            "2022EE": ["2022EE"],
            "2023": ["2023"],
            "2023BPix": ["2023BPix"],
        },
    ),
    "JMS": Syst(
        name=f"{CMS_PARAMS_LABEL}_jms",
        prior="shape",
        samples=jmsr_keys,
        uncorr_years={
            "2022": ["2022"],
            "2022EE": ["2022EE"],
            "2023": ["2023"],
            "2023BPix": ["2023BPix"],
        },
    ),
    "JMR": Syst(
        name=f"{CMS_PARAMS_LABEL}_jmr",
        prior="shape",
        samples=jmsr_keys,
        uncorr_years={
            "2022": ["2022"],
            "2022EE": ["2022EE"],
            "2023": ["2023"],
            "2023BPix": ["2023BPix"],
        },
    ),
}

if not args.jmsr:
    del uncorr_year_shape_systs["JMR"]
    del uncorr_year_shape_systs["JMS"]

if not args.jesr:
    # del corr_year_shape_systs["JES"]
    del uncorr_year_shape_systs["JER"]

shape_systs_dict = {}
for skey, syst in corr_year_shape_systs.items():
    if not syst.samples_corr:
        # separate nuisance param for each affected sample
        for sample in syst.samples:
            if sample not in mc_samples:
                continue
            shape_systs_dict[f"{skey}_{sample}"] = rl.NuisanceParameter(
                f"{syst.name}_{mc_samples[sample]}", "lnN" if syst.convert_shape_to_lnN else "shape"
            )
    elif syst.decorrelate_regions:
        # separate nuisance param for each region
        for region in signal_regions + ["fail"]:
            shape_systs_dict[f"{skey}_{region}"] = rl.NuisanceParameter(
                f"{syst.name}_{region}", "lnN" if syst.convert_shape_to_lnN else "shape"
            )
    elif syst.separate_prod_modes:
        # separate nuisance param for each production mode
        for prod_mode in ["ggHH", "qqHH"]:
            shape_systs_dict[f"{skey}_{prod_mode}"] = rl.NuisanceParameter(
                f"{syst.name}_{prod_mode}", "lnN" if syst.convert_shape_to_lnN else "shape"
            )
    else:
        shape_systs_dict[skey] = rl.NuisanceParameter(
            syst.name, "lnN" if syst.convert_shape_to_lnN else "shape"
        )
for skey, syst in uncorr_year_shape_systs.items():
    for uncorr_label in syst.uncorr_years:
        shape_systs_dict[f"{skey}_{uncorr_label}"] = rl.NuisanceParameter(
            f"{syst.name}_{uncorr_label}", "lnN" if syst.convert_shape_to_lnN else "shape"
        )


# Template pkl keys name the PHYSICAL regions ("sr", "cr", "vr", + "<key>MCBlinded"); card
# channels name the FIT ROLES ("pass", "fail"; "vrpass" internally in the VR fit). Legacy keys
# (templates made before 2026-10-21) are aliased to the physical ones right after loading.
LEGACY_REGION_ALIASES = {"vrpass": "vr", "pass": "sr", "fail": "cr"}  # "vrpass" checked first


def read_template_systematics(
    templates_dir, years, correlations, parameters, *, template_suffix=""
):
    """Group manifest entries into shared or year-specific shape nuisances."""
    by_source = {}
    missing_years = []
    for year in years:
        path = Path(templates_dir) / f"{year}{template_suffix}_systematics.json"
        if not template_suffix and not path.exists():
            missing_years.append(year)
            continue
        manifest = load_manifest(path)
        if manifest["year"] != year:
            raise ValueError(f"Wrong year in {path}")
        for source, spec in manifest["nuisances"].items():
            by_source.setdefault(source, {})[year] = spec

    if by_source and missing_years:
        raise ValueError(f"{templates_dir}: missing systematics manifests for {missing_years}")
    nuisances = []
    for source, by_year in by_source.items():
        policy = {correlations.get(source, spec["correlation"]) for spec in by_year.values()}
        if policy not in ({"all"}, {"year"}):
            raise ValueError(f"Invalid or inconsistent correlation for {source}: {policy}")
        name = {"JES": "CMS_scale_j", "JER": "CMS_res_j"}.get(
            source, f"{CMS_PARAMS_LABEL}_{source}"
        )
        groups = (
            {name: by_year}
            if policy == {"all"}
            else {f"{name}_{year}": {year: spec} for year, spec in by_year.items()}
        )
        for name, active_years in groups.items():
            if name not in parameters:
                parameters[name] = rl.NuisanceParameter(name, "shape")
            nuisances.append((source, active_years, parameters[name]))
    return nuisances


def normalize_region_keys(templates: dict[str, Hist], templates_path: str) -> dict[str, Hist]:
    """Rename legacy template keys (pass/fail/vrpass[...]) to physical ones (sr/cr/vr[...])."""
    out = {}
    for key, h in templates.items():
        new_key = key
        for old, new in LEGACY_REGION_ALIASES.items():
            if key.startswith(old):
                new_key = new + key[len(old) :]
                break
        if new_key in out or (new_key != key and new_key in templates):
            raise ValueError(f"{templates_path}: both legacy and new key for region '{new_key}'")
        out[new_key] = h
    return out


def fit_role_templates(templates: dict[str, Hist], templates_path: str) -> dict[str, Hist]:
    """Map physical regions to the fit roles used below (same suffixes, e.g. MCBlinded):
    --region sr: pass = sr, fail = cr + vr;  --region vr: vrpass = vr, fail = cr.
    Pre-2026-10-13 templates have no VR (their 'fail' is the old SR complement): error."""
    raw_keys = sorted(templates)
    templates = normalize_region_keys(templates, templates_path)
    if not any(k.startswith("vr") for k in templates):
        raise ValueError(
            f"{templates_path} has no VR templates ('vr'/'vrpass'; keys: {raw_keys}). "
            "Templates made before 2026-10-13 have a 'fail' = SR complement and no VR; the "
            f"--region {args.region} setup (SR fit: CR + VR denominator; VR fit: VR pass) needs "
            "templates with CR and VR. Remake the templates."
        )
    roles = {}
    for key, h in templates.items():
        if key.startswith("cr"):
            suffix = key[2:]
            if VR_MODE:
                roles["fail" + suffix] = h
            else:
                # Hist sum with weight storage: values and variances (MC stat) add
                roles["fail" + suffix] = h + templates["vr" + suffix]
        elif key.startswith("sr") and not VR_MODE:
            roles["pass" + key[2:]] = h
        elif key.startswith("vr") and VR_MODE:
            roles["vrpass" + key[2:]] = h
    return roles


def get_templates(
    templates_dir: str,
    years: list[str],
    sig_separate: bool,
    scale: float | None = None,
    *,
    template_suffix: str = "",
):
    """Loads templates, combines bg and sig templates if separate, sums across all years"""
    templates_dict: dict[str, dict[str, Hist]] = {}

    if not sig_separate:
        # signal and background templates in same hist, just need to load and sum across years
        for year in years:
            path = Path(templates_dir) / f"{year}{template_suffix}_templates.pkl"
            with path.open("rb") as f:
                templates_dict[year] = rem_neg(fit_role_templates(pickle.load(f), f.name))
    else:
        # signal and background in different hists - need to combine them into one hist
        for year in years:
            with Path(f"{templates_dir}/backgrounds/{year}_templates.pkl").open("rb") as f:
                bg_templates = rem_neg(fit_role_templates(pickle.load(f), f.name))

            sig_templates = []

            for sig_key in sig_keys:
                with Path(f"{templates_dir}/{hist_names[sig_key]}/{year}_templates.pkl").open(
                    "rb"
                ) as f:
                    sig_templates.append(rem_neg(fit_role_templates(pickle.load(f), f.name)))

            templates_dict[year] = combine_templates(bg_templates, sig_templates)

    if scale is not None and scale != 1:
        for year in templates_dict:
            for key in templates_dict[year]:
                templates_dict[year][key] = templates_dict[year][key] * scale

    # Shifted regions are read per year by get_year_updown; only fit roles are summed.
    nominal_regions = {"pass", "fail", "vrpass"}
    templates_summed = sum_templates(
        {
            year: {k: h for k, h in regions.items() if k.removesuffix(MCB_LABEL) in nominal_regions}
            for year, regions in templates_dict.items()
        },
        years,
    )
    return templates_dict, templates_summed


def get_year_updown(templates_dict, sample, region, source, active_years):
    """Sum Up/Down across years, varying only eras that declare this sample."""
    return [
        sum(
            (
                template_variation(
                    regions, region, sample, source, direction, active_years[year]["kind"]
                )
                if year in active_years and sample in active_years[year]["samples"]
                else regions[region][sample, ...].values()
            )
            for year, regions in templates_dict.items()
        )
        for direction in ("up", "down")
    ]


def fill_regions(
    model: rl.Model,
    sr_key: str,
    channel: rl.Channel,
    regions: list[str],
    templates_dict: dict,
    templates_summed: dict,
    mc_samples: dict[str, str],
    nuisance_params: dict[str, Syst],
    nuisance_params_dict: dict[str, rl.NuisanceParameter],
    corr_year_shape_systs: dict[str, Syst],
    shape_systs_dict: dict[str, rl.NuisanceParameter],
    bblite: bool = True,
    template_systs=(),
):
    """Fill samples per region including given rate, shape and mcstats systematics.
    Ties "MCBlinded" and "nonblinded" mc stats parameters together.

    Args:
        model (rl.Model): rhalphalib model
        sr_key: str: signal region key (ggfbbtt or vbfbbtt etc.)
        regions (List[str]): list of regions to fill
        templates_dict (Dict): dictionary of all templates
        templates_summed (Dict): dictionary of templates summed across years
        mc_samples (Dict[str, str]): dict of mc samples and their names in the given templates -> card names
        nuisance_params (Dict[str, Tuple]): dict of nuisance parameter names and tuple of their
          (modifier, samples affected by it, value)
        nuisance_params_dict (Dict[str, rl.NuisanceParameter]): dict of nuisance parameter names
          and NuisanceParameter object
        corr_year_shape_systs (Dict[str, Tuple]): dict of shape systs (correlated across years)
          and tuple of their (name in cards, samples affected by it)
        shape_systs_dict (Dict[str, rl.NuisanceParameter]): dict of shape syst names and
          NuisanceParameter object
        pass_only (List[str]): list of systematics which are only applied in the pass region(s)
        bblite (bool): use Barlow-Beeston-lite method or not (single mcstats param across MC samples)
    """

    logging.info(channel.key)
    for region in regions:
        region_templates = templates_summed[region]

        pass_region = "pass" in region
        region_noblinded = region.split(MCB_LABEL)[0]

        logging.info(f"\tStarting region: {region}")
        # can't have '_'s in name
        ch = rl.Channel(sr_key + channel.key + card_region(region).replace("_", ""))
        model.addChannel(ch)

        for sample_name, card_name in mc_samples.items():
            # don't add signals in fail regions
            if sample_name in sig_keys:
                if not pass_region:
                    logging.info(f"\t\tSkipping {sample_name} in {region} region")
                    continue

                if sample_name[-2:] != channel.key:
                    continue

            logging.info(f"\t\tTemplates for: {sample_name}")

            sample_template = region_templates[sample_name, :]
            # tautau SF only in the pass regions (fail regions are not tt-tagged)
            rate_sf = TAUTAU_SF if pass_region else 1.0
            sample_template = sample_template * rate_sf

            # Collect variations before creating the TemplateSample, as in HH4b.
            variations = []
            for source, syst in corr_year_shape_systs.items():
                if not source.startswith(("txbb_", "trigger")) or sample_name not in syst.samples:
                    continue
                if TRIGGER_LEG2_CHANNEL.get(source, channel.key) != channel.key:
                    continue
                if syst.pass_only and not pass_region:
                    continue
                if (
                    source == "trigger_ditau_tauid"
                    and f"{sample_name}_{source}_up" not in region_templates.axes[0]
                ):
                    # templates made before the tau ID SF was part of the ditau leg
                    logging.warning(f"No {source} variation for {sample_name} in {region}")
                    continue
                up, down = (
                    region_templates[f"{sample_name}_{source}_{d}", ...].values() * rate_sf
                    for d in ("up", "down")
                )
                variations.append((shape_systs_dict[source], up, down, syst.convert_shape_to_lnN))

            for source, active_years, param in template_systs:
                if not any(sample_name in spec["samples"] for spec in active_years.values()):
                    continue
                up, down = get_year_updown(
                    templates_dict, sample_name, region, source, active_years
                )
                # True = lnN (rate only); signals carry the channel suffix (ggfbbtthh), backgrounds not
                to_lnN = sample_name.removesuffix(channel.key) in args.lnN_template_samples
                variations.append((param, up * rate_sf, down * rate_sf, to_lnN))

            floor_bins = None
            if variations:
                nominal, floor_bins = floor_empty_bins(
                    sample_template.values(),
                    [(up, down) for _, up, down, lnN in variations if not lnN],
                    args.shape_empty_bin_floor,
                )
                sample_template.values()[...] = nominal

            stype = rl.Sample.SIGNAL if sample_name in sig_keys else rl.Sample.BACKGROUND
            sample = rl.TemplateSample(ch.name + "_" + card_name, stype, sample_template)

            # ttbar rate_param
            # if sample_name in rate_params and region_noblinded in rate_params[sample_name]:
            #     rate_param = rate_params[sample_name][region_noblinded]
            #     sample.setParamEffect(rate_param, 1 * rate_param)

            # # rate params per signal to freeze them for individual limits
            # if stype == rl.Sample.SIGNAL and len(sig_keys) > 1:
            #     srate = rate_params[sample_name]
            #     sample.setParamEffect(srate, 1 * srate)

            # nominal values, errors
            values_nominal = np.maximum(sample_template.values(), 0.0)

            mask = values_nominal > 0
            errors_nominal = np.ones_like(values_nominal)
            errors_nominal[mask] = (
                1.0 + np.sqrt(sample_template.variances()[mask]) / values_nominal[mask]
            )

            logging.debug(f"nominal   : {values_nominal}")
            logging.debug(f"error     : {errors_nominal}")

            if not bblite and args.mcstats:
                # set mc stat uncs
                logging.info(f"setting autoMCStats for {sample_name} in {region}")

                # tie MC stats parameters together in blinded and "unblinded" region
                stats_sample_name = f"{CMS_PARAMS_LABEL}_{region}_{card_name}"
                sample.autoMCStats(
                    sample_name=stats_sample_name,
                    # this function uses a different threshold convention from combine
                    threshold=np.sqrt(1 / args.mcstats_threshold),
                    epsilon=args.epsilon,
                )

            # rate systematics
            for skey, syst in nuisance_params.items():
                if sample_name not in syst.samples or (not pass_region and syst.pass_only):
                    continue

                logging.info(f"\t\t\tGetting {skey} rate")

                param = nuisance_params_dict[skey]

                val, val_down = syst.value, syst.value_down
                if syst.diff_regions:
                    val = val[region]
                    val_down = val_down[region] if val_down is not None else val_down
                if syst.diff_samples:
                    lookup_key = sample_name
                    if lookup_key not in val:
                        # Some params (e.g. THU_HH) use base names (ggfbbtt) not channel-specific (ggfbbtthe)
                        for chan in channels:
                            if sample_name.endswith(chan.key):
                                lookup_key = sample_name[: -len(chan.key)]
                                break
                    val = val[lookup_key]
                    val_down = val_down[lookup_key] if val_down is not None else val_down

                sample.setParamEffect(param, val, effect_down=val_down)

            for param, values_up, values_down, convert_to_lnN in variations:
                logger = logging.getLogger(f"validate_shapes_{region}_{sample_name}_{param.name}")
                effect_up, effect_down = get_effect_updown(
                    values_nominal,
                    values_up,
                    values_down,
                    mask,
                    logger,
                    args.epsilon,
                    convert_to_lnN,
                    floor_bins=floor_bins,
                )
                sample.setParamEffect(param, effect_up, effect_down)

            ch.addSample(sample)

        if bblite and args.mcstats:
            # tie MC stats parameters together in blinded and "unblinded" region
            channel_name = card_region(region_noblinded)
            ch.autoMCStats(
                channel_name=f"{CMS_PARAMS_LABEL}_{sr_key}{channel.key}{channel_name}",
                threshold=args.mcstats_threshold,
                epsilon=args.epsilon,
            )

        # data observed
        ch.setObservation(region_templates[data_key, :])


def alphabet_fit(
    model: rl.Model,
    fail_prefix: str,
    channel: Channel,
    shape_vars: dict[str, list[ShapeVar]],
    fail_templates_summed: dict,
    pass_templates_summed: dict[str, dict],
    scale: float | None = None,
    min_qcd_val: float | None = None,
    unblinded: bool = False,
):
    """Data-driven QCD: one fail region per channel (``<fail_prefix><ch>fail``) with one set of
    free per-bin QCD parameters, shared by every signal category; each category's pass region
    (``<sr_key><ch>pass``) gets its own transfer factor applied to that shared fail QCD.

    Args:
        fail_prefix: prefix of the shared fail channel ("" in the SR fit, "vr" in the VR fit)
        shape_vars: per signal category, its shape vars (TF orders may differ per category)
        fail_templates_summed: templates (summed over years) providing the fail region
        pass_templates_summed: per signal category, its templates providing the pass region(s)
    """
    print(model)

    shape_var = next(iter(shape_vars.values()))[0]
    m_obs = rl.Observable(shape_var.name, shape_var.bins)

    ##########################
    # Setup fail region first
    ##########################

    # Independent nuisances to float QCD in each fail bin
    qcd_params = np.array(
        [
            rl.IndependentParameter(
                f"{CMS_PARAMS_LABEL}_tf_dataResidual_{fail_prefix}{channel.key}Bin{i}", 0
            )
            for i in range(m_obs.nbins)
        ]
    )

    fail_qcd_samples = {}

    blind_strs = [""] if unblinded else ["", MCB_LABEL]
    for blind_str in blind_strs:
        failChName = f"{fail_prefix}{channel.key}fail{blind_str}".replace("_", "")
        logging.info(f"Setting up fail region {failChName}")
        failCh = model[failChName]

        # sideband fail
        # was integer, and numpy complained about subtracting float from it
        initial_qcd = failCh.getObservation().astype(float)
        for sample in failCh:
            # don't subtract signals (#TODO: do we want to subtract SM signal?)
            if sample.sampletype == rl.Sample.SIGNAL:
                continue
            logging.debug(
                f"subtracting {sample._name}={sample.getExpectation(nominal=True)} from qcd"
            )
            initial_qcd -= sample.getExpectation(nominal=True)

        if np.any(initial_qcd < 0.0):
            logging.warning(f"initial_qcd negative for some bins.. {initial_qcd}")
            initial_qcd = np.maximum(initial_qcd, 1e-6)

        # idea here is that the error should be 1/sqrt(N), so parametrizing it as (1 + 1/sqrt(N))^qcdparams
        # will result in qcdparams errors ~±1
        # but because qcd is poorly modelled we're scaling sigma scale

        sigmascale = 10  # to scale the deviation from initial
        if scale is not None:
            sigmascale *= scale

        scaled_params = (
            initial_qcd * (1 + sigmascale / np.maximum(1.0, np.sqrt(initial_qcd))) ** qcd_params
        )

        # add samples
        fail_qcd = rl.ParametericSample(
            f"{failChName}_{CMS_PARAMS_LABEL}_qcd_datadriven",
            rl.Sample.BACKGROUND,
            m_obs,
            scaled_params,
        )
        failCh.addSample(fail_qcd)

        fail_qcd_samples[blind_str] = fail_qcd

    ##########################
    # Now do signal regions
    ##########################

    # Can count the bkg just once for all signal regions
    data_qcd_fail = fail_templates_summed["fail"][data_key, :].sum().value - np.sum(
        [fail_templates_summed["fail"][bg_key, :].sum().value for bg_key in bg_keys]
    )

    for sr_key, templates_summed in pass_templates_summed.items():
        sr_shape_var = shape_vars[sr_key][0]
        for sr in signal_regions:
            # QCD overall pass / fail efficiency
            data_qcd_pass = templates_summed[sr][data_key, :].sum().value - TAUTAU_SF * np.sum(
                [templates_summed[sr][bg_key, :].sum().value for bg_key in bg_keys]
            )

            print(sr_key, data_qcd_pass, data_qcd_fail)
            qcd_eff = data_qcd_pass / data_qcd_fail
            logging.info(f"{sr_key} qcd eff {qcd_eff:.8f}")

            # transfer factor
            tf_dataResidual = rl.BasisPoly(
                f"{CMS_PARAMS_LABEL}_tf_dataResidual_{sr_key}{channel.key}{card_region(sr)}",
                (sr_shape_var.orders[sr],),
                [sr_shape_var.name],
                basis="Bernstein",
                limits=(-20, 20),
                square_params=True,
            )
            tf_dataResidual_params = tf_dataResidual(sr_shape_var.scaled)
            tf_params_pass = qcd_eff * tf_dataResidual_params  # scale params initially by qcd eff

            for blind_str in blind_strs:
                passChName = f"{sr_key}{channel.key}{card_region(sr)}{blind_str}".replace("_", "")
                passCh = model[passChName]

                pass_qcd = rl.TransferFactorSample(
                    f"{passChName}_{CMS_PARAMS_LABEL}_qcd_datadriven",
                    rl.Sample.BACKGROUND,
                    tf_params_pass,
                    fail_qcd_samples[blind_str],
                    min_val=min_qcd_val,
                )
                passCh.addSample(pass_qcd)


def createDatacardAlphabet(
    args,
    model: rl.Model,
    channel: rl.Channel,
    fail_prefix: str,
    inputs: dict[str, dict],
):
    """Add one channel to ``model``: the pass region(s) of every signal category in ``inputs``
    (``{sr_key: {templates_dict, templates_summed, shape_vars, template_systs}}``) and a single
    shared fail region, filled from the first category (CR/VR are identical in all of them)."""
    # (pass, fail) x (unblinded, blinded)
    blind_strs = [""] if args.unblinded else ["", MCB_LABEL]
    pass_regions = [f"{sr}{b}" for sr in signal_regions for b in blind_strs]
    fail_regions = [f"fail{b}" for b in blind_strs]

    common_args = [
        mc_samples,
        nuisance_params,
        nuisance_params_dict,
        corr_year_shape_systs,
        shape_systs_dict,
        args.bblite,
    ]

    # Fill templates per sample, incl. systematics
    for sr_key, inp in inputs.items():
        fill_regions(
            model,
            sr_key,
            channel,
            pass_regions,
            inp["templates_dict"],
            inp["templates_summed"],
            *common_args,
            inp["template_systs"],
        )
    fail_inp = next(iter(inputs.values()))
    fill_regions(
        model,
        fail_prefix,
        channel,
        fail_regions,
        fail_inp["templates_dict"],
        fail_inp["templates_summed"],
        *common_args,
        fail_inp["template_systs"],
    )

    if qcd_key not in bg_keys:
        alphabet_fit(
            model,
            fail_prefix,
            channel,
            {k: inp["shape_vars"] for k, inp in inputs.items()},
            fail_inp["templates_summed"],
            {k: inp["templates_summed"] for k, inp in inputs.items()},
            args.scale_templates,
            args.min_qcd_val,
            args.unblinded,
        )


def check_same_fail(inputs: dict[str, dict], channel_key: str):
    """The shared fail region is read from the first category: make sure data and backgrounds
    of the fail region(s) are the same in all of them."""
    (ref_key, ref), *others = inputs.items()
    for sr_key, inp in others:
        for region, h in ref["templates_summed"].items():
            if not region.startswith("fail"):
                continue
            for key in [data_key, *bg_keys]:
                a = h[key, :].values()
                b = inp["templates_summed"][region][key, :].values()
                if not np.allclose(a, b, rtol=1e-6, atol=1e-9):
                    raise ValueError(
                        f"{channel_key} {region} {key}: fail templates of {ref_key} and {sr_key} "
                        "differ; cannot share one fail region"
                    )


def main(args):
    # Get all analysis subfolders in the templates directory
    correlations = (
        json.loads(Path(args.syst_correlations).read_text()) if args.syst_correlations else {}
    )
    match_tag = matched_template_tag(args.ak8_matched_only, args.lepton_matched_only)
    base_templates_dir = Path(args.templates_dir) / match_tag
    template_suffix = f"_{match_tag}" if match_tag else ""
    analysis_dirs = [d for d in base_templates_dir.iterdir() if d.is_dir()]

    # Restrict to requested bmin if specified
    if args.bmin is not None:
        target = f"bmin_{args.bmin}"
        analysis_dirs = [d for d in analysis_dirs if d.name == target]
        if not analysis_dirs:
            raise FileNotFoundError(
                f"No analysis directory '{target}' found in {base_templates_dir}. "
                f"Available: {[d.name for d in base_templates_dir.iterdir() if d.is_dir()]}"
            )
        logging.info(f"Processing only {target}")

    logging.info(f"Found analysis directories: {[d.name for d in analysis_dirs]}")

    # Process each analysis subfolder. In current state will be just 1 bmin value.
    for analysis_dir in analysis_dirs:
        print(analysis_dir)
        analysis_name = analysis_dir.name
        logging.info(f"Processing analysis: {analysis_name}")

        # Check for signal region subfolders in analysis_dir
        sr_subdirs = [d.name for d in analysis_dir.iterdir() if d.is_dir()]
        # Restrict to requested signals when --sigs is set
        if args.sigs is not None and len(args.sigs) > 0:
            sr_subdirs = [sr for sr in sr_subdirs if sr in args.sigs]

        if len(sr_subdirs) == 0:
            logging.warning(f"No signal region subfolders found in {analysis_name}, skipping")
            continue
        if VR_MODE:
            # one VR model per bmin; vr/cr are identical in every signal subdir, the
            # templates are read from the first subdir (sorted) that has the channel
            sr_keys = sorted(sr_subdirs)
            logging.info(f"VR: reading vr/cr templates from (first of) {sr_keys}")
        elif len(sr_subdirs) == 1:
            sr_keys = sr_subdirs
            logging.info(f"Found single signal region: {sr_keys[0]}")
        else:
            logging.info(f"Found multiple signal regions: {sr_subdirs}")
            if args.yes:
                sr_keys = sr_subdirs
                logging.info("Processing all (--yes)")
            else:
                user_input = (
                    input(f"Process all {len(sr_subdirs)} signal regions? [y/n]: ").strip().lower()
                )
                if user_input in ["y", "yes"]:
                    sr_keys = sr_subdirs
                else:
                    logging.info("User chose not to process multiple signal regions. Exiting.")
                    break

        # One model per bmin: every signal category's pass region(s) and, per channel, one fail
        # region shared by all categories (VR: a single category "vr" with fail = vr<ch>fail)
        model_sr_keys = ["vr"] if VR_MODE else sr_keys
        fail_prefix = "vr" if VR_MODE else ""
        logging.info(f"Signal categories: {model_sr_keys}")
        model = rl.Model(f"HHModel_{analysis_name}_vr" if VR_MODE else f"HHModel_{analysis_name}")
        shape_parameters = {}

        for channel in channels:
            inputs = {}
            for sr_key in model_sr_keys:
                # Check if channel directory exists in this analysis
                if VR_MODE:
                    vr_srcs = [
                        analysis_dir / s / channel.key
                        for s in sr_keys
                        if (analysis_dir / s / channel.key).exists()
                    ]
                    channel_path = vr_srcs[0] if vr_srcs else analysis_dir / "vr" / channel.key
                else:
                    channel_path = analysis_dir / sr_key / channel.key
                if not channel_path.exists():
                    logging.warning(
                        f"Channel {channel.key} not found in {analysis_name}/{sr_key}, skipping"
                    )
                    continue

                # templates per region per year, templates per region summed across years
                templates_dict, templates_summed = get_templates(
                    str(channel_path),
                    years,
                    args.sig_separate,
                    args.scale_templates,
                    template_suffix=template_suffix,
                )

                # random template from which to extract shape vars
                sample_templates: Hist = templates_summed[next(iter(templates_summed.keys()))]

                # TF order: per-channel config if set, else global --nTF (per signal region)
                if nTF_per_channel is not None:
                    order = nTF_per_channel.get(sr_key, {}).get(channel.key, args.nTF[0])
                    orders = {sr: order for sr in signal_regions}
                else:
                    orders = {sr: args.nTF[i] for i, sr in enumerate(signal_regions)}

                # [mH(bb)]
                shape_vars = [
                    ShapeVar(
                        name=axis.name,
                        bins=axis.edges,
                        orders=orders,
                    )
                    for _, axis in enumerate(sample_templates.axes[1:])
                ]

                template_systs = (
                    read_template_systematics(
                        channel_path,
                        years,
                        correlations,
                        shape_parameters,
                        template_suffix=template_suffix,
                    )
                    if args.template_systematics
                    else []
                )
                if (args.jesr or args.jmsr) and not template_systs:
                    raise ValueError(f"{channel_path}: regenerate templates with --do-jshifts")
                inputs[sr_key] = {
                    "templates_dict": templates_dict,
                    "templates_summed": templates_summed,
                    "shape_vars": shape_vars,
                    "template_systs": template_systs,
                }

            if not inputs:
                continue
            check_same_fail(inputs, channel.key)
            createDatacardAlphabet(args, model, channel, fail_prefix, inputs)

        ##############################################
        # Save model for this analysis
        ##############################################

        logging.info(f"rendering combine model for {analysis_name}")
        base_cards_dir = Path(args.cards_dir)
        out_dir = base_cards_dir / args.model_name / analysis_name
        if VR_MODE and out_dir.exists():
            sr_cards = [p.name for p in out_dir.glob("*pass.txt") if not p.name.startswith("vr")]
            if sr_cards:
                raise FileExistsError(
                    f"{out_dir} already has SR cards ({sr_cards[:3]}...); VR cards need their "
                    "own --model-name, e.g. <TAG>-vr-nTF0"
                )
        if not VR_MODE and out_dir.exists():
            # cards of the old layout (one fail per category) would be picked up by mistake
            old_fail = [p.name for p in out_dir.glob("*bbtt*fail*.txt")]
            if old_fail:
                raise FileExistsError(
                    f"{out_dir} has per-category fail cards ({old_fail[:3]}...) from the old "
                    "layout; use a new --model-name"
                )
        out_dir.mkdir(parents=True, exist_ok=True)

        model.renderCombine(out_dir)

        with Path(f"{out_dir}/model.pkl").open("wb") as fout:
            pickle.dump(model, fout, 2)  # use python 2 compatible protocol


if __name__ == "__main__":
    main(args)
