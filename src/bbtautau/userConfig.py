"""
Configuration file for the bbtautau package.

Authors: Ludovico Mori, Haoyang Billy Li

Paths under the git checkout are resolved from this file's location (not the process cwd).
Default skimmer data path points to Billy's primary ceph area because it has BSM samples; override if needed:

  export BBTAUTAU_DATA_DIR=/path/to/skimmer/output
  export BBTAUTAU_BDT_EVAL_DIR=/path/to/BDT_predictions
"""

from __future__ import annotations

import getpass
import os
from pathlib import Path

import numpy as np


def _username() -> str:
    return os.environ.get("USER") or getpass.getuser()


# .../src/bbtautau/userConfig.py -> repo root (parent of src/)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PACKAGE_ROOT = Path(__file__).resolve().parent


def path_dict(path: str, path_2022: str = None, path_2024: str = None):
    return {
        "2022": {
            "data": Path(path_2022 if path_2022 else path),
            "bg": Path(path_2022 if path_2022 else path),
            "signal": Path(path_2022 if path_2022 else path),
        },
        "2022EE": {
            "data": Path(path),
            "bg": Path(path),
            "signal": Path(path),
        },
        "2023": {
            "data": Path(path),
            "bg": Path(path),
            "signal": Path(path),
        },
        "2023BPix": {
            "data": Path(path),
            "bg": Path(path),
            "signal": Path(path),
        },
        "2024": {
            "data": Path(path_2024 if path_2024 else path),
            "bg": Path(path_2024 if path_2024 else path),
            "signal": Path(path_2024 if path_2024 else path),
        },
    }


MAIN_DIR = _REPO_ROOT
MODEL_DIR = _PACKAGE_ROOT / "postprocessing" / "classifier" / "trained_models"
CLASSIFIER_DIR = _PACKAGE_ROOT / "postprocessing" / "classifier"

_user = _username()
_repo_name = _REPO_ROOT.name
# Skimmer ntuple path (shared bbtautau skimmer tag on ceph)

# for 2024:
# _default_data_dir = (
#     "/eos/user/j/jinwa/bbtautau/skimmer/25Sep24QCD_v15_signal"
# )
# _default_data_dir = (
#     "/eos/user/j/jinwa/a_2024_small_par"
# )

_default_data_dir = (
    "/ceph/cms/store/user/lumori/bbtautau/skimmer/26Nov3_light_v12_private_signal_merged"
)
data_dir_2024 = "/ceph/cms/store/user/lumori/bbtautau/skimmer/26Nov3_light_v15_signal_merged/"
DATA_DIR = os.environ.get("BBTAUTAU_DATA_DIR", _default_data_dir)
DATA_PATHS = path_dict(DATA_DIR, path_2024=data_dir_2024)

_default_bdt_eval = f"/ceph/cms/store/user/{_user}/{_repo_name}/BDT_predictions/"
BDT_EVAL_DIR = Path(os.environ.get("BBTAUTAU_BDT_EVAL_DIR", _default_bdt_eval))

PLOT_DIR = _REPO_ROOT / "plots"

# backwards compatibility
# data_dir_2022 = "/ceph/cms/store/user/rkansal/bbtautau/skimmer/25Apr17bbpresel_v12_private_signal"
# data_dir_otheryears = "/ceph/cms/store/user/rkansal/bbtautau/skimmer/25Apr24Fix_v12_private_signal"
# DATA_PATHS = path_dict(data_dir_2022, data_dir_otheryears)

# Probably could make a file just to configure the fit
SHAPE_VAR = {
    "name": "bbFatJetParTmassResApplied",
    "range": [60, 220],
    "nbins": 16,
    "blind_window": [110, 150],
}

PT_CUTS = {
    "bb": 250,
    "tt": 200,
}

# dev_channel_separation: dR cone (centered on ttFatJet) used to decide whether a tight
# lepton counts as "in the tautau candidate" for the a priori hh/hm/he channel definition
# (see untracked_utils/.../channel_separation_diagnostic.py). Chosen after comparing 0.8 vs
# 1.5 on ggf SM signal; 1.5 recovers meaningfully more true hm/he signal.
LEPTON_CONE_DR = 1.5

# usually will go (hh,ggf)->(hh,vbf)->(hm,ggf), etc.
CHANNEL_ORDERING = ["hh", "hm", "he"]  # order of applying selection and vetoes
SIGNAL_ORDERING = ["ggfbbtt", "vbfbbtt"]  # order of applying selection and vetoes


# Loose cut L of the CR/VR (Regions.build_validation_regions): bb, glopart tt and, in BDT mode
# only, the channel's ggF BDT score ("bdt", added 2026-10-27).
VR_LOOSE_CUTS: dict[str, dict[str, float]] = {
    # 2026-11-27: txbb 0.4 (intermediate TXbb cut between preselection and SR, against bb-mass
    # sculpting), txtt/bdt 0.3 (were 0.4; 0.3 everywhere was tried on 2026-11-25);
    # skim floors (26Nov3 light skims): TXbb >= 0.3, TXtt >= 0.2
    "hh": {"txbb": 0.4, "txtt": 0.3, "bdt": 0.3},
    "hm": {"txbb": 0.4, "txtt": 0.3, "bdt": 0.3},
    "he": {"txbb": 0.4, "txtt": 0.3, "bdt": 0.3},
}

# Lower bound on the SR cuts scanned by the SensitivityStudy grid search, on both axes (bb
# TXbb and the tt discriminant: BDT score or ParT tt; ggF and VBF SRs). Must stay above
# VR_LOOSE_CUTS so that every SR lies strictly inside the VR box (no SR/CR overlap).
SR_MIN_CUT = 0.5

# VBF SRs only (signal regions named vbf*): append one "no TXbb cut" point (cut 0, signal
# efficiency 1) to the bb axis of the SensitivityStudy grid, on top of the >= SR_MIN_CUT scan.
# The tt axis and the ggF SRs keep SR_MIN_CUT. Such an SR is not inside the VR box: in BDT mode
# the CR vetoes the SRs so CR/VR/SRs stay disjoint, but in ParT mode SR-VBF and CR overlap.
VBF_ALLOW_NO_TXBB_CUT = True


# Working point bin edges for tt GloParT discriminants
# Determine using the plot_cuts_hist.py script

WPS_TTPART: dict[str, np.ndarray] = {
    "ttFatJetParTXtauhtauhvsQCDTop": np.array(
        [0.4, 0.7722271084785461, 0.9961739778518677, 0.9997739195823669, 0.9999425411224365]
    ),
    "ttFatJetParTXtauhtaumvsQCDTop": np.array(
        [0.4, 0.8451746702194214, 0.9981048107147217, 0.9997354745864868, 0.9999304413795471]
    ),
    "ttFatJetParTXtauhtauevsQCDTop": np.array(
        [0.4, 0.806851863861084, 0.9941548109054565, 0.9995246529579163, 0.9998924732208252]
    ),
}


# Correct the bb jet's regressed mass in MC (JMS/JMR placeholder values, see
# postprocessing/corrections.py BB_JMS / BB_JMR) and add its JMS/JMR variation columns at loading.
APPLY_BB_JMSR = True

# Leg-2 trigger matching (postprocessing/utils.py leg2_match_masks): an event passes the channel's
# trigger OR if PNetBB fired (unmatched) OR the second leg fired AND is matched to the selected
# offline object(s) (hm: the tautau-jet muon, he: the tautau-jet electron, hh: both leading taus),
# in MC and data alike. False = plain OR of the two HLT bits (pre-2026-12 behaviour).
TRIGGER_MATCH_LEG2 = True
