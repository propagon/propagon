"""Build Propagon's bundled parameter tables (propagon/data/scenarios/*.json).

The 3GPP TR 38.901 tables are the Rel-18 (V18) values of Table 7.4.1-1
(path loss), Table 7.5-6 parts 1-2 (LSPs) and Table 7.6.3.1-2 (SC lambda),
written in the generic parameter-table form of :mod:`propagon.params`. They
are the same numbers that :mod:`propagon.scenarios.tr38901` uses (release=18)
and are bundled so that users can copy and edit a complete, working table.

Terms the generic form cannot express exactly are noted in ``notes``:
the NLOS ZOD offset (dropped) and the UT-height terms of ZSD and NLOS path
loss (evaluated at h_UT = 1.5 m).

Run:  python tools/build_generic_tables.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

C = 299_792_458.0
OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "scenarios"
SRC = "3GPP TR 38.901 V18.0.0, Tables 7.4.1-1, 7.5-6, 7.6.3.1-2 (Rel-18 values)"
E4 = 4e9 / C   # d'_BP = 4 h'_BS h'_UT f / c with f in GHz

_TOK = {"sf": "sf", "k": "kf", "ds": "ds", "asd": "asD", "asa": "asA", "zsd": "esD",
        "zsa": "esA"}


def corr(**pairs):
    out = {}
    for key, v in pairs.items():
        a, b = key.split("_")
        out[f"{_TOK[a]}_{_TOK[b]}"] = v
    return out


def lam(DS, ASD, ASA, SF, K, ZSA, ZSD):
    return {"DS_lambda": DS, "AS_D_lambda": ASD, "AS_A_lambda": ASA, "SF_lambda": SF,
            "KF_lambda": K, "ES_A_lambda": ZSA, "ES_D_lambda": ZSD, "XPR_lambda": 50}


def table(name, notes="", **v):
    return {"name": name, "source": SRC, "notes": notes, "parameters": v}


UMA_PL_LOS = dict(PL_model="dual_slope", PL_A1=22.0, PL_A2=40.0, PL_B=28.0, PL_C=20.0,
                  PL_D=0.0, PL_E=E4, PL_hE=1.0)
UMA_PL_NLOS = dict(UMA_PL_LOS, PL_model="nlos", PL_An=39.08, PL_Bn=13.54 + 0.9, PL_Cn=20.0,
                   PL_E3n=-0.6)
UMI_PL_LOS = dict(PL_model="dual_slope", PL_A1=21.0, PL_A2=40.0, PL_B=32.4, PL_C=20.0,
                  PL_D=0.0, PL_E=E4, PL_hE=1.0)
UMI_PL_NLOS = dict(UMI_PL_LOS, PL_model="nlos", PL_An=35.3, PL_Bn=22.4 + 0.45, PL_Cn=21.3,
                   PL_E3n=-0.3)
INH_PL_LOS = dict(PL_model="logdist", PL_A=17.3, PL_B=32.4, PL_C=20.0)
INH_PL_NLOS = dict(PL_model="nlos", PL_A1=17.3, PL_A2=17.3, PL_B=32.4, PL_C=20.0, PL_E=0.0,
                   PL_An=38.3, PL_Bn=17.3, PL_Cn=24.9)

O2I_COMMON = dict(
    DS_mu=-6.62, DS_sigma=0.32, AS_D_mu=1.25, AS_D_sigma=0.42, AS_A_mu=1.76, AS_A_sigma=0.16,
    ES_A_mu=1.01, ES_A_sigma=0.43, SF_sigma=7.0, KF_mu=-math.inf, XPR_mu=9.0, XPR_sigma=5.0,
    **lam(10, 11, 17, 7, 10, 25, 25),
    **corr(asd_ds=0.4, asa_ds=0.4, asa_sf=0.0, asd_sf=0.2, ds_sf=-0.5, asd_asa=0.0,
           zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.6, zsa_ds=-0.2, zsd_asd=-0.2, zsa_asd=0.0,
           zsd_asa=0.0, zsa_asa=0.5, zsd_zsa=0.5),
    NumClusters=12, NumSubPaths=20, r_DS=2.2, PerClusterDS=11.0, PerClusterAS_D=5.0,
    PerClusterAS_A=8.0, PerClusterES_A=3.0, LNS_ksi=4.0, SC_lambda=15.0)

TABLES = {
    "3GPP_38.901_UMa_LOS": table(
        "3GPP_38.901_UMa_LOS", "ZSD UT-height term at h_UT=1.5 m; LSP frequency held at 6 GHz below 6 GHz",
        ShortName="UMa_LOS", fc_min_lsp=6.0,
        DS_mu=-6.955, DS_gamma=-0.0963, DS_sigma=0.66,
        AS_D_mu=1.06, AS_D_gamma=0.1114, AS_D_sigma=0.28, AS_A_mu=1.81, AS_A_sigma=0.20,
        ES_A_mu=0.95, ES_A_sigma=0.16, ES_D_mu=0.75, ES_D_mu_A=-2.1, ES_D_mu_min=-0.5,
        ES_D_sigma=0.40, SF_sigma=4.0, KF_mu=9.0, KF_sigma=3.5, XPR_mu=8.0, XPR_sigma=4.0,
        **lam(30, 18, 15, 37, 12, 15, 15),
        **corr(asd_ds=0.4, asa_ds=0.8, asa_sf=-0.5, asd_sf=-0.5, ds_sf=-0.4, asd_asa=0.0,
               asd_k=0.0, asa_k=-0.2, ds_k=-0.4, sf_k=0.0, zsd_sf=0.0, zsa_sf=-0.8,
               zsd_k=0.0, zsa_k=0.0, zsd_ds=-0.2, zsa_ds=0.0, zsd_asd=0.5, zsa_asd=0.0,
               zsd_asa=-0.3, zsa_asa=0.4, zsd_zsa=0.0),
        NumClusters=12, NumSubPaths=20, r_DS=2.5, PerClusterDS=6.5622,
        PerClusterDS_gamma=-3.4084, PerClusterDS_min=0.25, PerClusterAS_D=5.0,
        PerClusterAS_A=11.0, PerClusterES_A=7.0, LNS_ksi=3.0, SC_lambda=40.0, **UMA_PL_LOS),
    "3GPP_38.901_UMa_NLOS": table(
        "3GPP_38.901_UMa_NLOS",
        "ZSD UT-height term and NLOS path-loss UT-height term at h_UT=1.5 m; ZOD offset dropped",
        ShortName="UMa_NLOS", fc_min_lsp=6.0,
        DS_mu=-6.28, DS_gamma=-0.204, DS_sigma=0.39,
        AS_D_mu=1.5, AS_D_gamma=-0.1144, AS_D_sigma=0.28, AS_A_mu=2.08, AS_A_gamma=-0.27,
        AS_A_sigma=0.11, ES_A_mu=1.512, ES_A_gamma=-0.3236, ES_A_sigma=0.16,
        ES_D_mu=0.9, ES_D_mu_A=-2.1, ES_D_mu_min=-0.5, ES_D_sigma=0.49,
        SF_sigma=6.0, KF_mu=-math.inf, XPR_mu=7.0, XPR_sigma=3.0,
        **lam(40, 50, 50, 50, 50, 50, 50),
        **corr(asd_ds=0.4, asa_ds=0.6, asa_sf=0.0, asd_sf=-0.6, ds_sf=-0.4, asd_asa=0.4,
               zsd_sf=0.0, zsa_sf=-0.4, zsd_ds=-0.5, zsa_ds=0.0, zsd_asd=0.5, zsa_asd=-0.1,
               zsd_asa=0.0, zsa_asa=0.0, zsd_zsa=0.0),
        NumClusters=20, NumSubPaths=20, r_DS=2.3, PerClusterDS=6.5622,
        PerClusterDS_gamma=-3.4084, PerClusterDS_min=0.25, PerClusterAS_D=2.0,
        PerClusterAS_A=15.0, PerClusterES_A=7.0, LNS_ksi=3.0, SC_lambda=50.0, **UMA_PL_NLOS),
    "3GPP_38.901_UMa_O2I": table(
        "3GPP_38.901_UMa_O2I", "outdoor path loss + O2I loss are applied by the simulator",
        ShortName="UMa_O2I", ES_D_mu=0.9, ES_D_mu_A=-2.1, ES_D_mu_min=-0.5, ES_D_sigma=0.49,
        **O2I_COMMON, **UMA_PL_NLOS),
    "3GPP_38.901_UMi_LOS": table(
        "3GPP_38.901_UMi_LOS", "ZSD h_UT-h_BS term at h_BS=10 m, h_UT=1.5 m; LSP frequency held at 2 GHz below 2 GHz",
        ShortName="UMi_LOS", fc_min_lsp=2.0,
        DS_mu=-7.14, DS_gamma=-0.24, DS_omega=1.0, DS_sigma=0.38,
        AS_D_mu=1.21, AS_D_gamma=-0.05, AS_D_omega=1.0, AS_D_sigma=0.41,
        AS_A_mu=1.73, AS_A_gamma=-0.08, AS_A_omega=1.0, AS_A_sigma=0.28, AS_A_delta=0.014,
        ES_A_mu=0.73, ES_A_gamma=-0.1, ES_A_omega=1.0, ES_A_sigma=0.34,
        ES_A_delta=-0.04, ES_D_mu=0.83 + 0.085, ES_D_mu_A=-14.8, ES_D_mu_min=-0.21,
        ES_D_sigma=0.35, SF_sigma=4.0, KF_mu=9.0, KF_sigma=5.0, XPR_mu=9.0, XPR_sigma=3.0,
        **lam(7, 8, 8, 10, 15, 12, 12),
        **corr(asd_ds=0.5, asa_ds=0.8, asa_sf=-0.4, asd_sf=-0.5, ds_sf=-0.4, asd_asa=0.4,
               asd_k=-0.2, asa_k=-0.3, ds_k=-0.7, sf_k=0.5, zsd_sf=0.0, zsa_sf=0.0,
               zsd_k=0.0, zsa_k=0.0, zsd_ds=0.0, zsa_ds=0.2, zsd_asd=0.5, zsa_asd=0.3,
               zsd_asa=0.0, zsa_asa=0.0, zsd_zsa=0.0),
        NumClusters=12, NumSubPaths=20, r_DS=3.0, PerClusterDS=5.0, PerClusterAS_D=3.0,
        PerClusterAS_A=17.0, PerClusterES_A=7.0, LNS_ksi=3.0, SC_lambda=12.0, **UMI_PL_LOS),
    "3GPP_38.901_UMi_NLOS": table(
        "3GPP_38.901_UMi_NLOS", "ZSD and path-loss UT-height terms at h_UT=1.5 m; ZOD offset dropped",
        ShortName="UMi_NLOS", fc_min_lsp=2.0,
        DS_mu=-6.83, DS_gamma=-0.24, DS_omega=1.0, DS_sigma=0.28, DS_delta=0.16,
        AS_D_mu=1.53, AS_D_gamma=-0.23, AS_D_omega=1.0, AS_D_sigma=0.33, AS_D_delta=0.11,
        AS_A_mu=1.81, AS_A_gamma=-0.08, AS_A_omega=1.0, AS_A_sigma=0.3, AS_A_delta=0.05,
        ES_A_mu=0.92, ES_A_gamma=-0.04, ES_A_omega=1.0, ES_A_sigma=0.41, ES_A_delta=-0.07,
        ES_D_mu=0.2, ES_D_mu_A=-3.1, ES_D_mu_min=-0.5, ES_D_sigma=0.35,
        SF_sigma=7.82, KF_mu=-math.inf, XPR_mu=8.0, XPR_sigma=3.0,
        **lam(10, 10, 9, 13, 10, 10, 10),
        **corr(asd_ds=0.0, asa_ds=0.4, asa_sf=-0.4, asd_sf=0.0, ds_sf=-0.7, asd_asa=0.0,
               zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.5, zsa_ds=0.0, zsd_asd=0.5, zsa_asd=0.5,
               zsd_asa=0.0, zsa_asa=0.2, zsd_zsa=0.0),
        NumClusters=19, NumSubPaths=20, r_DS=2.1, PerClusterDS=11.0, PerClusterAS_D=10.0,
        PerClusterAS_A=22.0, PerClusterES_A=7.0, LNS_ksi=3.0, SC_lambda=15.0, **UMI_PL_NLOS),
    "3GPP_38.901_UMi_O2I": table(
        "3GPP_38.901_UMi_O2I", "outdoor path loss + O2I loss are applied by the simulator",
        ShortName="UMi_O2I", ES_D_mu=0.2, ES_D_mu_A=-3.1, ES_D_mu_min=-0.5, ES_D_sigma=0.35,
        **O2I_COMMON, **UMI_PL_NLOS),
    "3GPP_38.901_Indoor_LOS": table(
        "3GPP_38.901_Indoor_LOS", "LSP frequency held at 6 GHz below 6 GHz",
        ShortName="InH_LOS", fc_min_lsp=6.0,
        DS_mu=-7.692, DS_gamma=-0.01, DS_omega=1.0, DS_sigma=0.18,
        AS_D_mu=1.60, AS_D_sigma=0.18, AS_A_mu=1.781, AS_A_gamma=-0.19, AS_A_omega=1.0,
        AS_A_sigma=0.119, AS_A_delta=0.12, ES_A_mu=1.44, ES_A_gamma=-0.26, ES_A_omega=1.0,
        ES_A_sigma=0.264, ES_A_delta=-0.04, ES_D_mu=2.228, ES_D_gamma=-1.43, ES_D_omega=1.0,
        ES_D_sigma=0.30, ES_D_delta=0.13, SF_sigma=3.0, KF_mu=7.0, KF_sigma=4.0,
        XPR_mu=11.0, XPR_sigma=4.0, **lam(8, 7, 5, 10, 4, 4, 4),
        **corr(asd_ds=0.6, asa_ds=0.8, asa_sf=-0.5, asd_sf=-0.4, ds_sf=-0.8, asd_asa=0.4,
               asd_k=0.0, asa_k=0.0, ds_k=-0.5, sf_k=0.5, zsd_sf=0.2, zsa_sf=0.3, zsd_k=0.0,
               zsa_k=0.1, zsd_ds=0.1, zsa_ds=0.2, zsd_asd=0.5, zsa_asd=0.0, zsd_asa=0.0,
               zsa_asa=0.5, zsd_zsa=0.0),
        NumClusters=15, NumSubPaths=20, r_DS=3.6, PerClusterDS=3.91, PerClusterAS_D=5.0,
        PerClusterAS_A=8.0, PerClusterES_A=9.0, LNS_ksi=6.0, SC_lambda=10.0, **INH_PL_LOS),
    "3GPP_38.901_Indoor_NLOS": table(
        "3GPP_38.901_Indoor_NLOS", "LSP frequency held at 6 GHz below 6 GHz",
        ShortName="InH_NLOS", fc_min_lsp=6.0,
        DS_mu=-7.173, DS_gamma=-0.28, DS_omega=1.0, DS_sigma=0.055, DS_delta=0.10,
        AS_D_mu=1.62, AS_D_sigma=0.25, AS_A_mu=1.863, AS_A_gamma=-0.11, AS_A_omega=1.0,
        AS_A_sigma=0.059, AS_A_delta=0.12, ES_A_mu=1.387, ES_A_gamma=-0.15, ES_A_omega=1.0,
        ES_A_sigma=0.746, ES_A_delta=-0.09, ES_D_mu=1.08, ES_D_sigma=0.36,
        SF_sigma=8.03, KF_mu=-math.inf, XPR_mu=10.0, XPR_sigma=4.0, **lam(5, 3, 3, 6, 4, 4, 4),
        **corr(asd_ds=0.4, asa_ds=0.0, asa_sf=-0.4, asd_sf=0.0, ds_sf=-0.5, asd_asa=0.0,
               zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.27, zsa_ds=-0.06, zsd_asd=0.35,
               zsa_asd=0.23, zsd_asa=-0.08, zsa_asa=0.43, zsd_zsa=0.42),
        NumClusters=19, NumSubPaths=20, r_DS=3.0, PerClusterDS=3.91, PerClusterAS_D=5.0,
        PerClusterAS_A=11.0, PerClusterES_A=9.0, LNS_ksi=3.0, SC_lambda=10.0, **INH_PL_NLOS),
}


def _clean(v):
    if isinstance(v, float) and math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in TABLES.items():
        t["parameters"] = {k: _clean(v) for k, v in t["parameters"].items()}
        (OUT / f"{name}.json").write_text(json.dumps(t, indent=1) + "\n")
    print(f"wrote {len(TABLES)} tables to {OUT}")


if __name__ == "__main__":
    main()
