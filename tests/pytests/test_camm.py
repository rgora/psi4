"""Cumulative atomic multipole moments (CAMM) in OEProp.

The atomic moments must reproduce the molecular multipoles exactly, for any order,
both for the ground-state density and for transition densities.
"""
from math import comb

import numpy as np
import pytest

import psi4

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]

_names = {0: "CHARGES", 1: "DIPOLES", 2: "QUADRUPOLES", 3: "OCTUPOLES", 4: "HEXADECAPOLES"}
_mol_names = {1: "DIPOLE", 2: "QUADRUPOLE", 3: "OCTUPOLE", 4: "HEXADECAPOLE"}


def _components(l):
    """Cartesian exponents (i, j, k) of order l in the order used by OEProp."""
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]


def _molecular_from_camm(camm, xyz, l):
    """Shift the atomic moments to the origin and sum them over atoms."""
    index = {lk: {c: n for n, c in enumerate(_components(lk))} for lk in range(l + 1)}
    result = np.zeros(len(index[l]))
    for n, (a, b, c) in enumerate(_components(l)):
        for i in range(a + 1):
            for j in range(b + 1):
                for k in range(c + 1):
                    lk = i + j + k
                    m = camm[lk][:, index[lk][(i, j, k)]]
                    shift = xyz[:, 0]**(a - i) * xyz[:, 1]**(b - j) * xyz[:, 2]**(c - k)
                    result[n] += comb(a, i) * comb(b, j) * comb(c, k) * np.dot(shift, m)
    return result


def _camm(prefix, order, var):
    name = (prefix + " " if prefix else "") + "CAMM "
    return [np.asarray(var(name + _names[l])) for l in range(order + 1)]


@pytest.fixture
def water():
    return psi4.geometry("""
    0 1
    O   0.000000   0.000000   0.117790
    H   0.000000   0.755453  -0.471161
    H   0.000000  -0.755453  -0.471161
    symmetry c1
    """)


def test_camm_ground_state(water):
    psi4.set_options({"scf_type": "pk", "d_convergence": 10})
    e, wfn = psi4.energy("hf/cc-pvdz", molecule=water, return_wfn=True)
    psi4.oeprop(wfn, "MULTIPOLE(4)", "CAMM(4)", title="SCF")

    camm = _camm("SCF", 4, wfn.array_variable)
    xyz = np.asarray(water.geometry())
    assert camm[0].shape == (3, 1)
    assert camm[4].shape == (3, 15)

    # total charge
    assert psi4.compare_values(0.0, camm[0].sum(), 10, "CAMM: sum of charges")
    # molecular moments up to hexadecapoles
    for l in range(1, 5):
        ref = np.asarray(wfn.array_variable("SCF " + _mol_names[l])).ravel()
        assert psi4.compare_arrays(ref, _molecular_from_camm(camm, xyz, l), 8, f"CAMM: molecular {_mol_names[l]}")
    # equivalent atoms
    assert psi4.compare_arrays(camm[2][1], camm[2][2] * np.array([1, -1, 1, 1, -1, 1]), 8, "CAMM: H quadrupoles")


def test_camm_higher_order(water):
    psi4.set_options({"scf_type": "pk", "d_convergence": 10})
    e, wfn = psi4.energy("hf/cc-pvdz", molecule=water, return_wfn=True)
    psi4.oeprop(wfn, "MULTIPOLE(6)", "CAMM(6)", title="SCF")

    xyz = np.asarray(water.geometry())
    camm = [np.asarray(wfn.array_variable("SCF CAMM " + _names.get(l, f"{2**l}-POLES"))) for l in range(7)]
    for l in (5, 6):
        ref = np.asarray(wfn.array_variable(f"SCF {2**l}-POLE")).ravel()
        assert psi4.compare_arrays(ref, _molecular_from_camm(camm, xyz, l), 7, f"CAMM: molecular {2**l}-pole")


def test_camm_uhf():
    mol = psi4.geometry("""
    0 2
    O   0.000000   0.000000   0.000000
    H   0.000000   0.000000   0.970000
    symmetry c1
    """)
    psi4.set_options({"scf_type": "pk", "reference": "uhf", "d_convergence": 10})
    e, wfn = psi4.energy("hf/cc-pvdz", molecule=mol, return_wfn=True)
    psi4.oeprop(wfn, "MULTIPOLE(3)", "CAMM(3)", "MULLIKEN_CHARGES", title="UHF")

    camm = _camm("UHF", 3, wfn.array_variable)
    xyz = np.asarray(mol.geometry())
    # CAMM charges are the Mulliken charges
    mulliken = np.asarray(wfn.array_variable("MULLIKEN CHARGES")).ravel()
    assert psi4.compare_arrays(mulliken, camm[0].ravel(), 8, "CAMM: charges = Mulliken charges")
    for l in range(1, 4):
        ref = np.asarray(wfn.array_variable("UHF " + _mol_names[l])).ravel()
        assert psi4.compare_arrays(ref, _molecular_from_camm(camm, xyz, l), 8, f"CAMM UHF: molecular {_mol_names[l]}")


@pytest.mark.tdscf
def test_transition_camm_tdscf(water):
    """TrCAMM from a TDSCF transition density, passed to OEProp by the user."""
    from psi4.driver.procrouting.response.scf_response import tdscf_excitations

    psi4.set_options({"scf_type": "pk", "d_convergence": 10, "save_jk": True})
    e, wfn = psi4.energy("hf/cc-pvdz", molecule=water, return_wfn=True)
    res = tdscf_excitations(wfn, states=2, tda=True, r_convergence=1.e-6)

    Co = wfn.Ca_subset("AO", "OCC").np
    Cv = wfn.Ca_subset("AO", "VIR").np
    xyz = np.asarray(water.geometry())
    for n, state in enumerate(res):
        R = state["RIGHT EIGENVECTOR ALPHA"].np
        # spin-summed transition density is sqrt(2) Co R Cv^T; OEProp adds the alpha and beta parts
        T = psi4.core.Matrix.from_array(Co @ R @ Cv.T / np.sqrt(2.0))
        oe = psi4.core.OEProp(wfn)
        oe.set_title(f"S{n + 1}")
        oe.set_Da_ao(T)
        oe.add("TRANSITION_DIPOLE")
        oe.add("TRANSITION_CAMM(2)")
        oe.compute()

        camm = _camm(f"S{n + 1}", 2, wfn.array_variable)
        tdm = np.asarray(wfn.array_variable(f"S{n + 1} DIPOLE")).ravel()
        assert psi4.compare_values(0.0, camm[0].sum(), 10, f"TrCAMM S{n + 1}: sum of charges")
        assert psi4.compare_arrays(tdm, _molecular_from_camm(camm, xyz, 1), 8, f"TrCAMM S{n + 1}: transition dipole")
        assert psi4.compare_arrays(state["ELECTRIC DIPOLE TRANSITION MOMENT (LEN)"], tdm, 6,
                                   f"TrCAMM S{n + 1}: transition dipole vs TDSCF")


def test_transition_camm_detci(water):
    psi4.set_options({"basis": "6-31g", "scf_type": "pk", "num_roots": 2, "e_convergence": 10, "r_convergence": 6})
    e, wfn = psi4.properties("cisd", molecule=water,
                             properties=["DIPOLE", "TRANSITION_DIPOLE", "TRANSITION_CAMM(2)"], return_wfn=True)

    prefix = "CI ROOT 0 -> ROOT 1"
    camm = _camm(prefix, 2, psi4.core.variable)
    tdm = np.asarray(psi4.core.variable(prefix + " DIPOLE")).ravel()
    xyz = np.asarray(water.geometry())
    assert psi4.compare_values(0.0, camm[0].sum(), 10, "TrCAMM CISD: sum of charges")
    assert psi4.compare_arrays(tdm, _molecular_from_camm(camm, xyz, 1), 8, "TrCAMM CISD: transition dipole")


_water_c2v = """
0 1
O   0.000000   0.000000   0.117790
H   0.000000   0.755453  -0.471161
H   0.000000  -0.755453  -0.471161
no_com
no_reorient
"""


def test_camm_c2v():
    """CAMM calculated in C2v symmetry agree with those calculated in C1 (same frame)."""
    camm = {}
    for sym in ("c2v", "c1"):
        psi4.core.clean()
        mol = psi4.geometry(_water_c2v + ("symmetry c1\n" if sym == "c1" else ""))
        psi4.set_options({"basis": "cc-pvdz", "scf_type": "pk", "d_convergence": 10})
        e, wfn = psi4.energy("hf", molecule=mol, return_wfn=True)
        assert mol.point_group().symbol() == sym
        psi4.oeprop(wfn, "MULTIPOLE(4)", "CAMM(4)", title="SCF")
        camm[sym] = _camm("SCF", 4, wfn.array_variable)
        xyz = np.asarray(mol.geometry())
        for l in range(1, 5):
            ref = np.asarray(wfn.array_variable("SCF " + _mol_names[l])).ravel()
            assert psi4.compare_arrays(ref, _molecular_from_camm(camm[sym], xyz, l), 8,
                                       f"CAMM {sym}: molecular {_mol_names[l]}")
    for l in range(5):
        assert psi4.compare_arrays(camm["c1"][l], camm["c2v"][l], 8, f"CAMM: C2v vs C1, order {l}")


def test_transition_camm_detci_c2v():
    mol = psi4.geometry(_water_c2v)
    psi4.set_options({"basis": "6-31g", "scf_type": "pk", "num_roots": 2, "e_convergence": 10, "r_convergence": 6})
    e, wfn = psi4.properties("cisd", molecule=mol,
                             properties=["DIPOLE", "TRANSITION_DIPOLE", "TRANSITION_CAMM(2)"], return_wfn=True)
    assert mol.point_group().symbol() == "c2v"

    prefix = "CI ROOT 0 -> ROOT 1"
    camm = _camm(prefix, 2, psi4.core.variable)
    tdm = np.asarray(psi4.core.variable(prefix + " DIPOLE")).ravel()
    xyz = np.asarray(mol.geometry())
    assert psi4.compare_values(0.0, camm[0].sum(), 10, "TrCAMM CISD C2v: sum of charges")
    assert psi4.compare_arrays(tdm, _molecular_from_camm(camm, xyz, 1), 8, "TrCAMM CISD C2v: transition dipole")
