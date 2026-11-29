"""Physical limits, Stribeck, back-EMF and independent robot resets."""

from copy import deepcopy

import pytest
import torch

from humanoid.bam import ElectricalDrive, SharedSupply, friction_budget, load_profile
from humanoid.config import ROOT


def profile():
    return load_profile(ROOT / "configs/actuators/bam_illustrative.yaml", allow_unidentified=True)[
        0
    ]


def test_illustrative_parameters_are_not_silently_identified():
    with pytest.raises(ValueError, match="allow_unidentified"):
        load_profile(ROOT / "configs/actuators/bam_illustrative.yaml")


def test_stiction_budget_exists_at_zero_and_stribeck_decays():
    p = profile()["groups"][".*"]["friction"]
    value = friction_budget(torch.tensor([0.0, 0.1, 1.0]), torch.zeros(3), None, p)
    assert value[0] == pytest.approx(0.3)
    assert value[0] > value[1] > value[2]


def test_directional_quadratic_budget_and_required_load():
    p = dict(
        model="m6",
        kv=0.1,
        kc=0.2,
        vs=1.0,
        alpha=1.0,
        kcs=0.3,
        km=0.2,
        ke=0.1,
        kms=0.4,
        kes=0.2,
        kmq=0.05,
        keq=0.06,
    )
    v, m, e = torch.zeros(2), torch.tensor([2.0, 1.0]), torch.tensor([1.0, 2.0])
    torch.testing.assert_close(friction_budget(v, m, e, p), torch.tensor([1.46, 0.55]))
    with pytest.raises(ValueError, match="external torque"):
        friction_budget(v, m, None, p)


def test_voltage_back_emf_and_current_limits():
    p = profile()
    drive = ElectricalDrive(p, ["test_joint"], torch.zeros(2, 1), 0.002)
    requested = torch.full((2, 1), 1000.0)
    velocity = torch.tensor([[0.0], [15.0]])
    torque, budget = drive.step(
        requested, velocity, torch.full((2, 1), 80.0), torch.full((2, 1), 48.0)
    )
    assert drive.current.abs().max() <= 20.0
    assert torque[1] < torque[0]  # At speed, voltage cannot supply demanded current.
    assert drive.voltage.abs().max() <= 48.0
    assert (budget >= 0).all()
    assert (drive.copper_loss >= 0).all()
    saved = drive.current[1].clone()
    drive.reset(torch.tensor([0]))
    assert not drive.current[0].any()
    torch.testing.assert_close(saved, drive.current[1])


def test_bus_sag_is_shared_and_order_independent_within_tick():
    p = profile()
    drives = [ElectricalDrive(p, ["x"], torch.zeros(2, 1), 0.002) for _ in range(2)]
    supply = SharedSupply(p, drives)
    drives[0].electrical_power[:] = 100.0
    first = supply.get(1).clone()
    assert (first < 48).all()
    drives[1].electrical_power[:] = 1000.0
    torch.testing.assert_close(supply.get(1), first)
    assert (supply.get(2) < first).all()


def test_ambiguous_motor_group_is_rejected():
    p = deepcopy(profile())
    p["groups"]["test_joint"] = deepcopy(p["groups"][".*"])
    with pytest.raises(ValueError, match="exactly once"):
        ElectricalDrive(p, ["test_joint"], torch.zeros(2, 1), 0.002)
