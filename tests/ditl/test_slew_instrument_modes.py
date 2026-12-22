"""Instrument modes during the slew into an observation, set by its
category or group."""

import pytest
from pydantic import ValidationError

from conops.common import ACSMode
from conops.config import (
    Instrument,
    InstrumentMode,
    MissionConfig,
    ObservationCategories,
    ObservationCategory,
    ObservationGroup,
    ObservationGroups,
    Payload,
    SchedulerMode,
    StoredMomentumConfig,
)
from conops.ditl import create_ditl
from conops.schedulers.battery import BatteryLedger
from conops.targets import Pointing

from .test_momentum_dumps import BEGIN, END, STEP, _config

WATTS = {"IDLE": 5.0, "SCIENCE": 50.0, "READY": 40.0}
# Obsid 100 has its category's mode, 101 its group's as well, 200 neither.
EXPECTED = {
    100: {"cam": "READY", "spec": "IDLE"},
    101: {"cam": "READY", "spec": "READY"},
    200: {"cam": "IDLE", "spec": "IDLE"},
}


def _instrument(name: str) -> Instrument:
    return Instrument(
        name=name,
        modes=[
            InstrumentMode(name=mode, power_w=watts, observing=mode == "SCIENCE")
            for mode, watts in WATTS.items()
        ],
    )


def _mission() -> MissionConfig:
    config = _config()
    config.spacecraft_bus.attitude_control.stored_momentum = StoredMomentumConfig()
    config.payload = Payload(instruments=[_instrument("cam"), _instrument("spec")])
    config.observation_categories = ObservationCategories(
        categories=[
            ObservationCategory(
                name="A",
                obsid_min=100,
                obsid_max=200,
                slew_instrument_modes={"cam": "READY"},
            ),
            ObservationCategory(name="B", obsid_min=200, obsid_max=300),
        ]
    )
    config.observation_groups = ObservationGroups(
        groups=[
            ObservationGroup(
                name="g", members=[101], slew_instrument_modes={"spec": "READY"}
            )
        ]
    )
    return config


def _targets(config: MissionConfig) -> list[Pointing]:
    targets = []
    for obsid, ra, dec in [(100, 80.0, -20.0), (101, 120.0, 10.0), (200, 160.0, 40.0)]:
        target = Pointing(
            config=config,
            obsid=obsid,
            name=f"T{obsid}",
            ra=ra,
            dec=dec,
            merit=300.0 - obsid,
            ss_min=600,
            ss_max=1200,
        )
        target.exptime = 2400
        targets.append(target)
    return targets


@pytest.mark.parametrize("mode", list(SchedulerMode))
def test_slews_use_the_category_and_group_modes(mode: SchedulerMode) -> None:
    config = _mission()
    config.scheduler.mode = mode
    ditl = create_ditl(config, _targets(config), BEGIN, END)
    ditl.step_size = STEP
    assert ditl.calc()
    slewing = [h for h in ditl.telemetry.housekeeping if h.acs_mode == ACSMode.SLEWING]
    assert {h.obsid for h in slewing} == set(EXPECTED)
    for sample in slewing:
        assert sample.instrument_modes == EXPECTED[sample.obsid]
        assert sample.power_payload == pytest.approx(
            sum(WATTS[m] for m in EXPECTED[sample.obsid].values())
        )


def test_the_battery_forecast_counts_the_slew_modes() -> None:
    config = _mission()
    config.scheduler.mode = SchedulerMode.PLANNED
    ditl = create_ditl(config, _targets(config), BEGIN, END)
    ditl.step_size = STEP
    assert ditl.calc()
    entry = next(e for e in ditl.plan if e.obsid == 101 and e.slewtime >= 2 * STEP)

    def first_step_wh() -> float:
        ledger = BatteryLedger(
            config,
            BEGIN.timestamp(),
            END.timestamp(),
            start_deficit_wh=0,
            step_size=STEP,
        )
        addition = ledger.addition(entry)
        assert addition is not None
        return addition.deltas[0]

    with_modes = first_step_wh()
    config.observation_categories.categories[0].slew_instrument_modes = {}
    config.observation_groups.groups[0].slew_instrument_modes = {}
    extra_w = 2 * (WATTS["READY"] - WATTS["IDLE"])
    assert with_modes - first_step_wh() == pytest.approx(extra_w * STEP / 3600)


def test_an_unknown_slew_mode_is_rejected() -> None:
    config = _mission()
    with pytest.raises(ValidationError, match="no mode 'WARM'"):
        MissionConfig.model_validate(
            {
                **config.model_dump(exclude={"constraint"}),
                "observation_groups": {
                    "groups": [
                        {
                            "name": "g",
                            "members": [101],
                            "slew_instrument_modes": {"cam": "WARM"},
                        }
                    ]
                },
            }
        )
