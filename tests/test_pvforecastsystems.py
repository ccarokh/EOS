"""Several PV systems.

The planes of another PV system get forecasts of their own and leave the totals of the
default system, the ones the optimization plans with, as they were.
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pendulum
import pytest
from pydantic import ValidationError

from akkudoktoreos.prediction.prediction import Prediction
from akkudoktoreos.prediction.pvakkuadapt import PVForecastAdaptiveAkkudoktor
from akkudoktoreos.prediction.pvforecast import (
    PVForecastCommonSettings,
    PVForecastPlaneSetting,
    pvforecast_provider_ids,
    pvforecast_system_provider_ids,
)
from akkudoktoreos.prediction.pvforecastabc import (
    PVForecastDataRecord,
    plane_key_ids,
    plane_layout,
)
from akkudoktoreos.prediction.pvforecastakkudoktor import PVForecastAkkudoktor
from akkudoktoreos.prediction.pvforecastforecastsolar import PVForecastForecastSolar
from akkudoktoreos.prediction.pvforecastpvlib import PVForecastPVLib
from akkudoktoreos.utils.datetimeutil import to_datetime
from test_requestfixtures import fake_measurement_fixture  # noqa: F401  (registers the fixture)

PLANE = {"surface_tilt": 30.0, "surface_azimuth": 180.0, "peakpower": 5.0}


def _plane(**fields):
    return {**PLANE, **fields}


# ----------------------------------------------------------------------------- settings


def test_a_plane_without_system_belongs_to_the_default_system():
    assert PVForecastPlaneSetting.model_validate(PLANE).system is None
    layout = plane_layout([PVForecastPlaneSetting.model_validate(PLANE), PVForecastPlaneSetting.model_validate(PLANE)])
    assert layout.default == (0, 1)
    assert layout.others == {}


@pytest.mark.parametrize("name", ["", "Garage", "garage roof", "x" * 65])
def test_the_system_name_is_a_key(name):
    with pytest.raises(ValidationError):
        PVForecastPlaneSetting.model_validate(_plane(system=name))


def test_the_providers_that_forecast_each_plane():
    assert set(pvforecast_system_provider_ids()) == {
        "PVForecastAkkudoktor",
        "PVForecastAdaptiveAkkudoktor",
        "PVForecastForecastSolar",
        "PVForecastPVLib",
    }


@pytest.mark.parametrize(
    "provider",
    sorted(set(pvforecast_provider_ids()) - set(pvforecast_system_provider_ids())),
)
def test_a_provider_for_the_whole_plant_rejects_another_system(provider):
    with pytest.raises(ValidationError, match="forecasts only the whole plant"):
        PVForecastCommonSettings.model_validate(
            dict(provider=provider, planes=[PLANE, _plane(system="garage")])
        )
    # Without another system, the configuration stays as it is.
    PVForecastCommonSettings.model_validate(dict(provider=provider, planes=[PLANE, PLANE]))


def test_the_total_measurement_does_not_cover_another_system():
    adaptive = {"total_measurement_key": "whole_plant"}
    with pytest.raises(ValidationError, match=r"planes \[1\] of another PV system"):
        PVForecastCommonSettings.model_validate(
            dict(
                provider="PVForecastAdaptiveAkkudoktor",
                adaptive=adaptive,
                planes=[PLANE, _plane(system="garage")],
            )
        )
    PVForecastCommonSettings.model_validate(
        dict(
            provider="PVForecastAdaptiveAkkudoktor",
            adaptive=adaptive,
            planes=[PLANE, _plane(system="garage", measurement_key="garage_power")],
        )
    )


# ------------------------------------------------------------------------------ keys


def test_plane_ids_are_unique_keys():
    def ids(*names):
        return plane_key_ids([PVForecastPlaneSetting.model_validate(_plane(name=name)) for name in names])

    assert ids("Süd-West", None, "plane1", "Ost") == ["sud_west", "plane1", "plane2", "ost"]
    # Names that give the same key fall back to the index.
    assert ids("Süd West", "süd-west") == ["plane0", "plane1"]


def test_the_record_has_keys_per_plane_and_per_other_system(config_eos):
    config_eos.merge_settings_from_dict(
        {
            "pvforecast": {
                "provider": "PVForecastPVLib",
                "planes": [_plane(name="East"), PLANE, _plane(system="garage")],
            }
        }
    )
    assert PVForecastDataRecord.configured_data_keys() == [
        "pvforecast_plane_east_ac_power",
        "pvforecast_plane_east_dc_power",
        "pvforecast_plane_plane1_ac_power",
        "pvforecast_plane_plane1_dc_power",
        "pvforecast_plane_plane2_ac_power",
        "pvforecast_plane_plane2_dc_power",
        "pvforecast_system_garage_ac_power",
        "pvforecast_system_garage_dc_power",
    ]


# ------------------------------------------------------------------- values per plane


@pytest.fixture
def three_planes(config_eos):
    def configure(provider, systems=(None, None, None)):
        config_eos.merge_settings_from_dict(
            {
                "pvforecast": {
                    "provider": provider,
                    "planes": [
                        _plane(system=system) if system else PLANE for system in systems
                    ],
                }
            }
        )
        return config_eos

    return configure


def test_without_another_system_the_totals_add_all_planes_in_order(three_planes):
    three_planes("PVForecastForecastSolar")
    provider = PVForecastForecastSolar()
    # Values whose sum depends on the order of the additions.
    ac = [0.1, 0.2, 0.3]
    dc = [1e16, 1.0, -1e16]
    values = provider._plane_values(ac, dc)
    assert values["pvforecast_ac_power"] == sum(ac)
    assert values["pvforecast_dc_power"] == sum(dc)
    assert values["pvforecast_plane_plane0_ac_power"] == 0.1
    assert not any(key.startswith("pvforecast_system_") for key in values)


def test_another_system_leaves_the_totals_of_the_default_system(three_planes):
    three_planes("PVForecastForecastSolar", systems=(None, "garage", None))
    provider = PVForecastForecastSolar()
    values = provider._plane_values([100.0, 40.0, 10.0], [110.0, 50.0, 12.0])
    assert values["pvforecast_ac_power"] == 110.0
    assert values["pvforecast_dc_power"] == 122.0
    assert values["pvforecast_system_garage_ac_power"] == 40.0
    assert values["pvforecast_system_garage_dc_power"] == 50.0
    assert values["pvforecast_plane_plane1_ac_power"] == 40.0


def test_values_that_do_not_match_the_planes(three_planes):
    three_planes("PVForecastForecastSolar")
    provider = PVForecastForecastSolar()
    # As before: the totals add all values, and there are no series per plane.
    assert provider._plane_values([1.0, 2.0], [3.0, 4.0]) == {
        "pvforecast_dc_power": 7.0,
        "pvforecast_ac_power": 3.0,
    }
    three_planes("PVForecastForecastSolar", systems=(None, "garage", None))
    with pytest.raises(ValueError, match="cannot be assigned"):
        provider._plane_values([1.0, 2.0], [3.0, 4.0])


# ------------------------------------------------------------------------ Forecast.Solar


def _http(watts):
    response = MagicMock()
    response.json.return_value = {
        "result": {"watts": watts},
        "message": {"info": {"timezone": "UTC"}},
    }
    return response


@pytest.mark.asyncio
async def test_forecast_solar_keeps_another_system_apart(three_planes):
    three_planes("PVForecastForecastSolar", systems=(None, "garage", None))
    provider = PVForecastForecastSolar(start_datetime=pendulum.datetime(2025, 1, 1, tz="UTC"))
    answers = [
        _http({"2025-01-01 12:00:00": 1000.0, "2025-01-01 13:00:00": 1000.0}),
        _http({"2025-01-01 12:00:00": 400.0, "2025-01-01 13:00:00": 400.0}),
        _http({"2025-01-01 12:00:00": 100.0, "2025-01-01 13:00:00": 100.0}),
    ]
    with patch("requests.get", side_effect=answers):
        body = provider._request_forecast(force_update=True)  # type: ignore[call-arg]
    assert {value for value in body["watts"].values() if np.isfinite(value)} == {1100.0}
    with (
        patch.object(provider, "_request_forecast", return_value=body),
        patch.object(PVForecastForecastSolar, "update_value") as update,
        patch.object(PVForecastForecastSolar, "delete_by_datetime"),
    ):
        await provider._update_data()
    written = next(
        call.args[1]
        for call in update.call_args_list
        if np.isfinite(call.args[1]["pvforecast_ac_power"])
    )
    assert written["pvforecast_ac_power"] == 1100.0
    assert written["pvforecast_system_garage_ac_power"] == 400.0
    assert written["pvforecast_plane_plane2_ac_power"] == 100.0


@pytest.mark.asyncio
async def test_forecast_solar_reads_an_answer_cached_without_planes(three_planes):
    three_planes("PVForecastForecastSolar")
    provider = PVForecastForecastSolar()
    body = {"timezone": "UTC", "watts": {"2025-01-01 12:00:00": 1200.0}}
    with (
        patch.object(provider, "_request_forecast", return_value=body),
        patch.object(PVForecastForecastSolar, "update_value") as update,
        patch.object(PVForecastForecastSolar, "delete_by_datetime"),
    ):
        await provider._update_data()
    assert update.call_args.args[1] == {"pvforecast_ac_power": 1200.0, "pvforecast_dc_power": 1200.0}


# ---------------------------------------------------------------------------------- pvlib


@pytest.fixture
def pvlib_planes(config_eos):
    def configure(systems):
        config_eos.merge_settings_from_dict(
            {
                "general": {"latitude": 52.52, "longitude": 13.405},
                "pvforecast": {
                    "provider": "PVForecastPVLib",
                    "planes": [
                        {
                            "surface_tilt": 30,
                            "surface_azimuth": 180,
                            "module_model": "AXITEC_AC_410MH_144S",
                            "inverter_model": "Sungrow__SH25T",
                            "inverter_paco": 1000,
                            "modules_per_string": 4,
                            "strings_per_inverter": 1,
                            "loss": 0.0,
                            "system": system,
                        }
                        for system in systems
                    ],
                },
            }
        )
        PVForecastPVLib.reset_instance()
        return PVForecastPVLib()

    return configure


def _pvlib_results(index, ac, dc):
    results = MagicMock()
    results.results.ac = pd.Series(ac, index=index)
    results.results.dc = pd.DataFrame({"p_mp": dc}, index=index)
    return results


@patch("pvlib.modelchain.ModelChain")
def test_pvlib_planes_of_another_system_have_their_own_inverter(modelchain, pvlib_planes):
    """Planes with the same inverter rating share an inverter only within their system."""
    index = pd.date_range("2024-06-01 12:00", periods=1, freq="15min", tz="UTC")
    weather = pd.DataFrame(
        {"ghi": [800.0], "dni": [600.0], "dhi": [100.0], "temp_air": [20.0], "wind_speed": [2.0]},
        index=index,
    )
    # Plane 0 and 2: default system, one inverter of 1000 W; plane 1: another system.
    modelchain.side_effect = [
        _pvlib_results(index, [900.0], [950.0]),
        _pvlib_results(index, [700.0], [750.0]),
        _pvlib_results(index, [300.0], [320.0]),
    ]
    result = pvlib_planes([None, "garage", None])._calculate_pvlib_power(weather)
    row = result.iloc[0]
    assert row["ac_power"] == 1000.0
    assert row["pv_dc_power"] == 950.0 + 320.0
    assert row["plane_ac_1"] == 700.0
    assert row["plane_ac_0"] + row["plane_ac_2"] == pytest.approx(1000.0)
    assert row["plane_ac_0"] / row["plane_ac_2"] == pytest.approx(900.0 / 300.0)


@pytest.mark.asyncio
async def test_pvlib_writes_the_series_of_another_system(pvlib_planes):
    provider = pvlib_planes([None, "garage"])
    index = pd.date_range("2024-06-01 12:00", periods=2, freq="15min", tz="UTC")
    frame = pd.DataFrame(
        {
            "pv_dc_power": [500.0, 600.0],
            "ac_power": [450.0, 550.0],
            "plane_dc_0": [500.0, 600.0],
            "plane_ac_0": [450.0, 550.0],
            "plane_dc_1": [200.0, 210.0],
            "plane_ac_1": [180.0, 190.0],
        },
        index=index,
    )
    with (
        patch.object(Prediction, "keys_to_dataframe", return_value=pd.DataFrame()),
        patch.object(provider, "_calculate_pvlib_power", return_value=frame),
        patch.object(provider, "_update_value") as update,
    ):
        await provider.update_data(force_enable=True, force_update=True)
    written = {call.args[0]: call.args[1] for call in update.call_args_list}
    first = written[index[0]]
    assert first["pvforecast_ac_power"] == 450.0
    assert first["pvforecast_system_garage_ac_power"] == 180.0
    assert first["pvforecast_system_garage_dc_power"] == 200.0


# ------------------------------------------------------------------------- local backend


@pytest.fixture
def local_planes(config_eos):
    from akkudoktoreos.core.coreabc import get_ems

    def configure(planes):
        config_eos.merge_settings_from_dict(
            {
                "general": {"latitude": 52.52, "longitude": 13.405, "timezone": "UTC"},
                "prediction": {"hours": 96, "historic_hours": 48},
                "pvforecast": {
                    "provider": "PVForecastAkkudoktor",
                    "planes": planes,
                    "akkudoktor": {"backend": "local", "resolution_minutes": 15},
                },
            }
        )
        provider = PVForecastAkkudoktor()
        get_ems().set_start_datetime(pendulum.datetime(2025, 6, 15, tz="UTC"))
        return provider

    return configure


SOUTH = {"surface_tilt": 30.0, "surface_azimuth": 180.0, "peakpower": 10.0, "inverter_paco": 8000}
EAST = {"surface_tilt": 20.0, "surface_azimuth": 90.0, "peakpower": 4.0, "inverter_paco": 3000}


@pytest.mark.asyncio
async def test_local_another_system_leaves_the_default_system_bit_identical(local_planes):
    from test_pvforecastakkudoktorlocal import synthetic_openmeteo

    alone = await local_planes([SOUTH])._forecast_frame(synthetic_openmeteo())
    both = await local_planes([SOUTH, {**EAST, "system": "garage"}])._forecast_frame(
        synthetic_openmeteo()
    )
    for column in ("ac_power", "dc_power"):
        np.testing.assert_array_equal(both[column].to_numpy(), alone[column].to_numpy())
    garage = both["pvforecast_system_garage_ac_power"]
    assert garage.max() > 1000
    assert garage.max() <= 3000
    np.testing.assert_array_equal(
        garage.to_numpy(), both["pvforecast_plane_plane1_ac_power"].to_numpy()
    )


@pytest.mark.asyncio
async def test_local_planes_add_up_to_the_total(local_planes):
    from test_pvforecastakkudoktorlocal import synthetic_openmeteo

    frame = await local_planes([SOUTH, EAST])._forecast_frame(synthetic_openmeteo())
    day = frame.dropna(subset=["ac_power"])
    for kind in ("ac", "dc"):
        planes = (
            day[f"pvforecast_plane_plane0_{kind}_power"]
            + day[f"pvforecast_plane_plane1_{kind}_power"]
        )
        np.testing.assert_allclose(planes, day[f"{kind}_power"], rtol=1e-9, atol=1e-6)


# ------------------------------------------------------------------------------- adaptive


@pytest.fixture
def adaptive(config_eos):
    def configure(planes, total_key=None, max_ac_power_w=0.0):
        keys = [plane["measurement_key"] for plane in planes if plane.get("measurement_key")]
        keys += [total_key] if total_key else []
        config_eos.merge_settings_from_dict(
            dict(
                general=dict(latitude=50.0, longitude=10.0, timezone="Europe/Berlin"),
                pvforecast=dict(
                    provider="PVForecastAdaptiveAkkudoktor",
                    adaptive=dict(
                        regional_weather_model=None,
                        weather_models=["icon_seamless"],
                        total_measurement_key=total_key,
                        max_ac_power_w=max_ac_power_w,
                    ),
                    planes=planes,
                ),
                measurement=dict(
                    keys=keys,
                    channels={
                        key: dict(
                            quantity="power",
                            unit="W",
                            integration_method="hold",
                            max_gap_seconds=600,
                        )
                        for key in keys
                    },
                ),
            )
        )
        return PVForecastAdaptiveAkkudoktor()

    return configure


HYBRID = dict(
    name="Hybrid",
    peakpower=3,
    surface_tilt=20,
    surface_azimuth=180,
    measurement_key="hybrid",
    curtailment_sensitive=True,
)
MICRO = dict(
    name="Micro",
    peakpower=1,
    surface_tilt=20,
    surface_azimuth=180,
    measurement_key="micro",
    nowcast_reference=True,
)
GARAGE = dict(
    name="Garage",
    peakpower=2,
    surface_tilt=30,
    surface_azimuth=90,
    measurement_key="garage",
    inverter_paco=1200,
    system="garage",
)


def test_adaptive_signature_without_systems_is_unchanged(adaptive):
    provider = adaptive([HYBRID, MICRO])
    original = provider._signature()
    # As before the planes had the field `system`: the learning history stays valid.
    dump = PVForecastPlaneSetting.model_dump

    def without_system(self, *args, **kwargs):
        data = dump(self, *args, **kwargs)
        data.pop("system", None)
        return data

    with patch.object(PVForecastPlaneSetting, "model_dump", without_system):
        assert provider._signature() == original
    provider = adaptive([{**HYBRID, "system": None}, {**MICRO, "system": None}])
    assert provider._signature() == original
    provider = adaptive([HYBRID, {**MICRO, "system": "garage"}])
    assert provider._signature() != original


def test_adaptive_total_measurement_covers_the_default_system_only(adaptive):
    provider = adaptive(
        [{**HYBRID, "measurement_key": None}, {**MICRO, "measurement_key": None}, GARAGE],
        total_key="whole_plant",
    )
    assert [plane.measurement_key for plane in provider._learning_planes()] == [
        "whole_plant",
        "garage",
    ]
    assert provider._physical_keys(["whole_plant"]) == ["plane_0", "plane_1"]
    assert provider._physical_keys(["garage"]) == ["garage"]
    groups = provider._groups()
    assert groups["plant"] == ["whole_plant"]
    assert ["garage"] in groups.values()


def _issue_clock(issue):
    original = to_datetime

    def clock(*args, **kwargs):
        return (
            original(issue.to_pydatetime())
            if not args and kwargs.get("in_timezone")
            else original(*args, **kwargs)
        )

    return patch("akkudoktoreos.prediction.pvakkuadapt.to_datetime", side_effect=clock)


async def _adaptive_forecast(provider):
    from test_pvforecastakkudoktorlocal import synthetic_openmeteo

    with (
        _issue_clock(pd.Timestamp("2025-06-15T12:05:00+02:00")),
        patch.object(type(provider), "_request_local_forecast", return_value=synthetic_openmeteo()),
    ):
        await provider._update_data()
    series = {
        key: await provider.key_to_series(key)
        for key in (
            "pvforecast_ac_power",
            "pvforecast_dc_power",
            "pvforecast_system_garage_ac_power",
        )
        if key in provider.record_keys
    }
    await provider.delete_by_datetime()
    return series


@pytest.mark.asyncio
@pytest.mark.parametrize("max_ac_power_w", [0.0, 1500.0])
async def test_adaptive_another_system_leaves_the_default_system(adaptive, max_ac_power_w):
    alone = await _adaptive_forecast(adaptive([HYBRID, MICRO], max_ac_power_w=max_ac_power_w))
    both = await _adaptive_forecast(
        adaptive([HYBRID, MICRO, GARAGE], max_ac_power_w=max_ac_power_w)
    )
    for key in ("pvforecast_ac_power", "pvforecast_dc_power"):
        pd.testing.assert_series_equal(both[key], alone[key])
    garage = both["pvforecast_system_garage_ac_power"]
    assert garage.max() > 500
    # The inverter of the other system limits it, not max_ac_power_w of the default system.
    assert garage.max() <= 1200


# ------------------------------------------------------------------ prediction frame


def _request_and_grid(slots=4):
    from akkudoktoreos.optimization.request import PlanningRequest, RuntimeForecasts
    from akkudoktoreos.optimization.request.grid import Forecasts, build_time_grid

    grid = build_time_grid(
        interval_seconds=3600,
        horizon_hours=slots,
        tail_horizon_hours=0,
        prediction_hours=48,
        start=to_datetime("2026-09-16T10:00:00+02:00"),
        observation=to_datetime("2026-09-16T10:00:00+02:00"),
    )
    forecasts = Forecasts(
        pv_wh=np.zeros(slots),
        load_wh=np.zeros(slots),
        price_per_wh=np.zeros(slots),
        tariff_per_wh=np.zeros(slots),
        control_slots=slots,
    )
    request = PlanningRequest(soc={}, forecasts=RuntimeForecasts())
    return request, grid, forecasts


@pytest.mark.asyncio
async def test_the_prediction_frame_reads_the_series_per_plane_and_system(three_planes):
    three_planes("PVForecastForecastSolar", systems=(None, "garage", None))
    request, grid, forecasts = _request_and_grid()

    async def read(prediction, grid_, key, *, energy=False, supplied=None):
        assert energy
        if key == "pvforecast_plane_plane2_dc_power":
            raise KeyError(key)
        values = np.full(grid_.first + 2, 100.0)  # ends within the horizon
        values[grid_.first] = np.nan
        return values

    with patch("akkudoktoreos.optimization.request.request.read_series", side_effect=read):
        series = dict(await request._pv_series(grid, forecasts))
    assert list(series) == [
        "pvforecast_plane_plane0_ac_energy_wh",
        "pvforecast_plane_plane0_dc_energy_wh",
        "pvforecast_plane_plane1_ac_energy_wh",
        "pvforecast_plane_plane1_dc_energy_wh",
        "pvforecast_plane_plane2_ac_energy_wh",
        "pvforecast_system_garage_ac_energy_wh",
        "pvforecast_system_garage_dc_energy_wh",
    ]
    np.testing.assert_array_equal(
        series["pvforecast_system_garage_ac_energy_wh"], [np.nan, 100.0, np.nan, np.nan]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["PVForecastVrm", None])
async def test_no_series_without_a_provider_per_plane(three_planes, provider):
    three_planes(provider)
    request, grid, forecasts = _request_and_grid()
    with patch("akkudoktoreos.optimization.request.request.read_series") as read:
        assert await request._pv_series(grid, forecasts) == ()
    read.assert_not_called()


@pytest.mark.asyncio
async def test_the_series_are_reported_and_do_not_change_the_plan(config_eos, fake_measurement):
    from dataclasses import replace

    from test_planninggrid import flat_forecasts, house
    from test_requestfixtures import resolve_task

    from akkudoktoreos.optimization.planner import run_planning

    task = await resolve_task(
        config_eos, house(), {"bat1": 50}, horizon=4, forecasts=flat_forecasts(48, 300.0, 3e-4)
    )
    garage = np.array([0.0, 120.0, np.nan, 80.0])
    with_series = replace(task, pv_series_wh=(("pvforecast_system_garage_ac_energy_wh", garage),))
    plain = run_planning(task).optimization_solution
    reported = run_planning(with_series).optimization_solution
    frame = reported.prediction.to_dataframe()
    np.testing.assert_array_equal(frame["pvforecast_system_garage_ac_energy_wh"], garage)
    # A missing value is null in the answer, not NaN.
    payload = json.loads(reported.prediction.model_dump_json())["data"]
    assert [row["pvforecast_system_garage_ac_energy_wh"] for row in payload.values()] == [
        0.0,
        120.0,
        None,
        80.0,
    ]
    pd.testing.assert_frame_equal(
        reported.solution.to_dataframe(), plain.solution.to_dataframe()
    )
    pd.testing.assert_frame_equal(
        frame.drop(columns="pvforecast_system_garage_ac_energy_wh"),
        plain.prediction.to_dataframe(),
    )
