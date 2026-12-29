"""Abstract and base classes for pvforecast predictions.

Notes:
    - Ensure appropriate API keys or configurations are set up if required by external data sources.
"""

import re
import unicodedata
from abc import abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, ClassVar, Generic, List, Optional, TypeVar

import pandas as pd
from loguru import logger
from pydantic import Field

from akkudoktoreos.prediction.predictionabc import PredictionProvider, PredictionRecord
from akkudoktoreos.utils.datetimeutil import DateTime, to_datetime, to_duration


PLANE_KEY = "pvforecast_plane_{plane}_{kind}_power"
SYSTEM_KEY = "pvforecast_system_{system}_{kind}_power"


def plane_key_ids(planes: Sequence[Any]) -> list[str]:
    """Return the key part of each plane: its name, else ``plane<index>``.

    The name is reduced to lower case ASCII letters, digits and underscores. A plane without
    a usable name, or whose name gives the same key part as another one, is named by its
    index (from 0, in the order of ``pvforecast.planes``).

    Args:
        planes: The planes of ``pvforecast.planes``.

    Returns:
        One unique key part per plane.
    """
    ids = []
    for plane in planes:
        name = unicodedata.normalize("NFKD", getattr(plane, "name", None) or "")
        ascii_name = name.encode("ascii", "ignore").decode().lower()
        ids.append(re.sub(r"[^a-z0-9]+", "_", ascii_name).strip("_"))
    while True:
        counts = Counter(ids)
        unique = [
            key if key and counts[key] == 1 else f"plane{index}" for index, key in enumerate(ids)
        ]
        if unique == ids:
            return ids
        ids = unique


@dataclass(frozen=True)
class PlaneLayout:
    """The planes of the PV forecast and the PV system each one belongs to."""

    ids: tuple[str, ...]
    systems: tuple[Optional[str], ...]

    @property
    def default(self) -> tuple[int, ...]:
        """Indexes of the planes of the default system, the one the optimization plans with."""
        return tuple(index for index, system in enumerate(self.systems) if system is None)

    @property
    def others(self) -> dict[str, tuple[int, ...]]:
        """Indexes of the planes of each other PV system, in the order of the planes."""
        result: dict[str, list[int]] = {}
        for index, system in enumerate(self.systems):
            if system is not None:
                result.setdefault(system, []).append(index)
        return {system: tuple(indexes) for system, indexes in result.items()}

    def keys(self) -> list[str]:
        """Record keys of the forecast per plane and per other PV system."""
        keys = [
            PLANE_KEY.format(plane=plane, kind=kind) for plane in self.ids for kind in ("ac", "dc")
        ]
        keys += [
            SYSTEM_KEY.format(system=system, kind=kind)
            for system in self.others
            for kind in ("ac", "dc")
        ]
        return keys


def plane_layout(planes: Optional[Sequence[Any]]) -> PlaneLayout:
    """Return the layout of the configured planes."""
    planes = planes or []
    return PlaneLayout(
        ids=tuple(plane_key_ids(planes)),
        systems=tuple(getattr(plane, "system", None) for plane in planes),
    )


class PVForecastDataRecord(PredictionRecord):
    """Represents a pvforecast data record containing various pvforecast attributes at a specific datetime.

    Besides the totals, a provider that forecasts each plane (`supports_systems`) gives the
    power per plane (`pvforecast_plane_<plane>_ac_power`, `..._dc_power`) and per other PV
    system (`pvforecast_system_<system>_ac_power`, `..._dc_power`).
    """

    pvforecast_dc_power: Optional[float] = Field(
        default=None,
        json_schema_extra={
            "description": "DC power of the default PV system, all planes without `system` (W)."
        },
    )
    pvforecast_ac_power: Optional[float] = Field(
        default=None,
        json_schema_extra={
            "description": "AC power of the default PV system, all planes without `system`; "
            "the PV power the optimization plans with (W)."
        },
    )

    @classmethod
    def configured_data_keys(cls) -> list[str]:
        """Keys of the forecast per plane and per other PV system."""
        return plane_layout(cls.config.pvforecast.planes).keys()


PVForecastDataRecordT = TypeVar("PVForecastDataRecordT", bound=PVForecastDataRecord)


class PVForecastProvider(PredictionProvider[PVForecastDataRecordT], Generic[PVForecastDataRecordT]):
    """Abstract base class for pvforecast providers.

    PVForecastProvider is a thread-safe singleton, ensuring only one instance of this class is created.

    Configuration variables:
        provider (str): Prediction provider for pvforecast.

    Attributes:
        hours (int, optional): The number of hours into the future for which predictions are generated.
        historic_hours (int, optional): The number of past hours for which historical data is retained.
        latitude (float, optional): The latitude in degrees, must be within -90 to 90.
        longitude (float, optional): The longitude in degrees, must be within -180 to 180.
        start_datetime (datetime, optional): The starting datetime for predictions (inlcusive), defaults to the current datetime if unspecified.
        end_datetime (datetime, computed): The datetime representing the end of the prediction range (exclusive),
            calculated based on `start_datetime` and `hours`.
        keep_datetime (datetime, computed): The earliest datetime for retaining historical data (inclusive), calculated
            based on `start_datetime` and `historic_hours`.
    """

    # overload
    records: List[PVForecastDataRecordT] = Field(
        default_factory=list,
        json_schema_extra={"description": "List of PVForecastDataRecord records"},
    )

    # Whether the provider forecasts each plane: only then can it keep the planes of another
    # PV system apart from the default system.
    supports_systems: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def provider_id(cls) -> str:
        return "PVForecastProvider"

    def enabled(self) -> bool:
        logger.debug(
            f"PVForecastProvider ID {self.provider_id()} vs. config {self.config.pvforecast.provider}"
        )
        return self.provider_id() == self.config.pvforecast.provider

    @property
    def _layout(self) -> PlaneLayout:
        """The configured planes and their PV systems."""
        return plane_layout(self.config.pvforecast.planes)

    def _plane_values(
        self, ac_power: Sequence[float], dc_power: Sequence[float]
    ) -> dict[str, float]:
        """Return the record values of one interval from the power of each plane.

        The totals are the sums over the planes of the default system, added in the order of
        the planes like a sum over all planes when there is no other system.

        Args:
            ac_power: AC power of each plane (W), in the order of ``pvforecast.planes``.
            dc_power: DC power of each plane (W), likewise.

        Returns:
            The totals, the power per plane and per other PV system.

        Raises:
            ValueError: If the number of values does not match the planes and there is more
                than one PV system, so the values cannot be assigned to a system.
        """
        layout = self._layout
        if len(ac_power) != len(layout.ids) or len(dc_power) != len(layout.ids):
            if layout.others:
                raise ValueError(
                    f"Got {len(ac_power)} plane values for {len(layout.ids)} configured planes:"
                    " they cannot be assigned to the PV systems."
                )
            # As before the planes had series of their own: the totals sum all values.
            return {
                "pvforecast_dc_power": sum(dc_power),
                "pvforecast_ac_power": sum(ac_power),
            }
        values = {
            "pvforecast_dc_power": sum(dc_power[index] for index in layout.default),
            "pvforecast_ac_power": sum(ac_power[index] for index in layout.default),
        }
        for index, plane in enumerate(layout.ids):
            values[PLANE_KEY.format(plane=plane, kind="ac")] = ac_power[index]
            values[PLANE_KEY.format(plane=plane, kind="dc")] = dc_power[index]
        for system, indexes in layout.others.items():
            values[SYSTEM_KEY.format(system=system, kind="ac")] = sum(
                ac_power[index] for index in indexes
            )
            values[SYSTEM_KEY.format(system=system, kind="dc")] = sum(
                dc_power[index] for index in indexes
            )
        return values

    @property
    def _measured_key(self) -> Optional[str]:
        """Record key of measured values that are stored along with the forecast, if any."""
        return None

    async def key_to_raw_series(
        self,
        key: str,
        start_datetime: Optional[DateTime] = None,
        end_datetime: Optional[DateTime] = None,
        dropna: bool = True,
    ) -> pd.Series:
        """Return the raw time series stored for a key.

        Records that hold a measured value but no forecast are no forecast slots. They are
        left out of the forecast series, as the planning infers the slot length from it.

        Args:
            key: Field name to extract from the stored records.
            start_datetime: Inclusive lower bound for timestamps.
            end_datetime: Exclusive upper bound for timestamps.
            dropna: Whether to discard records whose value is None or NaN.

        Returns:
            A pandas Series indexed by the original timestamps.

        Raises:
            KeyError: If the key does not exist.
        """
        series = await super().key_to_raw_series(key, start_datetime, end_datetime, dropna)
        if (
            dropna
            or self._measured_key is None
            or key not in ("pvforecast_ac_power", "pvforecast_dc_power")
        ):
            return series
        measured = await super().key_to_raw_series(self._measured_key, start_datetime, end_datetime)
        return series[series.notna() | ~series.index.isin(measured.index)]

    async def _drop_off_grid_records(self, date_times: list[DateTime]) -> None:
        """Remove the stored records that a new forecast with another time grid makes obsolete.

        The planning infers the slot length from the distances between the stored values.
        Records of an earlier forecast between the slots of the new one would make it look
        incomplete. Measured values stay, only the forecast values of
        their records are removed.

        Args:
            date_times: Date-times of the new forecast.
        """
        new = sorted({int(date_time.timestamp()) for date_time in date_times})
        if len(new) < 2:
            return
        stored = await self.key_to_raw_series("pvforecast_ac_power", dropna=False)
        old = {int(stamp.timestamp()) for stamp in stored.index}
        slot = min([3600, *(right - left for left, right in pairwise(new))])
        stamps = sorted(old.union(new))
        if all(right - left >= slot for left, right in pairwise(stamps)):
            return
        measured: set[int] = set()
        if self._measured_key is not None:
            measured_series = await self.key_to_raw_series(self._measured_key)
            measured = {int(stamp.timestamp()) for stamp in measured_series.index}
        forecast_keys = set(self.record_keys_writable) - {"date_time", self._measured_key}
        for stamp in sorted(old.difference(new)):
            if not (stamp - new[0]) % slot:
                continue
            start = to_datetime(stamp, in_timezone="UTC")
            end = start + to_duration("1 second")
            if stamp in measured:
                for key in forecast_keys:
                    await self.key_delete_by_datetime(key, start, end)
            else:
                await self.delete_by_datetime(start, end)
