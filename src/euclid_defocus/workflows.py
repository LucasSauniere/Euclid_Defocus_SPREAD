"""Reusable entry points for saved detector tables and validation notebooks."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .ee_tools import DetectorEE50Analyzer
from .image_tools import MasterTableBuilder
from .predictions_tools import DetectorAberrationAnalyzer


@dataclass(frozen=True)
class AnalysisConfig:
    """Options shared by detector matching, aberration validation and EE50."""

    type_focus: str = "focus"
    detector_ids: list[str] | None = None
    aberration_type: str = "defocus"
    dict_conditions: dict[str, Any] = field(default_factory=dict)
    filter_saturated: bool = True
    filter_multiple_sources: bool = True
    use_global_scale: bool = False
    centroid_method: str = "windowed_centroid"
    ee_method: str = "profile"


def load_config(path: str | Path) -> AnalysisConfig:
    """Load a profile, converting JSON bounds to the builder's tuple format."""
    with Path(path).open(encoding="utf-8") as stream:
        options = json.load(stream)
    if "dict_conditions" in options:
        options["dict_conditions"] = {
            name: tuple(condition) if isinstance(condition, list) and len(condition) == 2 else condition
            for name, condition in options["dict_conditions"].items()
        }
    return AnalysisConfig(**options)


def load_detector_tables(config: AnalysisConfig, extended: bool = True):
    """Return unfiltered detector tables; prediction arrays align to original rows."""
    builder = MasterTableBuilder(config.type_focus, extended=extended)
    ids = config.detector_ids
    if ids is None:
        ids = DetectorAberrationAnalyzer.get_all_detector_ids()
    return {
        detector_id: builder.load_table(detector_id=detector_id, verbose=False)[0]
        for detector_id in ids
    }


def run_aberration_analysis(config: AnalysisConfig) -> DetectorAberrationAnalyzer:
    """Process extended tables with existing prediction, filtering and fitting order."""
    builder = MasterTableBuilder(config.type_focus, extended=True)
    analyzer = DetectorAberrationAnalyzer(
        type_focus=config.type_focus,
        aberration_type=config.aberration_type,
        dict_conditions=config.dict_conditions,
        filter_saturated=config.filter_saturated,
        filter_multiple_sources=config.filter_multiple_sources,
    )
    analyzer.process_all_detectors(
        builder, detector_ids=config.detector_ids,
        use_global_scale=config.use_global_scale,
    )
    return analyzer


def run_ee50_analysis(config: AnalysisConfig) -> DetectorEE50Analyzer:
    """Compute existing EE50 metrics from extended saved detector tables."""
    builder = MasterTableBuilder(config.type_focus, extended=True)
    analyzer = DetectorEE50Analyzer(
        type_focus=config.type_focus,
        dict_conditions=config.dict_conditions,
        centroid_method=config.centroid_method,
        ee_method=config.ee_method,
        filter_saturated=config.filter_saturated,
        filter_multiple_sources=config.filter_multiple_sources,
    )
    analyzer.process_all_detectors(builder, detector_ids=config.detector_ids)
    return analyzer
