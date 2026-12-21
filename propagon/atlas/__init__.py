"""Propagon Atlas: the scenario library (2.10 to 2.15).

* 2.10 :mod:`propagon.atlas.format`: one open file per ray-traced scenario
  (:class:`Scenario`, :func:`load`, :func:`trace_scenario`).
* 2.13 :mod:`propagon.atlas.city`: any place on Earth to a finished scenario
  (:func:`city_scenario`, :func:`build_cities`).
"""
from .format import (FACE_KINDS, FORMAT_VERSION, SUFFIX, DeviceSet, Scenario, fc_key, load,  # noqa: F401
                     trace_scenario, tracer_settings)
from .city import (LIBRARY_CARRIERS, LIBRARY_TRACER, assign_materials, bbox_around, build_cities,  # noqa: F401
                   city_scenario, city_scene, place_base_stations, user_grid)
