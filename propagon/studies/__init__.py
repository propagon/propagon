"""Ready-made studies: a question in, an answer with its report out.

Each study is a complete simulation for a question that comes up again and again. It
has a setup file with every setting explained, runs as it is, and writes one report
with the answer, the charts, what it assumes and what it does not tell you.

=============  ==========================================================================
``sites``      Where should I put base stations, and how many do I need?
``band``       Which frequency band should I use?
``spacing``    How far apart can base stations be?
``users``      How many users can one cell serve?
``antennas``   How many antennas does a base station need?
``indoor``     Is a network outside enough for the people inside?
``night``      How much energy can the network save when few people use it?
``satellite``  Can a satellite reach an ordinary phone?
=============  ==========================================================================

From the command line::

    propagon study list
    propagon study new band             # writes band.toml, ready to change
    propagon study run band.toml        # writes study-band/report.html

In Python::

    from propagon import studies
    r = studies.run("band", target_down_mbps=100)
    print(r.answer)
    r.save("band-study")

The numbers come from the simulators of Propagon. Intervals behind a number are the
spread between repeats with other random users and channels, not the error of the
models. A study of your own is a function with :func:`study` above it.
"""
from .core import (
    Context,
    Rows,
    Setting,
    SettingError,
    Study,
    StudyResult,
    bars,
    catalog,
    cdf,
    heat,
    lines,
    load_setup,
    run,
    setup_text,
    study,
    table,
)
from .estimate import Value, difference, mean

__all__ = ["run", "catalog", "setup_text", "load_setup", "study", "Study", "StudyResult", "Setting", "Rows", "Context",
           "SettingError", "Value", "mean", "difference", "lines", "cdf", "bars", "heat", "table"]
