"""Hardware in the loop: Propagon channels for real radios and real 5G
software (7.0).

* :class:`ChannelEmulator`: a stream of IQ samples through any Propagon
  channel, in real time where the computer is fast enough;
* :mod:`~propagon.hil.radio`: software radios, recordings, the network radio of
  the open 5G stacks, and hardware through SoapySDR, all used the same way;
* :mod:`~propagon.hil.stacks`: a channel between the gNB and the UE of
  OpenAirInterface and srsRAN;
* :mod:`~propagon.hil.listener`: Propagon's receivers, classical and trained,
  on the signals of a running stack;
* :mod:`~propagon.hil.files`: recordings and playback files for signal
  generators and channel emulators.
"""
from .emulator import ChannelEmulator, FadingSource, PlaybackSource, StaticSource, as_source  # noqa: F401
from .files import Recording, load_iq, save_iq, save_taps  # noqa: F401
from .listener import Block, DataChannel, Listener  # noqa: F401
from .radio import FileRadio, LoopbackRadio, Radio, SoapyRadio, ZmqRadio, find_radios  # noqa: F401
from .stacks import BridgeStats, RfsimBridge, ZmqBridge  # noqa: F401
