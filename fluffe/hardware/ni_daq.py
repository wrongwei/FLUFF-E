"""
ni_daq.py -- load-cell gauge voltages through NI-DAQmx (the only file that
imports `nidaqmx`).

One continuous analog-input task, timed by the DAQ's own hardware sample
clock. Sample k of an acquisition is taken exactly k / rate seconds after
sample 0, independent of anything the PC is doing; that clock is the time
base of every output file. The PC only has to empty the buffer often enough.
"""

from __future__ import annotations

import time

import numpy as np

from .base import Daq, DaqError

_BUFFER_S = 20.0        # on-PC buffer; read() must be called more often than this


def _terminal_config(name: str):
    """Resolve a terminal-configuration name across nidaqmx versions."""
    from nidaqmx.constants import TerminalConfiguration
    aliases = {"DIFF": ["DIFF", "DIFFERENTIAL", "BAL_DIFF"],
               "PSEUDO_DIFF": ["PSEUDO_DIFF", "PSEUDODIFFERENTIAL"]}
    for n in aliases.get(name.upper(), [name.upper()]):
        if hasattr(TerminalConfiguration, n):
            return getattr(TerminalConfiguration, n)
    raise ValueError(f"Unknown terminal configuration '{name}'")


class NiDaq(Daq):
    def __init__(self, channels="Dev1/ai0:5", rate_hz=1000.0,
                 terminal_config="DEFAULT"):
        self.channels = channels
        self.rate_hz = float(rate_hz)
        self.terminal_config = terminal_config
        self._task = None
        self._reader = None
        self._running = False

    def connect(self):
        import nidaqmx
        from nidaqmx.constants import AcquisitionType
        from nidaqmx.stream_readers import AnalogMultiChannelReader
        try:
            self._task = nidaqmx.Task()
            self._task.ai_channels.add_ai_voltage_chan(
                self.channels, terminal_config=_terminal_config(self.terminal_config),
                min_val=-10.0, max_val=10.0)
            self._task.timing.cfg_samp_clk_timing(
                rate=self.rate_hz, sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=int(self.rate_hz * _BUFFER_S))
            n = self._task.number_of_channels
            if n != self.n_channels:
                raise DaqError(f"'{self.channels}' is {n} channels; the load cell "
                               f"needs {self.n_channels}")
            # The device may coerce the rate; use what it actually runs at.
            self.rate_hz = float(self._task.timing.samp_clk_rate)
            self._reader = AnalogMultiChannelReader(self._task.in_stream)
        except DaqError:
            self.close()
            raise
        except Exception as e:
            self.close()
            raise DaqError(f"could not set up the DAQ ({self.channels}): {e}") from e

    def close(self):
        if self._task is not None:
            try:
                self._task.close()
            except Exception:
                pass
        self._task, self._reader, self._running = None, None, False

    def start(self):
        try:
            if self._running:
                self._task.stop()
            self._task.start()
            self._running = True
        except Exception as e:
            raise DaqError(f"could not start the acquisition: {e}") from e

    def stop(self):
        if self._task is not None and self._running:
            try:
                self._task.stop()
            finally:
                self._running = False

    def read(self):
        try:
            n = int(self._task.in_stream.avail_samp_per_chan)
            t_pc = time.perf_counter()      # the moment the count was current
            if n <= 0:
                return np.empty((0, self.n_channels)), t_pc
            buf = np.empty((self.n_channels, n), dtype=np.float64)
            self._reader.read_many_sample(buf, number_of_samples_per_channel=n,
                                          timeout=2.0)
            return buf.T, t_pc
        except Exception as e:
            raise DaqError(f"DAQ read failed: {e}") from e
