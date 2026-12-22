"""
vfd.py -- water-channel pump drives over Modbus RTU (the only file that
imports `pymodbus`).

Each pump has its own variable-frequency drive on its own serial port. The
frequency command is a holding register in Hz x 100 (4000 = 40 Hz). Based on
the lab's vfdtestwith2.py. A port is opened only for the duration of one
read or write, so the drives stay available to other tools between calls.
"""

from __future__ import annotations

from .base import Pumps, PumpError


class ModbusPumps(Pumps):
    def __init__(self, ports, baudrate=9600, device_id=1, register=895,
                 max_setting=5000):
        self.ports = list(ports)
        self.baudrate = baudrate
        self.device_id = device_id
        self.register = register
        self.max_setting = max_setting

    def _client(self, port):
        from pymodbus.client import ModbusSerialClient
        client = ModbusSerialClient(port=port, baudrate=self.baudrate, parity="N",
                                    stopbits=1, bytesize=8, timeout=2)
        if not client.connect():
            raise PumpError(f"could not open pump drive on {port}")
        return client

    def _call(self, fn, **kwargs):
        """pymodbus renamed the unit-address keyword between versions."""
        try:
            return fn(device_id=self.device_id, **kwargs)
        except TypeError:
            return fn(slave=self.device_id, **kwargs)

    def set_setting(self, setting):
        setting = int(round(setting))
        if not 0 <= setting <= self.max_setting:
            raise PumpError(f"pump setting {setting} outside 0..{self.max_setting}")
        for port in self.ports:
            client = self._client(port)
            try:
                result = self._call(client.write_register, address=self.register,
                                    value=setting)
                if result.isError():
                    raise PumpError(f"pump drive on {port} rejected setting {setting}")
            finally:
                client.close()

    def get_settings(self):
        values = []
        for port in self.ports:
            client = self._client(port)
            try:
                result = self._call(client.read_holding_registers,
                                    address=self.register, count=1)
                if result.isError():
                    raise PumpError(f"could not read pump drive on {port}")
                values.append(int(result.registers[0]))
            finally:
                client.close()
        return values


class DisabledPumps(Pumps):
    """Used when flume control is switched off in rig.json: does nothing."""
    enabled = False

    def set_setting(self, setting):
        pass

    def get_settings(self):
        return []
