"""
Real device drivers, exercised against stand-in SDK modules (no hardware,
and the real SDKs are never imported), plus the simulated devices.
"""

import sys
import types

import numpy as np
import pytest

from fluffe.config import FlumeConfig
from fluffe.flume import setting_to_speed, speed_to_setting
from fluffe.hardware.base import ArmError, DaqError, PumpError

POSE = [525.0, 110.0, -160.0, 180.0, 0.0, 147.67]


# ---------------------------------------------------------------- flume
def test_flume_calibration_is_40hz_for_80cm_s():
    cfg = FlumeConfig()
    assert speed_to_setting(80.0, cfg) == 4000
    assert speed_to_setting(0.0, cfg) == 0
    assert speed_to_setting(20.0, cfg, water_depth_mm=450.0) == 1000   # depth ignored (for now)
    assert setting_to_speed(4000, cfg) == 80.0
    with pytest.raises(ValueError):
        speed_to_setting(120.0, cfg)             # beyond 50 Hz
    with pytest.raises(ValueError):
        speed_to_setting(-1.0, cfg)


# ---------------------------------------------------------------- pumps
class FakeModbusClient:
    opened, registers, fail_connect = [], {}, False

    def __init__(self, port, **kwargs):
        self.port = port
        assert kwargs["baudrate"] == 9600 and kwargs["parity"] == "N"

    def connect(self):
        FakeModbusClient.opened.append(self.port)
        return not FakeModbusClient.fail_connect

    def close(self):
        FakeModbusClient.opened.remove(self.port)

    def write_register(self, address, value, device_id):
        FakeModbusClient.registers[(self.port, address, device_id)] = value
        return types.SimpleNamespace(isError=lambda: False)

    def read_holding_registers(self, address, count, device_id):
        value = FakeModbusClient.registers.get((self.port, address, device_id), 0)
        return types.SimpleNamespace(isError=lambda: False, registers=[value])


@pytest.fixture
def pumps(monkeypatch):
    client = types.ModuleType("pymodbus.client")
    client.ModbusSerialClient = FakeModbusClient
    monkeypatch.setitem(sys.modules, "pymodbus", types.ModuleType("pymodbus"))
    monkeypatch.setitem(sys.modules, "pymodbus.client", client)
    FakeModbusClient.opened, FakeModbusClient.registers = [], {}
    FakeModbusClient.fail_connect = False
    from fluffe.hardware.vfd import ModbusPumps
    return ModbusPumps(["COM3", "COM4"])


def test_pumps_write_both_drives_and_release_the_ports(pumps):
    pumps.set_setting(1500)
    assert FakeModbusClient.registers == {("COM3", 895, 1): 1500, ("COM4", 895, 1): 1500}
    assert pumps.get_settings() == [1500, 1500]
    assert FakeModbusClient.opened == []         # ports closed again


def test_pumps_refuse_out_of_range_and_report_dead_ports(pumps):
    with pytest.raises(PumpError):
        pumps.set_setting(6000)
    with pytest.raises(PumpError):
        pumps.set_setting(-5)
    assert FakeModbusClient.registers == {}
    FakeModbusClient.fail_connect = True
    with pytest.raises(PumpError, match="COM3"):
        pumps.set_setting(100)


# ---------------------------------------------------------------- arm
class FakeXArmAPI:
    """Records calls; behaves like a healthy controller unless told otherwise."""

    def __init__(self, ip, do_not_open=False):
        self.ip, self.calls = ip, []
        self.connected, self.error_code, self.moving = False, 0, False
        self.servo_code = 0
        self._callback = None

    @property
    def has_error(self):
        return self.error_code != 0

    def _rec(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        return 0

    def register_error_warn_changed_callback(self, cb):
        self._callback = cb

    def connect(self):
        self.connected = True

    def disconnect(self): self._rec("disconnect")
    def motion_enable(self, enable=True): return self._rec("motion_enable", enable)
    def clean_warn(self): return self._rec("clean_warn")
    def set_mode(self, mode): return self._rec("set_mode", mode)
    def set_state(self, state=0): return self._rec("set_state", state)
    def set_tcp_offset(self, offset, wait=True): return self._rec("set_tcp_offset", offset)
    def set_position(self, **kw): return self._rec("set_position", **kw)
    def emergency_stop(self): return self._rec("emergency_stop")
    def get_is_moving(self): return self.moving
    def get_position(self, is_radian=False): return 0, list(POSE)
    def get_servo_angle(self, is_radian=False): return 0, [1, 2, 3, 4, 5, 6, 0]

    def clean_error(self):
        self.error_code = 0
        return self._rec("clean_error")

    def set_servo_cartesian(self, pose, is_radian=False):
        self._rec("set_servo_cartesian", pose)
        return self.servo_code

    def get_inverse_kinematics(self, pose, input_is_radian=False, return_is_radian=False):
        return (0, [0] * 6) if pose[0] < 900 else (10, [])

    def raise_fault(self, code):
        self.error_code = code
        self._callback({"error_code": code, "warn_code": 0})


@pytest.fixture
def arm(monkeypatch):
    wrapper = types.ModuleType("xarm.wrapper")
    wrapper.XArmAPI = FakeXArmAPI
    monkeypatch.setitem(sys.modules, "xarm", types.ModuleType("xarm"))
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper)
    monkeypatch.setattr("time.sleep", lambda s: None)
    from fluffe.hardware.xarm_arm import XArm
    a = XArm("192.168.1.235")
    a.connect()
    return a


def names(arm):
    return [c[0] for c in arm.api.calls]


def test_arm_connect_enables_position_mode(arm):
    assert arm.api.connected and arm.fault() is None
    assert ("set_mode", (0,), {}) in arm.api.calls


def test_arm_moves_are_non_blocking_and_gentle(arm):
    arm.move_line(POSE, speed=30, acc=200)
    kwargs = arm.api.calls[-1][2]
    assert kwargs["wait"] is False and kwargs["speed"] == 30 and kwargs["mvacc"] == 200
    assert (kwargs["x"], kwargs["z"], kwargs["yaw"]) == (525.0, -160.0, 147.67)
    assert np.allclose(arm.get_pose(), POSE)
    assert np.allclose(arm.get_joints(), [1, 2, 3, 4, 5, 6])


def test_arm_servo_mode(arm):
    arm.enter_servo()
    assert ("set_mode", (1,), {}) in arm.api.calls
    arm.servo(POSE)
    assert arm.api.calls[-1][:2] == ("set_servo_cartesian", (POSE,))
    arm.exit_servo()
    assert arm.api.calls[-2] == ("set_mode", (0,), {})


def test_arm_refusal_raises(arm):
    arm.api.servo_code = 9
    with pytest.raises(ArmError):
        arm.servo(POSE)


def test_arm_fault_is_latched_and_blocks_commands(arm):
    arm.api.raise_fault(31)                      # collision, from the SDK's thread
    assert arm.fault()[0] == 31
    with pytest.raises(ArmError, match="C31"):
        arm.servo(POSE)
    with pytest.raises(ArmError, match="C31"):
        arm.move_line(POSE, 30, 200)
    # Nothing was sent to the faulted arm.
    assert "set_position" not in names(arm) and "set_servo_cartesian" not in names(arm)
    assert arm.clear_fault() is True
    assert arm.fault() is None
    arm.servo(POSE)                              # usable again


def test_arm_emergency_stop_and_halt(arm):
    arm.emergency_stop()
    assert names(arm)[-1] == "emergency_stop"
    arm.halt()
    assert ("set_state", (4,), {}) in arm.api.calls
    assert names(arm)[-1] == "set_state" and arm.api.calls[-1][1] == (0,)


def test_arm_controller_reachability(arm):
    assert arm.controller_reachable(POSE) is True
    assert arm.controller_reachable([950.0] + POSE[1:]) is False


# ---------------------------------------------------------------- DAQ
class FakeTask:
    def __init__(self):
        self.number_of_channels = 6
        self.started = 0
        self.available = 0
        self.in_stream = types.SimpleNamespace(avail_samp_per_chan=0)
        self.timing = types.SimpleNamespace(samp_clk_rate=999.5)
        self.timing.cfg_samp_clk_timing = lambda **kw: setattr(self, "clock", kw)
        self.ai_channels = types.SimpleNamespace(
            add_ai_voltage_chan=lambda chan, **kw: setattr(self, "channels", (chan, kw)))

    def start(self): self.started += 1
    def stop(self): self.started -= 1
    def close(self): self.closed = True


@pytest.fixture
def daq(monkeypatch):
    task = FakeTask()

    class Reader:
        def __init__(self, stream): pass

        def read_many_sample(self, buf, number_of_samples_per_channel, timeout):
            buf[:] = np.arange(6)[:, None] + np.arange(number_of_samples_per_channel) / 100

    nidaqmx = types.ModuleType("nidaqmx")
    nidaqmx.Task = lambda: task
    constants = types.ModuleType("nidaqmx.constants")
    constants.AcquisitionType = types.SimpleNamespace(CONTINUOUS="continuous")
    constants.TerminalConfiguration = types.SimpleNamespace(DEFAULT="default", DIFF="diff")
    readers = types.ModuleType("nidaqmx.stream_readers")
    readers.AnalogMultiChannelReader = Reader
    for name, module in (("nidaqmx", nidaqmx), ("nidaqmx.constants", constants),
                         ("nidaqmx.stream_readers", readers)):
        monkeypatch.setitem(sys.modules, name, module)
    from fluffe.hardware.ni_daq import NiDaq
    d = NiDaq("Dev1/ai0:5", 1000.0, "DEFAULT")
    d.connect()
    return d, task


def test_daq_uses_the_hardware_clock_continuously(daq):
    d, task = daq
    assert task.channels[0] == "Dev1/ai0:5"
    assert task.channels[1]["min_val"] == -10.0 and task.channels[1]["max_val"] == 10.0
    assert task.clock["sample_mode"] == "continuous" and task.clock["rate"] == 1000.0
    assert d.rate_hz == 999.5                    # the rate the device really runs at


def test_daq_read_returns_samples_by_row(daq):
    d, task = daq
    d.start()
    data, t_pc = d.read()
    assert data.shape == (0, 6) and t_pc > 0
    task.in_stream.avail_samp_per_chan = 4
    data, _ = d.read()
    assert data.shape == (4, 6)
    assert np.allclose(data[0], [0, 1, 2, 3, 4, 5])          # one column per gauge
    assert np.allclose(data[:, 0], [0, 0.01, 0.02, 0.03])    # one row per sample
    d.start()                                    # restart = fresh sample count
    assert task.started == 1
    d.stop()
    assert task.started == 0


def test_daq_errors_are_wrapped(daq):
    d, task = daq
    task.in_stream = None
    with pytest.raises(DaqError):
        d.read()


# ---------------------------------------------------------------- simulated arm
def test_sim_arm_follows_setpoints_and_faults_on_demand():
    import time
    from fluffe import kinematics as kin
    from fluffe.hardware.sim import SimArm
    a = SimArm(POSE, kin.tool_matrix([0, 0, 200, 0, 0, 142.2]),
               [12, 12, -83, 0, 71, 82], time_scale=500.0)
    target = np.array(POSE) + [0, 0, 50, 0, 0, 0]
    a.move_line(target, 30, 200)
    assert a.is_moving()
    time.sleep(0.1)
    assert not a.is_moving() and np.allclose(a.get_pose()[:3], target[:3])
    assert abs(a.get_pose()[3]) == 180.0         # reported wrapped, like the xArm
    a.enter_servo()
    a.servo(target + [5, 0, 0, 0, 0, 0])
    time.sleep(0.2)
    assert a.get_pose()[0] == pytest.approx(530.0, abs=0.1)
    a.fault_at_servo_count = a.servo_count + 1
    with pytest.raises(ArmError):
        a.servo(target)
    assert a.fault()[0] == 31
    with pytest.raises(ArmError):
        a.move_line(target, 30, 200)
    assert a.clear_fault() and a.fault() is None
