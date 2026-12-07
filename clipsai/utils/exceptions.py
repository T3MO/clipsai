"""
Exceptions that can be raised by the utils package.
"""


class ConfigError(Exception):
    pass


class EnvironmentVariableNotSetError(Exception):
    pass


class InvalidComputeDeviceError(Exception):
    pass


class InvalidInputDataError(Exception):
    pass


class TimerError(Exception):
    pass


class NoSpeechError(Exception):
    # moved here from the removed clipsai.transcribe package (lite fork)
    pass
