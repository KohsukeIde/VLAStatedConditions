"""The GPUs a local launcher may use, one evaluation process per GPU.

visible_devices() returns the list of device ids, as strings, in the order slots use them:
CUDA_VISIBLE_DEVICES when the user set it, otherwise every GPU nvidia-smi lists, otherwise ['0'].
Slot i runs on devices[i]; both CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID are set to that id.
NUM_GPUS, when set, caps the number of slots.
"""
import os
import subprocess


def visible_devices(environ=None):
    environ = os.environ if environ is None else environ
    listed = environ.get('CUDA_VISIBLE_DEVICES')
    if listed is not None and listed.strip():
        return [d.strip() for d in listed.split(',') if d.strip()]
    try:
        out = subprocess.run(['nvidia-smi', '--list-gpus'], capture_output=True, text=True, timeout=30)
        count = sum(1 for line in out.stdout.splitlines() if line.startswith('GPU '))
    except (OSError, subprocess.SubprocessError):
        count = 0
    return [str(i) for i in range(count)] or ['0']


def slots(environ=None):
    environ = os.environ if environ is None else environ
    devices = visible_devices(environ)
    cap = environ.get('NUM_GPUS')
    if cap:
        devices = devices[:max(1, int(cap))]
    return devices
