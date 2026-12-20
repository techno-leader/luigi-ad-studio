"""The editing engine: capabilities a professional editor and compositor uses, behind one contract.

    from luigi.edit import run
    r = run("probe", {"src": "take.mov"})

See contract.py for what every call guarantees, backends.py for where it runs, licences.py for what client work may
use, and golden.py for the fixed clips every capability is tested on.
"""
from .contract import Capability, CapabilityError, Output, Result, run
from .licences import LicenceBlocked

__all__ = ["Capability", "CapabilityError", "LicenceBlocked", "Output", "Result", "run"]
