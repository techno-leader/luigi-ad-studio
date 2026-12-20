"""Built-in capabilities. Importing this package registers them."""
from . import cleanplate, detect, matte, probe  # noqa: F401

# isort: split
# P1, ingest and analysis
from . import analyse, beats, faces, flow, ingest, saliency, shots, tags, transcript  # noqa: F401

# isort: split
# P3, track, depth and composite
from . import composite, depth, lift, track  # noqa: F401

# isort: split
# P4, colour and time
from . import colour, retime  # noqa: F401

# isort: split
# P5, type, sound and deliver
from . import deliver, sound, typeset  # noqa: F401

# isort: split
# P8.1, motion foundation
from . import cutplan, motion, transition  # noqa: F401

# isort: split
# P8.2, transitions
from . import split  # noqa: F401

# isort: split
# P8.3, type motion
from . import typemotion  # noqa: F401

# isort: split
# P8.4, product and camera
from . import camera, compare, product, sting  # noqa: F401
