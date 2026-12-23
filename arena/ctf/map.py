"""Maps for capture the flag."""

from .. import map
from . import native


class Map(map.Map):
    __doc__ = map.Map.__doc__

    def __init__(self, name: str):
        super().__init__(name, native.library(), native.data_dir())
