"""Fixed B01 source-label order, independent of the attribute heads."""
from dataclasses import dataclass

CLASSES = ('tee', 'hoodie', 'sweater', 'cardigan')


@dataclass(frozen=True)
class CNNLabelSpec:
    leaves: tuple = CLASSES
    version: str = 'roadmap-v3-pilot-draft'

    def __post_init__(self):
        if self.leaves != CLASSES or self.version != 'roadmap-v3-pilot-draft':
            raise ValueError('B01 requires the fixed four-class order and version')

    def to_dict(self):
        return {'leaves': list(self.leaves), 'version': self.version}

    @property
    def num_classes(self):
        return len(self.leaves)

    def index(self, leaf):
        return self.leaves.index(leaf)

    def leaf(self, index):
        return self.leaves[index]

    @classmethod
    def from_dict(cls, value):
        if (not isinstance(value, dict) or set(value) != {'leaves', 'version'}
                or not isinstance(value['leaves'], (list, tuple))):
            raise ValueError('Invalid label schema')
        return cls(tuple(value['leaves']), value['version'])
