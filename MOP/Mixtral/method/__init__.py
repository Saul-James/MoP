# method/__init__.py

from . import MoP as MoP_module
from . import GVP as GVP_module
from . import Enumeration as Enumeration_module

METHODS = {
    'Enumeration': Enumeration_module.layerwise_pruning,
    'GVP': GVP_module.GVP,
    'MoP': MoP_module.MoP,
}