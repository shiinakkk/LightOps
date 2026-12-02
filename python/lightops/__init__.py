from lightops import ops
from lightops.common.arch import ArchInfo, get_arch_info
from lightops.common.workspace import Workspace
from lightops.dispatch.registry import list_kernels, register_kernel
from lightops.dispatch.router import dispatch, resolve_backend

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArchInfo",
    "Workspace",
    "dispatch",
    "get_arch_info",
    "list_kernels",
    "ops",
    "register_kernel",
    "resolve_backend",
]
