"""Auto-import all native backends to populate the kernel registry."""

from lightops.backends import cuda, reference, tilelang, triton  # noqa: F401
