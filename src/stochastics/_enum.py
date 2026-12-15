"""A private enum metaclass for the package's value-lookup enums."""

from __future__ import annotations

import inspect
from enum import EnumType


class ValueEnumType(EnumType):
    """The ``Enum`` metaclass with an empty call signature.

    ``EnumType`` reports the signature ``(*values)`` for an enum with members, which the
    documentation tools then expect to see documented; members of these enums are only looked up
    by value (``Transform("normal_z")``), so the signature is reported empty instead.
    """

    @property
    def __signature__(cls) -> inspect.Signature:
        """Return an empty signature."""
        return inspect.Signature()
