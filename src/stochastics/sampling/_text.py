"""The .NET texts the samplers hash or write: ``XElement`` text and ``BinaryWriter`` strings.

The sampler identities hash a ``BinaryWriter`` stream holding the parent definition's ``XElement``
text, and the SST products write the formatted ``XElement.ToString()`` text of the parent and of the
magnitude stratification. These helpers reproduce those texts byte for byte (numbers
are ``stochastics._dotnet.format_double``, ``SerializationUtilities.FormatDouble``): the XML
writer's attribute escaping, the formatted form (two-space indent, CRLF line breaks: the Windows
``Environment.NewLine``, kept on every platform so the products are platform-independent) and the
unformatted ``SaveOptions.DisableFormatting`` form, and ``BinaryWriter.Write(string)`` (a
7-bit encoded UTF-8 byte count, then the bytes).
"""

from __future__ import annotations

import struct
from collections.abc import Sequence


NEW_LINE = "\r\n"
"""The line break of the formatted ``XElement`` text (the Windows ``Environment.NewLine``)."""

def escape_attribute(text: str) -> str:
    """Escape attribute text as the .NET XML writer does."""
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
            .replace("\r", "&#xD;").replace("\n", "&#xA;").replace("\t", "&#x9;"))


class Element:
    """An attribute-only XML element tree (no text content), rendered as ``XElement`` text."""

    __slots__ = ("attributes", "children", "name")

    def __init__(self, name: str, attributes: Sequence[tuple[str, str]], children: Sequence[Element] = ()) -> None:
        self.name = name
        self.attributes = tuple(attributes)
        self.children = tuple(children)

    def _open(self) -> str:
        """Return the start tag body (name and escaped attributes)."""
        parts = [self.name] + [f'{key}="{escape_attribute(value)}"' for key, value in self.attributes]
        return "<" + " ".join(parts)

    def _lines(self, depth: int) -> list[str]:
        """Return the formatted lines at an indent depth."""
        indent = "  " * depth
        if not self.children:
            return [indent + self._open() + " />"]
        lines = [indent + self._open() + ">"]
        for child in self.children:
            lines.extend(child._lines(depth + 1))
        lines.append(f"{indent}</{self.name}>")
        return lines

    def text(self, formatted: bool = True) -> str:
        """Return ``ToString()`` (formatted) or ``ToString(SaveOptions.DisableFormatting)``."""
        if formatted:
            return NEW_LINE.join(self._lines(0))
        if not self.children:
            return self._open() + " />"
        return self._open() + ">" + "".join(child.text(False) for child in self.children) + f"</{self.name}>"


def dotnet_string(text: str) -> bytes:
    """Return ``BinaryWriter.Write(string)``: the 7-bit encoded UTF-8 byte count, then the bytes."""
    payload = text.encode("utf-8")
    count = len(payload)
    prefix = bytearray()
    while count >= 0x80:
        prefix.append((count & 0x7F) | 0x80)
        count >>= 7
    prefix.append(count)
    return bytes(prefix) + payload


def dotnet_double(value: float) -> bytes:
    """Return ``BinaryWriter.Write(double)``: eight little-endian bytes."""
    return struct.pack("<d", value)


def dotnet_int32(value: int) -> bytes:
    """Return ``BinaryWriter.Write(int)``: four little-endian bytes."""
    return struct.pack("<i", value)
