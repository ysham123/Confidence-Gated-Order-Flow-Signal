"""Shared frame parsing for both the live client and offline replay, so a
recorded run re-parses identically to how the live client saw it.

Book-channel numbers must survive parsing as exact decimal text (the CRC32
checksum hashes the literal digit string, so `0.1` != `"0.10000000"` even
though they're the same number as a float) -- `parse_float=Decimal` makes
json.loads call Decimal(raw_text) instead of float(raw_text).
"""

from __future__ import annotations

import json
from decimal import Decimal

_BOOK_DECODER = json.JSONDecoder(parse_float=Decimal)


def parse_frame(raw_text: str) -> dict:
    if '"channel":"book"' in raw_text.replace(" ", ""):
        return _BOOK_DECODER.decode(raw_text)
    return json.loads(raw_text)
