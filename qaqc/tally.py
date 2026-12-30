"""Running totals for one column of the file, collected while the file is read in pieces.

Every column gets a tally, including columns no check uses. The column summary
(``qaqc/modules/columns.py``) turns the tallies into the tables people see.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

# A column with more different values than this keeps no list of its values (grades, IDs).
VALUE_LIMIT = 10_000


def _add_counts(counter: Counter[str] | None, text: pa.Array) -> Counter[str] | None:
    """Add the values in ``text`` to ``counter``; None once there are too many to keep."""
    if counter is None or len(text) == 0:
        return counter
    found = pc.value_counts(text)
    if len(found) > VALUE_LIMIT:
        return None
    values, counts = found.field("values").to_pylist(), found.field("counts").to_pylist()
    counter.update(dict(zip(values, counts, strict=True)))
    return None if len(counter) > VALUE_LIMIT else counter


class ColumnTally:
    """Counts, range and different values of one column."""

    def __init__(self) -> None:
        self.rows = 0
        self.filled = 0  # cells that are not empty
        self.text_placeholders = 0  # e.g. "Outside"
        self.number_placeholders = 0  # e.g. -99
        self.numbers = 0  # numbers that are not placeholders
        self.not_numbers = 0  # other text
        self.min: float | None = None
        self.max: float | None = None
        self.values: Counter[str] | None = Counter()  # as written, without text placeholders
        self.text_values: Counter[str] | None = Counter()  # only the text that is not a number

    def add(
        self,
        text: pa.Array,
        filled: pa.Array,
        text_placeholder: pa.Array,
        not_number: pa.Array,
        numbers: np.ndarray,
        n_number_placeholders: int,
    ) -> None:
        """Add one piece of the column. ``numbers`` has NaN for everything not usable."""

        def count(mask: pa.Array) -> int:
            return pc.sum(mask).as_py() or 0

        self.rows += len(text)
        self.filled += count(filled)
        self.text_placeholders += count(pc.and_(filled, text_placeholder))
        self.number_placeholders += n_number_placeholders
        n_text = count(not_number)
        self.not_numbers += n_text
        good = numbers[~np.isnan(numbers)]
        if good.size:
            self.numbers += int(good.size)
            lo, hi = float(good.min()), float(good.max())
            self.min = lo if self.min is None else min(self.min, lo)
            self.max = hi if self.max is None else max(self.max, hi)
        if self.values is not None:
            keep = pc.and_(filled, pc.invert(text_placeholder))
            self.values = _add_counts(self.values, pc.filter(text, keep))
        if n_text:
            self.text_values = _add_counts(self.text_values, pc.filter(text, not_number))

    def to_dict(self) -> dict[str, Any]:
        """Plain values, saved with the cached copy of the model."""
        out = dict(self.__dict__)
        for key in ("values", "text_values"):
            out[key] = None if out[key] is None else dict(out[key])
        return out
