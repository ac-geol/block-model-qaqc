"""Reading Datamine ``.dm`` block models directly (no Datamine licence or CSV export needed).

Layout of a ``.dm`` file (checked against a real extended precision model and its CSV export,
and a small single precision file; see DECISIONS.md 70):

- The file is made of pages of 512 "words". A word is 8 bytes in extended precision files
  (the normal kind today) and 4 bytes in the older single precision files. Only the first 508
  words of a page hold data.
- Page 1 describes the file: words 4-19 are a description, word 24 is 456789 in extended
  precision files, word 25 is the number of fields, word 26 the number of pages and word 27 the
  number of rows on the last page. From word 28 there are 7 words per field: name (2 words),
  type (``N`` number or ``A`` text), position in the row, part number, unit and default.
- Position 0 means the value is the same for the whole model and is stored only once, as the
  default. Datamine does this for the model origin, block counts and often the block size.
- Text is stored 4 characters to a word. Longer text takes several fields with the same name
  and part numbers 1, 2, 3... In extended precision files the last 4 bytes of each word are
  blank.
- Leapfrog writes field names of up to 24 characters: the type word is marked ``LONG`` and the
  rest of the name is in the blank halves of the name words, then in the unit word.
- A missing number is -1e30.

A file that does not fit this description stops with a message; nothing is guessed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa

PAGE_WORDS = 512
DATA_WORDS = 508  # words of each page that hold rows
FIELD_START = 28  # first word of the field list
FIELD_WORDS = 7  # words that describe one field
MAX_FIELDS = (DATA_WORDS - FIELD_START) // FIELD_WORDS  # that fit on the first page
EXTENDED_MARK = 456789.0
MISSING = 9.9e29  # a number this large, positive or negative, means "no value"
PAGES_PER_BATCH = 2048

_CSV_HINT = "Export the model to CSV from Datamine and use the CSV file instead."


class DatamineError(ValueError):
    """Raised when a Datamine file cannot be read."""


@dataclass
class DmColumn:
    """One column. Text longer than 4 characters is made of several parts."""

    name: str
    is_text: bool
    positions: list[int] = field(default_factory=list)  # word in the row, from 1; 0 = constant
    defaults: list[bytes] = field(default_factory=list)  # raw default of each part


@dataclass
class DmInfo:
    """What the first page of the file says."""

    path: Path
    word: np.dtype  # how one number is stored
    description: str
    columns: list[DmColumn]
    row_words: int  # words stored per row
    pages: int
    rows_last_page: int

    @property
    def extended(self) -> bool:
        return self.word.itemsize == 8

    @property
    def page_bytes(self) -> int:
        return PAGE_WORDS * self.word.itemsize

    @property
    def rows_per_page(self) -> int:
        return DATA_WORDS // self.row_words

    @property
    def rows(self) -> int:
        return (self.pages - 2) * self.rows_per_page + self.rows_last_page


def is_datamine(path: str | Path) -> bool:
    """True for a Datamine file, going by the file name ending."""
    return Path(path).suffix.lower() in (".dm", ".dmx")


def _text(raw: bytes) -> str:
    return raw.replace(b"\0", b" ").decode("cp1252", "replace").strip()


def _word_type(page: bytes) -> np.dtype | None:
    """Work out precision and byte order from the first page. None = not a Datamine file."""
    if len(page) >= PAGE_WORDS * 8:
        for code in ("<f8", ">f8"):
            if np.frombuffer(page, code, 1, 24 * 8)[0] == EXTENDED_MARK:
                return np.dtype(code)
    if len(page) >= PAGE_WORDS * 4:
        for code in ("<f4", ">f4"):
            counts = np.frombuffer(page, code, 3, 25 * 4)
            whole = np.isfinite(counts).all() and (counts == np.floor(counts)).all()
            if whole and 1 <= counts[0] <= 256 and counts[1] >= 1 and 0 <= counts[2] <= DATA_WORDS:
                first_type = page[(FIELD_START + 2) * 4 : (FIELD_START + 2) * 4 + 1]
                if first_type in (b"A", b"N"):
                    return np.dtype(code)
    return None


def read_info(path: str | Path) -> DmInfo:
    """Read the first page: columns, constants and number of rows."""
    path = Path(path)
    if path.suffix.lower() == ".dmx":
        raise DatamineError(
            f"{path.name} is in Datamine's newer .dmx format, which this tool cannot read. Save "
            "it as a .dm file, or export it to CSV, and use that file instead."
        )
    try:
        with open(path, "rb") as fh:
            page = fh.read(PAGE_WORDS * 8)
    except PermissionError:
        raise DatamineError(
            f"Cannot open {path}. If the file is open in Datamine or another program, close it "
            "and try again."
        ) from None
    word = _word_type(page)
    if word is None:
        raise DatamineError(f"{path.name} does not look like a Datamine .dm file. {_CSV_HINT}")
    size = word.itemsize
    numbers = np.frombuffer(page, word, PAGE_WORDS)
    if not np.isfinite(numbers[25:28]).all():
        raise DatamineError(f"The start of {path.name} is damaged. {_CSV_HINT}")
    n_fields, pages, rows_last = (int(v) for v in numbers[25:28])

    def raw(index: int) -> bytes:
        return page[index * size : (index + 1) * size]

    if n_fields > MAX_FIELDS:
        raise DatamineError(
            f"{path.name} has {n_fields} fields (a text column can use several). Files with more "
            f"than {MAX_FIELDS} cannot be read directly yet. {_CSV_HINT}"
        )
    columns: list[DmColumn] = []
    for n in range(n_fields):
        w = FIELD_START + n * FIELD_WORDS
        name = raw(w)[:4] + raw(w + 1)[:4]
        kind = raw(w + 2)
        if size == 8 and kind[4:] == b"LONG":
            name += raw(w)[4:] + raw(w + 1)[4:] + raw(w + 5)
        if kind[:1] not in (b"A", b"N"):
            raise DatamineError(f"The field list of {path.name} could not be read. {_CSV_HINT}")
        position, part = numbers[w + 3], numbers[w + 4]
        is_text, label = kind[:1] == b"A", _text(name)
        if not (0 <= position <= DATA_WORDS):
            raise DatamineError(f"The field list of {path.name} could not be read. {_CSV_HINT}")
        if part > 1:
            last = columns[-1] if columns else None
            if last is None or last.name != label or not is_text or part != len(last.positions) + 1:
                raise DatamineError(
                    f"The parts of the text column '{label}' in {path.name} are not in order. "
                    f"{_CSV_HINT}"
                )
        else:
            columns.append(DmColumn(label, is_text))
        columns[-1].positions.append(int(position))
        columns[-1].defaults.append(raw(w + 6))

    stored = sorted(p for c in columns for p in c.positions if p > 0)
    if pages < 2 or not stored or (pages == 2 and rows_last == 0):
        raise DatamineError(f"{path.name} has no blocks in it.")
    if stored != list(range(1, len(stored) + 1)):
        raise DatamineError(f"The field list of {path.name} could not be read. {_CSV_HINT}")
    info = DmInfo(path, word, _text(_join_text(page, 4, 16, size)), columns, len(stored), pages,
                  rows_last)  # fmt: skip
    if not 0 <= rows_last <= info.rows_per_page:
        raise DatamineError(f"The row count of {path.name} could not be read. {_CSV_HINT}")
    needed = (pages - 1) * info.page_bytes + rows_last * info.row_words * size
    if path.stat().st_size < needed:
        raise DatamineError(
            f"{path.name} is incomplete: it is shorter than its first page says. Copy or save the "
            "file again."
        )
    return info


def _join_text(page: bytes, start: int, words: int, size: int) -> bytes:
    return b"".join(page[(start + i) * size : (start + i) * size + 4] for i in range(words))


def _number_text(values: np.ndarray) -> pa.Array:
    """Numbers as text that reads back to exactly the same number; missing = empty."""
    values = values.astype(values.dtype.newbyteorder("="))
    with np.errstate(invalid="ignore"):
        missing = ~(np.abs(values) < MISSING)
    return pa.array(values, mask=missing).cast(pa.string())


def _text_part(info: DmInfo, column: DmColumn, words: np.ndarray) -> np.ndarray:
    """The 4 characters of each word, as an (n, 4) table of bytes."""
    size = info.word.itemsize
    parts = np.ascontiguousarray(words).view(np.uint8).reshape(-1, size)
    if size == 8 and not np.isin(parts[:, 4:], (0, 32)).all():
        raise DatamineError(
            f"The text column '{column.name}' in {info.path.name} is stored in a way this tool "
            f"does not know. {_CSV_HINT}"
        )
    return parts[:, :4]


def _column_values(info: DmInfo, column: DmColumn, rows: np.ndarray) -> pa.Array:
    def words(part: int) -> np.ndarray:
        position = column.positions[part]
        if position:
            return rows[:, position - 1]
        return np.repeat(np.frombuffer(column.defaults[part], info.word), len(rows))

    if not column.is_text:
        return _number_text(words(0))
    parts = [_text_part(info, column, words(i)) for i in range(len(column.positions))]
    chars = np.ascontiguousarray(np.hstack(parts))
    chars = np.where(chars == 0, 32, chars).astype(np.uint8)
    return pa.array(chars.view(f"S{chars.shape[1]}").ravel(), type=pa.binary())


def read_batches(info: DmInfo, pages_per_batch: int = PAGES_PER_BATCH) -> Iterator[list[pa.Array]]:
    """The rows in pieces: one array per column, in file order.

    Numbers come as text and text as raw bytes, as they do from a CSV, so both kinds of file
    go through the same cleaning and counting.
    """
    used_words = info.rows_per_page * info.row_words
    left = info.rows
    with open(info.path, "rb") as fh:
        fh.seek(info.page_bytes)
        while left > 0:
            data = fh.read(pages_per_batch * info.page_bytes)
            if len(data) % info.page_bytes:  # the last page may be cut short after its rows
                data += bytes(info.page_bytes - len(data) % info.page_bytes)
            if not data:
                raise DatamineError(f"{info.path.name} ended before all its rows were read.")
            table = np.frombuffer(data, info.word).reshape(-1, PAGE_WORDS)[:, :used_words]
            rows = table.reshape(-1, info.row_words)[:left]
            left -= len(rows)
            yield [_column_values(info, c, rows) for c in info.columns]


def rotation_angle(info: DmInfo) -> float:
    """First rotation angle that is not 0 (ANGLE1, ANGLE2, ANGLE3), or 0 for a normal model."""
    angles = [c for c in info.columns if not c.is_text and c.name.upper() in _ANGLES]
    if not angles:
        return 0.0
    with open(info.path, "rb") as fh:
        fh.seek(info.page_bytes)
        data = fh.read(info.row_words * info.word.itemsize)
    first_row = np.frombuffer(data, info.word)
    for c in angles:
        position = c.positions[0]
        value = first_row[position - 1] if position else np.frombuffer(c.defaults[0], info.word)[0]
        if abs(value) < MISSING and value != 0:
            return float(value)
    return 0.0


_ANGLES = ("ANGLE1", "ANGLE2", "ANGLE3")
