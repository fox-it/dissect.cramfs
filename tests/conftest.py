from __future__ import annotations

from gzip import GzipFile
from pathlib import Path
from typing import IO, TYPE_CHECKING, BinaryIO

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


def absolute_path(filename: str) -> Path:
    return Path(__file__).parent / filename


def open_file_gz(name: str, mode: str = "rb") -> Iterator[IO]:
    with GzipFile(absolute_path(name), mode) as fh:
        yield fh


@pytest.fixture
def cramfs() -> Iterator[BinaryIO]:
    yield from open_file_gz("_data/cramfs.img.gz")


@pytest.fixture
def webcramfs() -> Iterator[BinaryIO]:
    yield from open_file_gz("_data/webcramfs.img.gz")


@pytest.fixture
def holecramfs() -> Iterator[BinaryIO]:
    yield from open_file_gz("_data/holecramfs.img.gz")


@pytest.fixture
def latin1cramfs() -> Iterator[BinaryIO]:
    # An image with a file name and a symlink target that are not valid UTF-8: ``caf\xe9.txt`` (``latin-1\n``),
    # ``utf8_caf\xc3\xa9.txt`` (``utf-8\n``) and ``link`` pointing to ``caf\xe9.txt``, all as raw bytes. Created with:
    #   mkfs.cramfs <tree> <file>
    yield from open_file_gz("_data/latin1cramfs.img.gz")
