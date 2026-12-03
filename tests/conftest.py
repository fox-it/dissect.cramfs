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
def paddedcramfs() -> Iterator[BinaryIO]:
    # An image with 512 bytes of padding for boot code before the superblock, of a small tree owned by root:
    # ``small.txt`` (``hello\n``), ``multi.bin`` (100000 bytes of numbered 1 KiB chunks, see ``numbered_chunks`` in
    # test_cramfs.py), ``dir/sub/nested.txt`` (``nested\n``), ``link`` (a symlink to ``dir/sub/nested.txt``) and
    # ``dev/console`` (character device 5, 1). Created with:
    #   mkfs.cramfs -p <tree> <file>
    yield from open_file_gz("_data/paddedcramfs.img.gz")
