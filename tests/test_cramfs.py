from __future__ import annotations

from typing import BinaryIO

from dissect.cramfs.cramfs import CramFS, c_cramfs


def numbered_chunks(size: int) -> bytes:
    """Return the content of ``multi.bin``: 1 KiB chunks that each start with their number."""
    chunks = [
        (b"chunk %05d " % i).ljust(1023, b"abcdefghijklmnopqrstuvwxyz"[i % 26 : i % 26 + 1]) + b"\n"
        for i in range(size // 1024 + 1)
    ]
    return b"".join(chunks)[:size]


def test_cramfs(cramfs: BinaryIO) -> None:
    cramfs = CramFS(cramfs)
    assert cramfs.sb.magic == c_cramfs.CRAMFS_MAGIC
    assert cramfs.sb.size == 69632
    assert cramfs.sb.flags == 0x3
    assert cramfs.sb.signature == b"Compressed ROMFS"
    assert cramfs.root.is_dir()
    assert sorted(cramfs.root.listdir().keys()) == ["etc", "home", "usr", "var"]

    file = cramfs.get("/home/user/.bashrc")
    assert file.is_file()
    assert file.size == 10
    assert file.open().read() == b"PS1='UwU'\n"

    file2 = cramfs.get("/var/log/access.log")
    assert file2.is_file()
    assert file2.size == 5
    assert file2.open().read() == b"test\n"


def test_webcramfs(webcramfs: BinaryIO) -> None:
    cramfs = CramFS(webcramfs)
    assert cramfs.sb.magic == c_cramfs.CRAMFS_MAGIC
    assert cramfs.sb.size == 3088384
    assert cramfs.sb.flags == 0x3
    assert cramfs.sb.signature == b"Compressed ROMFS"
    assert sorted(cramfs.root.listdir().keys()) == [
        "bin",
        "boot",
        "dev",
        "etc",
        "home",
        "lib",
        "linuxrc",
        "mnt",
        "opt",
        "proc",
        "root",
        "sbin",
        "share",
        "slv",
        "sys",
        "tmp",
        "usr",
        "utils",
        "var",
    ]

    file = cramfs.get("/bin/busybox")
    assert file.is_file()
    assert file.size == 330256

    symlink = cramfs.get("/bin/macGuarder")
    assert symlink.is_symlink()
    assert symlink.link == "./dvrbox"

    fh = file.open()
    assert len(fh.read()) == file.size
    assert fh.tell() == file.size

    fh.seek(4165)
    assert fh.read(16) == b"\x00\x00\x00\xf0\x08\x00\x00\xb0\xb6\x00\x00\x00\x00\x00\x00\x12"
    assert fh.tell() == 4165 + 16

    fh.seek(0)
    assert fh.read(4) == b"\x7fELF"
    assert fh.tell() == 4


def test_holecramfs(holecramfs: BinaryIO) -> None:
    cramfs = CramFS(holecramfs)
    assert cramfs.sb.magic == c_cramfs.CRAMFS_MAGIC
    assert cramfs.sb.size == 4096
    assert cramfs.sb.flags == 0x103
    assert cramfs.sb.signature == b"Compressed ROMFS"
    assert sorted(cramfs.root.listdir().keys()) == [
        "dev",
        "empty.txt",
        "folder",
        "muchnull.txt",
        "somenull.txt",
        "test.txt",
    ]

    # test empty file
    empty_file = cramfs.get("empty.txt")
    assert empty_file.is_file()
    assert empty_file.size == 0
    assert empty_file.data_offset == 0
    assert empty_file.open().read() == b""

    # test complete sparse file
    hole_file = cramfs.get("muchnull.txt")
    assert hole_file.is_file()
    assert hole_file.size == 69420
    assert hole_file.data_offset == 292
    assert hole_file.open().read() == b"\x00" * 69420

    # test partial sparse file
    hole_file = cramfs.get("somenull.txt")
    assert hole_file.is_file()
    assert hole_file.size == 3308
    assert hole_file.data_offset == 360
    assert hole_file.open().read() == b"\x00" * 1234 + b"\x69" * 420 + b"\x00" * 1234 + b"\x69" * 420

    # test device files
    dev_file = cramfs.get("/dev/blocky")
    assert dev_file.is_block_device()
    assert dev_file.size == 0
    assert dev_file.major == 13
    assert dev_file.minor == 37
    assert dev_file.data_offset == 0

    dev_file = cramfs.get("/dev/chary")
    assert dev_file.is_character_device()
    assert dev_file.size == 0
    assert dev_file.major == 69
    assert dev_file.minor == 69
    assert dev_file.data_offset == 0


def test_blocksizecramfs(blocksizecramfs: BinaryIO) -> None:
    cramfs = CramFS(blocksizecramfs)
    assert sorted(cramfs.root.listdir().keys()) == ["dev", "dir", "link", "multi.bin", "small.txt"]

    file = cramfs.get("multi.bin")
    assert file.size == 100000
    assert file.open().read() == numbered_chunks(100000)
    assert len(file.blocks) == 7
    assert cramfs.block_size == 16384

    fh = file.open()
    fh.seek(16384 * 3 + 1000)
    assert fh.read(48) == numbered_chunks(100000)[16384 * 3 + 1000 : 16384 * 3 + 1048]

    assert cramfs.get("small.txt").open().read() == b"hello\n"
    assert cramfs.get("/dir/sub/nested.txt").open().read() == b"nested\n"
    assert cramfs.get("link").link == "dir/sub/nested.txt"


def test_block_size(cramfs: BinaryIO, webcramfs: BinaryIO, holecramfs: BinaryIO, blocksizecramfs: BinaryIO) -> None:
    assert CramFS(cramfs).block_size == 4096
    assert CramFS(webcramfs).block_size == 4096
    # Only holes and files smaller than a block, nothing to tell the block sizes apart
    assert CramFS(holecramfs).block_size == 4096

    # The block pointers are read correctly when they are the first thing that needs the block size
    cramfs = CramFS(blocksizecramfs)
    file = cramfs.get("multi.bin")
    assert len(file.blocks) == 7
    assert file.blocks[0][0] == file.data_offset + 7 * 4
    assert all(length > 0 for _, length in file.blocks)
    assert cramfs.block_size == 16384

    blocksizecramfs.seek(0)
    cramfs = CramFS(blocksizecramfs, block_size=16384)
    assert cramfs.block_size == 16384
    assert cramfs.get("multi.bin").open().read() == numbered_chunks(100000)
