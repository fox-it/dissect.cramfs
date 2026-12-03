from __future__ import annotations

import stat
import zlib
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, BinaryIO

from dissect.util.stream import AlignedStream, RangeStream

from dissect.cramfs.c_cramfs import c_cramfs
from dissect.cramfs.exception import (
    FileNotFoundError,
    NotADirectoryError,
    NotAFileError,
    NotASymlinkError,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


# mkcramfs writes blocks of the page size of the target system, which is not recorded in the image
BLOCK_SIZES = (4096, 8192, 16384, 32768, 65536)


class CramFS:
    """CramFS filesystem implementation.

    Args:
        fh: A file-like object of the volume containing the filesystem.
        block_size: The block size the image was created with. Detected from the file data if not given.
    """

    def __init__(self, fh: BinaryIO, block_size: int | None = None):
        fh.seek(0)
        self.fh = fh
        self._block_size = block_size
        self.sb = c_cramfs.cramfs_super_block(fh)

        if self.sb.magic != c_cramfs.CRAMFS_MAGIC:
            raise ValueError("Invalid CramFS filesystem")

        self.root = self.inode((self.sb.root.offset << 2) - 12)

        self._read_block = lru_cache(1024)(self._read_block)

    @cached_property
    def block_size(self) -> int:
        """Return the block size of the file data."""
        return self._block_size or self._detect_block_size()

    def _detect_block_size(self) -> int:
        """Detect the block size from the first files that are larger than a block.

        The number of block pointers of a file depends on the block size, and the first data block directly follows
        them. Only the right block size puts the start of the first block on a zlib stream that decompresses to
        exactly one block. Falls back to the smallest candidate if no file tells the candidates apart.
        """
        candidates = list(BLOCK_SIZES)

        dirs = [self.root]
        seen = {self.root.data_offset}
        while dirs and len(candidates) > 1:
            for entry in dirs.pop(0).listdir().values():
                if entry.is_dir():
                    # A damaged image could link a directory back to one of its parents
                    if entry.data_offset not in seen:
                        seen.add(entry.data_offset)
                        dirs.append(entry)
                elif entry.is_file() and entry.size > candidates[0]:
                    if matching := [size for size in candidates if self._is_block_size(entry, size)]:
                        candidates = matching

                    if len(candidates) == 1:
                        break

        return candidates[0]

    def _is_block_size(self, inode: INode, block_size: int) -> bool:
        """Return whether the first stored data block of ``inode`` is a complete block when using ``block_size``."""
        num_blocks = (inode.size + block_size - 1) // block_size
        prev = inode.data_offset + num_blocks * 4

        try:
            self.fh.seek(inode.data_offset)
            pointers = c_cramfs.uint32[num_blocks](self.fh)
        except EOFError:
            return False

        for idx, offset in enumerate(pointers):
            if (
                offset & (c_cramfs.CRAMFS_FLAG_UNCOMPRESSED_BLOCK | c_cramfs.CRAMFS_FLAG_DIRECT_POINTER)
                or offset < prev
            ):
                return False

            if offset == prev:
                # A hole, look at the next block
                continue

            self.fh.seek(prev)
            obj = zlib.decompressobj()
            try:
                data = obj.decompress(self.fh.read(offset - prev))
            except zlib.error:
                return False

            return obj.eof and not obj.unused_data and len(data) == min(block_size, inode.size - idx * block_size)

        return False

    def inode(self, offset: int) -> INode:
        return INode(self, offset)

    def get(self, path: str | int, node: INode | None = None) -> INode:
        """Return an inode for the given path or offset.

        Args:
            path: The path or offset of the inode.
            node: An optional inode object to relatively resolve the path from.
        """
        if isinstance(path, int):
            return self.inode(path)

        node = node or self.root
        for p in path.split("/"):
            if not p:  # Ignore empty path components due to leading or trailing or forward slashes
                continue

            for entry in node.iterdir():
                if entry.name == p:
                    node = entry
                    break
            else:
                raise FileNotFoundError(f"File not found: {path}")

        return node

    def _read_block(self, offset: int, size: int) -> bytes:
        """Read a block of data from the filesystem.

        Args:
            offset: The offset of the block.
            size: The size of the block to read.
        """
        if size == 0:
            # Sparse block aka hole
            return b"\x00" * self.block_size

        uncompressed = offset & c_cramfs.CRAMFS_FLAG_UNCOMPRESSED_BLOCK
        direct = offset & c_cramfs.CRAMFS_FLAG_DIRECT_POINTER

        if direct:
            raise NotImplementedError("Direct pointers are not supported yet")

        offset &= ~(c_cramfs.CRAMFS_FLAG_UNCOMPRESSED_BLOCK | c_cramfs.CRAMFS_FLAG_DIRECT_POINTER)

        self.fh.seek(offset)
        return self.fh.read(size) if uncompressed else zlib.decompress(self.fh.read(size))


class INode:
    def __init__(self, fs: CramFS, offset: int):
        self.fs = fs
        self.offset = offset

    def __repr__(self) -> str:
        return f"<INode {self.name!r} ({self.offset})>"

    @cached_property
    def inode(self) -> c_cramfs.cramfs_inode:
        """Return the inode header."""
        self.fs.fh.seek(self.offset)
        return c_cramfs.cramfs_inode(self.fs.fh)

    @property
    def mode(self) -> int:
        """Return the file mode."""
        return self.inode.mode

    @property
    def uid(self) -> int:
        """Return the user ID."""
        return self.inode.uid

    @property
    def major(self) -> int:
        """Return the major device ID for block and character devices."""
        if not self.is_device():
            raise NotAFileError(f"{self!r} is not character- or block device")
        return (self.inode.size >> 8) & 0xFF

    @property
    def minor(self) -> int:
        """Return the minor device ID for block and character devices."""
        if not self.is_device():
            raise NotAFileError(f"{self!r} is not character- or block device")
        return self.inode.size & 0xFF

    @property
    def size(self) -> int:
        """Return the file size."""
        if self.is_device():
            return 0
        return self.inode.size

    @property
    def gid(self) -> int:
        """Return the group ID."""
        return self.inode.gid

    @property
    def data_offset(self) -> int:
        """Offset to the start of the data block or ``INode``.

        - For files: this is the offset to the first data block.
        - For directories: this is the offset to the first ``INode``.
        - For symlinks: this is the offset the data block holding the target name.
        """
        return self.inode.offset << 2

    @property
    def name(self) -> str:
        """Return the name of this inode."""
        return self.inode.name.decode().strip("\x00")

    @cached_property
    def link(self) -> str:
        """Return the symlink target."""
        if not self.is_symlink():
            raise NotASymlinkError(f"{self!r} is not a symlink")
        return self.open().read().decode().strip("\x00")

    @cached_property
    def blocks(self) -> list[tuple[int, int]]:
        """Return a list containing pairs of starting offsets and byte lengths for each block of this inode."""
        result = []

        # Determine the block size first, detecting it reads from the file handle
        num_blocks = ((self.size + self.fs.block_size) - 1) // self.fs.block_size
        self.fs.fh.seek(self.data_offset)
        prev = self.data_offset + num_blocks * 4
        for offset in c_cramfs.uint32[num_blocks](self.fs.fh):
            result.append((prev, offset - prev))
            prev = offset

        return result

    def is_dir(self) -> bool:
        """Return whether this inode is a directory."""
        return stat.S_ISDIR(self.mode)

    def is_file(self) -> bool:
        """Return whether this inode is a file."""
        return stat.S_ISREG(self.mode)

    def is_symlink(self) -> bool:
        """Return whether this inode is a symlink."""
        return stat.S_ISLNK(self.mode)

    def is_block_device(self) -> bool:
        """Return whether this inode is a block device."""
        return stat.S_ISBLK(self.mode)

    def is_character_device(self) -> bool:
        """Return whether this inode is a character device."""
        return stat.S_ISCHR(self.mode)

    def is_device(self) -> bool:
        """Return whether this inode is a device file."""
        return self.is_block_device() or self.is_character_device()

    def is_fifo(self) -> bool:
        """Return whether this inode is a FIFO (named pipe)."""
        return stat.S_ISFIFO(self.mode)

    def is_socket(self) -> bool:
        """Return whether this inode is a socket."""
        return stat.S_ISSOCK(self.mode)

    def is_ipc(self) -> bool:
        """Return whether this inode is an IPC object (FIFO or socket)."""
        return self.is_fifo() or self.is_socket()

    def listdir(self) -> dict[str, INode]:
        """Return a directory listing."""
        return {inode.name: inode for inode in self.iterdir()}

    dirlist = listdir

    def iterdir(self) -> Iterator[INode]:
        """Iterate directory contents."""
        if not self.is_dir():
            raise NotADirectoryError(f"{self!r} is not a directory")

        self.fs.fh.seek(self.data_offset)
        while (offset := self.fs.fh.tell()) != self.data_offset + self.size:
            yield self.fs.inode(offset)

    def open(self) -> BlockStream | RangeStream:
        """Return a file-like object for reading."""
        if self.is_dir():
            return RangeStream(self.fs.fh, self.data_offset, self.size)
        return BlockStream(self)


class BlockStream(AlignedStream):
    def __init__(self, inode: INode):
        super().__init__(inode.size, inode.fs.block_size)
        self.inode = inode
        self.blocks = self.inode.blocks
        self.num_blocks = len(self.blocks)

    def _read(self, offset: int, length: int) -> bytes:
        result = []
        block_idx = offset // self.inode.fs.block_size

        while length > 0 and block_idx < self.num_blocks:
            start, read_len = self.blocks[block_idx]
            result.append(self.inode.fs._read_block(start, read_len))

            length -= self.inode.fs.block_size
            block_idx += 1

        return b"".join(result)
