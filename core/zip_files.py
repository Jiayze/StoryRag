from __future__ import annotations

import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

_MAX_ENTRIES = 100_000
_MAX_TOTAL_BYTES = 64 << 30
_MAX_COMPRESSION_RATIO = 1_000
_CHECK_RATIO_ABOVE = 64 << 20
_READ_SIZE = 1 << 20
_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789¹²³"
}


def package_path_parts(name: str) -> tuple[str, ...]:
    """Validate a portable package path before passing it to the host filesystem."""
    parts = tuple(name.split("/"))
    if any(
        not part
        or part in {".", ".."}
        or part.endswith((".", " "))
        or any(ord(char) < 32 or char in '\\:<>"|?*' for char in part)
        or part.partition(".")[0].rstrip().upper() in _WINDOWS_DEVICES
        for part in parts
    ):
        raise ValueError(f"Invalid package path: {name!r}.")
    return parts


def check_zip_member(member: ZipInfo) -> tuple[str, ...]:
    name = member.orig_filename
    parts = package_path_parts(name[:-1] if member.is_dir() and name.endswith("/") else name)
    mode = stat.S_IFMT(member.external_attr >> 16)
    if mode not in {0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG}:
        raise ValueError(f"Unsupported zip entry type: {name!r}.")
    if member.is_dir() and member.file_size:
        raise ValueError(f"Zip directory contains data: {name!r}.")
    if member.file_size >= _CHECK_RATIO_ABOVE and member.file_size > _MAX_COMPRESSION_RATIO * member.compress_size:
        raise ValueError(f"Zip entry exceeds the compression ratio limit: {name!r}.")
    return parts


def safe_extract_zip(archive: ZipFile, target_dir: Path, *, max_total_bytes: int = _MAX_TOTAL_BYTES) -> None:
    """Preflight all entries, then expand the archive into a fresh staging directory."""
    members = archive.infolist()
    if len(members) > _MAX_ENTRIES:
        raise ValueError("Zip file exceeds the entry count limit.")
    if sum(member.file_size for member in members) > max_total_bytes:
        raise ValueError("Zip file exceeds the uncompressed size limit.")

    root = target_dir.resolve()
    targets: dict[Path, ZipInfo] = {}
    for member in members:
        target = root.joinpath(*check_zip_member(member)).resolve()
        if not target.is_relative_to(root) or target in targets:
            raise ValueError(f"Unsafe or duplicate zip entry: {member.orig_filename!r}.")
        targets[target] = member

    total_written = 0
    for target, member in targets.items():
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, target.open("xb") as destination:
            while block := source.read(_READ_SIZE):
                total_written += len(block)
                if total_written > max_total_bytes:
                    raise ValueError("Zip file exceeds the uncompressed size limit.")
                destination.write(block)
