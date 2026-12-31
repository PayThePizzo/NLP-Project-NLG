"""I/O utilities for handling folders, files, and saving results."""

import os
import csv
import hashlib
import json
from typing import Callable
from pathlib import Path
from logger import get_logger

ROOT = Path(__file__).resolve().parent

logger = get_logger("io_utils")

# TODO: Add input and output types

def create_folder_if_not_exists(
    folder_path: str, name: str, warning_message: str = None
) -> None:
    """Create a directory at ``folder_path`` if it does not already exist.

    Checks for the directory's existence and, if absent, calls
    :func:`os.makedirs` with ``exist_ok=True``. All intermediate parent
    directories are created automatically. An optional warning is emitted
    after the directory is created, e.g. to note that a default config will
    be used.

    Args:
        folder_path (str): Absolute or relative path of the directory to create.
        name (str): Label used in log messages (e.g. ``"Config"``).
        warning_message (str | None): If provided, logged at WARNING level after
            the directory is successfully created. Skipped when the directory
            already exists. Defaults to ``None``.

    Returns:
        None

    Raises:
        Exception: Any exception raised by :func:`os.makedirs` is logged and
            re-raised so the caller can detect failed initialization.
    """
    logger.debug("🔍  Checking for %s folder at %s", name, folder_path)

    if not os.path.isdir(folder_path):
        try:
            # Attempt to create the folder and log the process
            logger.debug("⚙️  Attempting to create %s folder at %s", name, folder_path)
            os.makedirs(folder_path, exist_ok=True)
            logger.debug("🆗  %s folder created at %s", name, folder_path)

            # Log the warning message if provided
            if warning_message:
                logger.warning(warning_message)

        except Exception as e:
            # If folder creation fails, log the error and re-raise the exception
            message = f"❌  Failed to create {name} folder at {folder_path}: {e}"
            logger.error(message)
            raise
    else:
        logger.debug("✅  %s folder found at %s.", name, folder_path)

    pass


def create_file_if_not_exists(
    file_path: str,
    extension: str,
    name: str,
    warning_message: str = None,
    creation_func: Callable[[], None] = None,
    *args,
    **kwargs
) -> None:
    """Create a file at ``file_path`` if it does not already exist.

    Combines two checks: the file must both *exist on disk* and have the
    expected *extension*. If either check fails, ``creation_func`` is invoked
    (when provided) to write the file, and then the optional warning is emitted.
    When ``creation_func`` is ``None`` (e.g. for a video file the pipeline
    cannot auto-generate), only the warning is logged.

    Args:
        file_path (str): Absolute or relative path of the file to check or create.
        extension (str): Expected file extension including the leading dot
            (e.g. ``".yaml"``, ``".txt"``, ``".mp4"``). Used to confirm the
            path refers to the right file type.
        name (str): Human-readable label for log messages (e.g. ``"K.txt"``).
        warning_message (str | None): If provided, logged at WARNING level when
            the file is missing or has the wrong extension. Defaults to ``None``.
        creation_func (Callable | None): Callable invoked to write the file
            when it is missing or has the wrong extension. ``*args`` and
            ``**kwargs`` are forwarded to it. Defaults to ``None`` (no file
            is written, but the optional warning is still emitted).
        *args (Any): Positional arguments forwarded to ``creation_func``.
        **kwargs (Any): Keyword arguments forwarded to ``creation_func``.

    Returns:
        None

    Raises:
        Exception: Any exception raised by ``creation_func`` is logged and
            re-raised so the caller can detect failed initialization.
    """
    logger.debug("🔍  Checking for %s file at %s", name, file_path)

    if not os.path.isfile(file_path) or not file_path.endswith(extension):
        try:
            # If a creation function is provided, call it to create the file
            if creation_func:
                # Attempt to create the file and log the process
                logger.debug("⚙️  Attempting to create %s file at %s", name, file_path)

                creation_func(*args, **kwargs)

                logger.debug("🆗  %s file created at %s", name, file_path)

            # Log the warning message if provided
            if warning_message:
                logger.warning(warning_message)

        except Exception as e:
            # If file creation fails, log the error and re-raise the exception
            message = f"❌  Failed to create {name} file at {file_path}: {e}"
            logger.error(message)
            raise
    else:
        logger.debug("✅  %s file found at %s.", name, file_path)


def read_jsonl(path):
    """Read JSON records from a non-empty JSON Lines file.

    Blank lines are ignored. The resulting records are checked for unique
    ``"id"`` values before being returned.

    Args:
        path (str | os.PathLike): JSON Lines file to read.

    Returns:
        list[dict[str, Any]]: Decoded records in file order.

    Warns:
        Every record must have a unique, hashable ``"id"`` field.

    Raises:
        ValueError: If the file contains no records or duplicate IDs.
        json.JSONDecodeError: If a non-blank line is not valid JSON.
        KeyError: If a record does not contain ``"id"``.
        TypeError: If a decoded record is not a mapping, its ID is not
            hashable, or ``path`` is not a supported path value.
        OSError: If the file cannot be read.
    """
    file_path = os.fspath(path)
    rows = []
    logger.debug("Reading JSONL path=%s", file_path)

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    rows.append(json.loads(line))

    except (OSError, json.JSONDecodeError) as error:
        logger.error("❌ Failed to read JSONL file %s: %s", os.path.basename(file_path), error)
        raise

    if not rows or len({r["id"] for r in rows}) != len(rows):
        logger.error("❌ Invalid JSONL data in %s: empty or duplicate IDs", os.path.basename(file_path))
        raise ValueError("Expected nonempty data with unique IDs")

    logger.debug("📂 Read %d records from %s", len(rows), os.path.basename(file_path))
    return rows


def save_json(path, value):
    """Serialize a value as indented UTF-8 JSON and write it to a file.

    Serialization preserves non-ASCII characters, rejects NaN and infinity,
    and appends a newline to the JSON document.

    Args:
        path (str | os.PathLike): Destination file. Parent directories are
            not created automatically.
        value (Any): JSON-serializable value to write.

    Returns:
        None: The file is written in place.

    Warns:
        An existing destination file is overwritten.

    Raises:
        TypeError: If ``path`` is not a supported path value or ``value``
            contains a value that the JSON encoder cannot serialize.
        ValueError: If ``value`` contains NaN or infinity.
        OSError: If the destination cannot be written.
    """
    file_path = os.fspath(path)
    logger.debug("Writing JSON path=%s type=%s", file_path, type(value).__name__)
    json_text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    try:
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(json_text)

    except OSError as error:
        logger.error("❌ Failed to write JSON file %s: %s", os.path.basename(file_path), error)
        raise

    logger.debug("💾 Wrote JSON file %s", os.path.basename(file_path))


def write_csv(path, rows):
    """Write mapping rows to a UTF-8 CSV file.

    The keys in the first mapping define the CSV header and the field order.
    The file is opened with ``newline=""`` for correct CSV newline handling.

    Args:
        path (str | os.PathLike): Destination file. Parent directories are
            not created automatically.
        rows (list[dict[str, Any]]): Non-empty mappings to write. Each row
            should use the same fields as the first row.

    Returns:
        None: The CSV file is written in place.

    Warns:
        An existing destination file is overwritten. Rows with keys not
        present in the first row cause ``csv.DictWriter`` to raise
        ``ValueError``.

    Raises:
        IndexError: If ``rows`` is empty.
        TypeError: If ``path`` or ``rows`` has an incompatible type.
        ValueError: If a row contains fields not present in the first row.
        OSError: If the destination cannot be written.
    """
    file_path = os.fspath(path)
    logger.debug(
        "Writing CSV path=%s rows=%d columns=%s",
        file_path,
        len(rows),
        list(rows[0]) if rows else [],
    )

    try:
        with open(file_path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    except OSError as error:
        logger.error("❌ Failed to write CSV file %s: %s", os.path.basename(file_path), error)
        raise

    logger.debug("💾 Wrote CSV file %s with %d rows", os.path.basename(file_path), len(rows))


def file_hash(path):
    """Calculate the SHA-256 digest of a file's raw bytes.

    Args:
        path: File to hash.

    Returns:
        Lowercase, 64-character hexadecimal SHA-256 digest.

    Notes:
        The file contents are read into memory before hashing.

    Raises:
        TypeError: If ``path`` is not a supported path value.
        OSError: If the file cannot be read.
    """
    file_path = os.fspath(path)

    try:
        with open(file_path, "rb") as file:
            file_contents = file.read()
    except OSError as error:
        logger.error(
            "❌ Failed to read file for hashing %s: %s",
            os.path.basename(file_path),
            error,
        )
        raise

    digest = hashlib.sha256(file_contents).hexdigest()
    logger.debug("🔐 Hashed %s: %s", os.path.basename(file_path), digest)
    return digest