from __future__ import annotations

import ctypes
import os
import re
import subprocess
import tempfile
import threading
from collections import Counter
from collections.abc import Iterable
from ctypes import wintypes
from io import StringIO
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from bio_toolkit.config import (
    DEFAULT_MAFFT_MAX_OUTPUT_BYTES,
    DEFAULT_MAFFT_TIMEOUT,
)
from bio_toolkit.sequence_analyzer import VALID_DNA_SYMBOLS


class _JobBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JobIoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimitInformation),
        ("IoInfo", _JobIoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _windows_dll(name: str, *, use_last_error: bool = False) -> ctypes.CDLL:
    """Load a Windows DLL without requiring Windows-only ctypes stubs."""
    return getattr(ctypes, "WinDLL")(name, use_last_error=use_last_error)


def _windows_error() -> OSError:
    """Create an OSError from the current Windows API error."""
    get_last_error = getattr(ctypes, "get_last_error", None)

    if get_last_error is None:
        return OSError("Windows API call failed; last-error code unavailable.")

    error_code = get_last_error()
    error_factory = getattr(ctypes, "WinError", None)

    if error_factory is not None:
        return error_factory(error_code)

    return OSError(error_code, os.strerror(error_code))


class _WindowsJobObject:
    """Own a Windows job object used to contain MAFFT processes."""

    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _CREATE_SUSPENDED = 0x00000004

    def __init__(self) -> None:
        self._kernel32 = _windows_dll("kernel32", use_last_error=True)
        self._ntdll = _windows_dll("ntdll")
        self._job = None

        kernel32 = self._kernel32
        kernel32.CreateJobObjectW.argtypes = [
            wintypes.LPVOID,
            wintypes.LPCWSTR,
        ]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.INT,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        self._job = kernel32.CreateJobObjectW(None, None)

        if not self._job:
            raise _windows_error()

        information = _JobExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = (
            self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )

        configured = kernel32.SetInformationJobObject(
            self._job,
            self._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
        )

        if not configured:
            error = _windows_error()
            self.close()
            raise error

    @staticmethod
    def creation_flags() -> int:
        """Start the process suspended until it belongs to the job."""
        return _WindowsJobObject._CREATE_SUSPENDED

    def assign_and_resume(self, process_id: int) -> None:
        """Assign a suspended process to the job, then resume it."""
        kernel32 = self._kernel32
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.TerminateProcess.argtypes = [
            wintypes.HANDLE,
            wintypes.UINT,
        ]
        kernel32.TerminateProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        # PROCESS_TERMINATE | PROCESS_SET_QUOTA |
        # PROCESS_SUSPEND_RESUME | PROCESS_QUERY_LIMITED_INFORMATION
        access = 0x0001 | 0x0100 | 0x0800 | 0x1000
        process_handle = kernel32.OpenProcess(access, False, process_id)

        if not process_handle:
            raise _windows_error()

        try:
            assigned = kernel32.AssignProcessToJobObject(
                self._job,
                process_handle,
            )

            if not assigned:
                error = _windows_error()
                kernel32.TerminateProcess(process_handle, 1)
                raise error

            self._ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
            self._ntdll.NtResumeProcess.restype = wintypes.LONG
            status = self._ntdll.NtResumeProcess(process_handle)

            if status != 0:
                error = OSError(
                    f"NtResumeProcess failed with NTSTATUS 0x{status & 0xFFFFFFFF:08X}"
                )
                self.terminate()
                raise error
        finally:
            kernel32.CloseHandle(process_handle)

    def terminate(self) -> None:
        """Terminate every process assigned to the job."""
        self._kernel32.TerminateJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.UINT,
        ]
        self._kernel32.TerminateJobObject.restype = wintypes.BOOL

        if not self._kernel32.TerminateJobObject(self._job, 1):
            raise _windows_error()

    def close(self) -> None:
        """Close the job handle, propagating close failures."""
        if self._job:
            if not self._kernel32.CloseHandle(self._job):
                raise _windows_error()
            self._job = None


def _terminate_process_tree(
    process: subprocess.Popen[bytes],
    job: _WindowsJobObject | None = None,
) -> None:
    """Terminate a MAFFT process and its descendants."""
    if job is not None:
        try:
            job.terminate()
            process.wait(timeout=5)
        except OSError, subprocess.TimeoutExpired:
            pass
        else:
            return

    if os.name == "nt":
        process_id = getattr(process, "pid", None)

        if isinstance(process_id, int):
            try:
                result = subprocess.run(
                    ["taskkill", "/PID", str(process_id), "/T", "/F"],
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
                process.wait(timeout=5)

                if result.returncode == 0:
                    return
            except OSError, subprocess.TimeoutExpired:
                pass

    process.kill()


# cspell:ignore IUPAC
IUPAC_BASES = {
    "A": frozenset("A"),
    "C": frozenset("C"),
    "G": frozenset("G"),
    "T": frozenset("T"),
    "R": frozenset("AG"),
    "Y": frozenset("CT"),
    "S": frozenset("GC"),
    "W": frozenset("AT"),
    "K": frozenset("GT"),
    "M": frozenset("AC"),
    "B": frozenset("CGT"),
    "D": frozenset("AGT"),
    "H": frozenset("ACT"),
    "V": frozenset("ACG"),
    "N": frozenset("ACGT"),
}

BASES_TO_IUPAC = {bases: symbol for symbol, bases in IUPAC_BASES.items()}


def _validate_sequences(
    sequences: Iterable[tuple[str, str | Seq]],
) -> list[tuple[str, str]]:
    """Validate and normalize nucleotide sequences."""
    if isinstance(sequences, (str, bytes)):
        raise ValueError("sequences must be an iterable of identifier-sequence pairs.")

    try:
        entries = list(sequences)
    except TypeError as exc:
        raise ValueError("sequences must be iterable.") from exc

    if len(entries) < 2:
        raise ValueError("At least two sequences are required for multiple alignment.")

    normalized: list[tuple[str, str]] = []
    identifiers: set[str] = set()

    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(
                f"Sequence entry {index} must contain an identifier and sequence."
            )

        sequence_id, sequence = entry

        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise ValueError(f"Sequence {index} must have a non-empty identifier.")

        sequence_id = sequence_id.strip()

        if sequence_id in identifiers:
            raise ValueError(f"Duplicate sequence identifier: {sequence_id}")

        if any(character.isspace() for character in sequence_id):
            raise ValueError(
                f"Sequence identifier '{sequence_id}' cannot contain whitespace."
            )

        if not isinstance(sequence, (str, Seq)):
            raise ValueError(
                f"Sequence '{sequence_id}' must be a string or Bio.Seq.Seq."
            )

        sequence_text = str(sequence).upper()

        if not sequence_text:
            raise ValueError(f"Sequence '{sequence_id}' cannot be empty.")

        invalid = sorted(set(sequence_text) - VALID_DNA_SYMBOLS)

        if invalid:
            raise ValueError(
                f"Sequence '{sequence_id}' contains invalid nucleotide "
                f"characters: {', '.join(invalid)}."
            )

        identifiers.add(sequence_id)
        normalized.append((sequence_id, sequence_text))

    return normalized


def _resolve_mafft_root(mafft_root: str | Path | None) -> Path:
    """Resolve and validate the MAFFT Windows distribution directory."""
    if mafft_root is None:
        raise ValueError(
            "MAFFT is not configured. Set MAFFT_ROOT to the "
            "MAFFT installation directory."
        )

    root = Path(mafft_root).expanduser()

    if not root.is_dir():
        raise ValueError(f"MAFFT installation directory does not exist: {root}")

    bash_path = root / "usr" / "bin" / "bash.exe"
    mafft_script = root / "usr" / "bin" / "mafft"
    binaries_path = root / "usr" / "lib" / "mafft"

    if not bash_path.is_file():
        raise ValueError(f"MAFFT Bash executable not found: {bash_path}")

    if not mafft_script.is_file():
        raise ValueError(f"MAFFT launcher script not found: {mafft_script}")

    if not binaries_path.is_dir():
        raise ValueError(f"MAFFT binaries directory not found: {binaries_path}")

    return root.resolve()


def _to_cygwin_path(path: Path) -> str:
    """Convert an absolute Windows drive path to a Cygwin path."""
    raw_path = str(path)

    if re.match(r"^[A-Za-z]:[\\/]", raw_path):
        resolved = raw_path
    else:
        resolved = str(path.resolve())

    match = re.fullmatch(r"([A-Za-z]):[\\/](.*)", resolved)

    if match is None:
        raise ValueError(
            "MAFFT temporary paths must use an absolute Windows drive path."
        )

    drive = match.group(1).lower()
    remainder = match.group(2).replace("\\", "/")

    return f"/cygdrive/{drive}/{remainder}"


def _run_mafft(
    sequences: list[tuple[str, str]],
    mafft_root: str | Path | None,
    timeout: int | None,
    max_output_bytes: int | None,
) -> str:
    """Run MAFFT with bounded output, temporary files, and no shell=True."""
    if timeout is None:
        timeout = DEFAULT_MAFFT_TIMEOUT

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

    if max_output_bytes is None:
        max_output_bytes = DEFAULT_MAFFT_MAX_OUTPUT_BYTES

    if (
        isinstance(max_output_bytes, bool)
        or not isinstance(max_output_bytes, int)
        or max_output_bytes <= 0
    ):
        raise ValueError("max_output_bytes must be a positive integer.")

    root = _resolve_mafft_root(mafft_root)
    bash_path = root / "usr" / "bin" / "bash.exe"

    with tempfile.TemporaryDirectory(prefix="bio-toolkit-mafft-") as temporary:
        temporary_path = Path(temporary)
        input_path = temporary_path / "input.fasta"
        temporary_path / "output.fasta"
        error_path = temporary_path / "stderr.log"

        records = [
            SeqRecord(Seq(sequence), id=sequence_id, description="")
            for sequence_id, sequence in sequences
        ]

        SeqIO.write(records, input_path, "fasta")

        if os.name == "nt":
            cygwin_input = _to_cygwin_path(input_path)
            cygwin_temp = _to_cygwin_path(temporary_path)
        else:
            cygwin_input = str(input_path)
            cygwin_temp = str(temporary_path)

        script = (
            'export PATH="/usr/bin:$PATH"; '
            'export MAFFT_BINARIES="/usr/lib/mafft"; '
            'export TMPDIR="$1"; '
            'export MAFFT_TMPDIR="$1"; '
            'exec /usr/bin/mafft --quiet --auto "$2"'
        )

        environment = os.environ.copy()
        environment["PATH"] = (
            str(root / "usr" / "bin") + os.pathsep + environment.get("PATH", "")
        )

        output = bytearray()
        output_exceeded = threading.Event()
        reader_errors: list[Exception] = []

        job: _WindowsJobObject | None = None

        def stop_process(process: subprocess.Popen[bytes]) -> None:
            _terminate_process_tree(process, job)

        def drain_stdout(process: subprocess.Popen[bytes]) -> None:
            try:
                assert process.stdout is not None

                with process.stdout:
                    while True:
                        chunk = process.stdout.read(65536)

                        if not chunk:
                            break

                        remaining = max_output_bytes - len(output)

                        if len(chunk) > remaining:
                            if remaining > 0:
                                output.extend(chunk[:remaining])

                            output_exceeded.set()
                            stop_process(process)
                            break

                        output.extend(chunk)

            except Exception as exc:
                reader_errors.append(exc)

                try:
                    stop_process(process)
                except RuntimeError as cleanup_exc:
                    reader_errors.append(cleanup_exc)

        try:
            if os.name == "nt":
                job = _WindowsJobObject()

            with error_path.open("wb") as error_handle:
                process = subprocess.Popen(
                    [
                        str(bash_path),
                        "-c",
                        script,
                        "mafft",
                        cygwin_temp,
                        cygwin_input,
                    ],
                    cwd=root,
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=error_handle,
                    shell=False,
                    creationflags=(job.creation_flags() if job is not None else 0),
                )

                if job is not None:
                    try:
                        job.assign_and_resume(process.pid)
                    except Exception:
                        stop_process(process)
                        raise

                reader = threading.Thread(
                    target=drain_stdout,
                    args=(process,),
                    daemon=True,
                )
                reader.start()

                timed_out = False

                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    stop_process(process)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError(
                            "MAFFT process did not stop within the cleanup timeout."
                        ) from exc

                reader.join(timeout=5)

                if reader.is_alive():
                    if process.stdout is not None:
                        process.stdout.close()

                    reader.join(timeout=5)

                if reader.is_alive():
                    raise RuntimeError(
                        "MAFFT output reader did not stop within the cleanup timeout."
                    )

        except OSError as exc:
            raise RuntimeError(f"Unable to execute MAFFT: {exc}") from exc
        finally:
            if job is not None:
                job.close()

        if reader_errors:
            raise RuntimeError(
                f"Unable to collect MAFFT output: {reader_errors[0]}"
            ) from reader_errors[0]

        if timed_out:
            raise RuntimeError(
                f"MAFFT exceeded the {timeout}-second execution timeout."
            )

        if output_exceeded.is_set():
            raise RuntimeError(
                f"MAFFT output exceeded the {max_output_bytes}-byte limit."
            )

        stderr = error_path.read_text(encoding="utf-8", errors="replace")

        if process.returncode != 0:
            error_detail = stderr.strip()[-1000:]
            detail = f" MAFFT diagnostics: {error_detail}" if error_detail else ""
            raise RuntimeError(
                f"MAFFT exited with status {process.returncode}.{detail}"
            )

        if not output:
            raise RuntimeError("MAFFT returned empty alignment output.")

        return output.decode("utf-8")


def _validate_alignment(
    aligned_records: list[tuple[str, str]],
    original_sequences: list[tuple[str, str]],
) -> None:
    """Verify alignment structure and preservation of all input sequences."""
    original_by_id = dict(original_sequences)

    if len(aligned_records) != len(original_sequences):
        raise RuntimeError("MAFFT output sequence count does not match the input.")

    aligned_ids = [sequence_id for sequence_id, _ in aligned_records]
    original_ids = [sequence_id for sequence_id, _ in original_sequences]

    if aligned_ids != original_ids:
        raise RuntimeError("MAFFT changed sequence identifiers or their order.")

    lengths = {len(sequence) for _, sequence in aligned_records}

    if len(lengths) != 1:
        raise RuntimeError(
            "MAFFT returned sequences with inconsistent alignment lengths."
        )

    for sequence_id, aligned_sequence in aligned_records:
        if not aligned_sequence:
            raise RuntimeError(f"MAFFT returned an empty sequence for '{sequence_id}'.")

        invalid = sorted(set(aligned_sequence) - VALID_DNA_SYMBOLS - {"-"})

        if invalid:
            raise RuntimeError(
                f"MAFFT returned invalid characters for '{sequence_id}'."
            )

        ungapped = aligned_sequence.replace("-", "")

        if ungapped != original_by_id[sequence_id]:
            raise RuntimeError(
                f"MAFFT output does not preserve the original sequence '{sequence_id}'."
            )


def _column_consensus(column: list[str]) -> str:
    """Return the IUPAC union consensus for a non-gap alignment column."""
    bases: set[str] = set()

    for symbol in column:
        bases.update(IUPAC_BASES[symbol])

    return BASES_TO_IUPAC.get(frozenset(bases), "N")


def _analyze_alignment(
    aligned_records: list[tuple[str, str]],
    original_sequences: list[tuple[str, str]],
    mode: str,
) -> dict:
    """Calculate alignment-wide and per-column statistics."""
    alignment_length = len(aligned_records[0][1])
    sequence_count = len(aligned_records)

    conserved_positions: list[int] = []
    variable_positions: list[int] = []
    gap_positions: list[int] = []
    consensus: list[str] = []
    columns: list[dict] = []

    total_gaps = 0

    for column_index in range(alignment_length):
        residues = [sequence[column_index] for _, sequence in aligned_records]

        gap_count = residues.count("-")
        total_gaps += gap_count

        non_gap = [residue for residue in residues if residue != "-"]
        counts = Counter(non_gap)

        if gap_count:
            gap_positions.append(column_index + 1)

        if not non_gap:
            consensus.append("N")
            conservation = 0.0
            is_conserved = False
            is_variable = False
        else:
            most_common_count = counts.most_common(1)[0][1]
            conservation = most_common_count / len(non_gap) * 100.0
            is_conserved = len(counts) == 1
            is_variable = len(counts) > 1
            consensus.append(_column_consensus(non_gap))

            if is_conserved:
                conserved_positions.append(column_index + 1)

            if is_variable:
                variable_positions.append(column_index + 1)

        columns.append(
            {
                "position": column_index + 1,
                "residue_counts": dict(sorted(counts.items())),
                "gap_count": gap_count,
                "conservation_percent": round(conservation, 2),
                "conserved": is_conserved,
                "variable": is_variable,
                "consensus": consensus[-1],
            }
        )

    total_cells = sequence_count * alignment_length
    gap_percentage = total_gaps / total_cells * 100.0 if total_cells else 0.0

    per_sequence = []

    for sequence_id, sequence in aligned_records:
        sequence_gaps = sequence.count("-")

        per_sequence.append(
            {
                "id": sequence_id,
                "gap_count": sequence_gaps,
                "gap_percentage": round(
                    sequence_gaps / alignment_length * 100.0,
                    2,
                ),
            }
        )

    return {
        "mode": mode,
        "sequence_count": sequence_count,
        "alignment_length": alignment_length,
        "aligned_sequences": [
            {"id": sequence_id, "sequence": sequence}
            for sequence_id, sequence in aligned_records
        ],
        "original_sequences": [
            {"id": sequence_id, "sequence": sequence}
            for sequence_id, sequence in original_sequences
        ],
        "consensus_sequence": "".join(consensus),
        "conserved_positions": conserved_positions,
        "variable_positions": variable_positions,
        "gap_positions": gap_positions,
        "conserved_position_count": len(conserved_positions),
        "variable_position_count": len(variable_positions),
        "gap_position_count": len(gap_positions),
        "total_gap_characters": total_gaps,
        "gap_percentage": round(gap_percentage, 2),
        "per_sequence": per_sequence,
        "columns": columns,
    }


def align_multiple_sequences(
    sequences: Iterable[tuple[str, str | Seq]],
    mafft_root: str | Path | None = None,
    timeout: int | None = None,
    max_output_bytes: int | None = None,
) -> dict:
    """Align multiple IUPAC nucleotide sequences using MAFFT."""
    normalized = _validate_sequences(sequences)

    output = _run_mafft(
        normalized,
        mafft_root,
        timeout,
        max_output_bytes,
    )

    try:
        records = list(SeqIO.parse(StringIO(output), "fasta"))
    except (ValueError, TypeError) as exc:
        raise RuntimeError("Unable to parse MAFFT FASTA output.") from exc

    if not records:
        raise RuntimeError("MAFFT did not return any FASTA records.")

    aligned_records = [(record.id, str(record.seq).upper()) for record in records]

    _validate_alignment(aligned_records, normalized)

    return _analyze_alignment(
        aligned_records,
        normalized,
        mode="mafft",
    )


def align_fasta(
    file_path: str | Path,
    mafft_root: str | Path | None = None,
    timeout: int | None = None,
    max_output_bytes: int | None = None,
) -> dict:
    """Parse and validate a nucleotide FASTA file before multiple alignment."""
    path = Path(file_path)

    if not path.is_file():
        raise ValueError(f"FASTA file does not exist: {path}")

    sequences: list[tuple[str, str]] = []
    current_id: str | None = None
    current_sequence: list[str] = []

    try:
        with path.open("r", encoding="utf-8") as fasta_handle:
            for line_number, raw_line in enumerate(fasta_handle, start=1):
                line = raw_line.strip()

                if not line:
                    continue

                if line.startswith(">"):
                    if current_id is not None:
                        sequences.append((current_id, "".join(current_sequence)))

                    header = line[1:].strip()

                    if not header:
                        raise ValueError(
                            f"FASTA header on line {line_number} is empty."
                        )

                    current_id = header.split(maxsplit=1)[0]
                    current_sequence = []
                    continue

                if current_id is None:
                    raise ValueError(
                        "FASTA sequence data appears before the first header "
                        f"on line {line_number}."
                    )

                current_sequence.append(line)

    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Unable to read FASTA file: {exc}") from exc

    if current_id is not None:
        sequences.append((current_id, "".join(current_sequence)))

    if not sequences:
        raise ValueError("FASTA file contains no sequence records.")

    normalized_sequences = _validate_sequences(sequences)

    result = align_multiple_sequences(
        normalized_sequences,
        mafft_root=mafft_root,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
    )

    result["source_file"] = path.name

    return result
