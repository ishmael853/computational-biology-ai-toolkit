from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from Bio.Seq import Seq

from bio_toolkit import multiple_alignment_analyzer as msa


@pytest.fixture
def aligned_output() -> str:
    return ">seq1\nATGCCGTAGC\n>seq2\nATG-CGTAGC\n>seq3\nATGTCGTAGC\n"


def test_validate_sequences_normalizes_iupac_sequences() -> None:
    result = msa._validate_sequences([("seq1", "atgcryn"), ("seq2", Seq("ATGCRYN"))])

    assert result == [("seq1", "ATGCRYN"), ("seq2", "ATGCRYN")]


@pytest.mark.parametrize(
    ("sequences", "message"),
    [
        ("ATGC", "iterable"),
        ([], "At least two"),
        ([("seq1", "ATGC")], "At least two"),
        ([("seq1", "ATGC"), ("seq1", "ATGA")], "Duplicate"),
        ([("", "ATGC"), ("seq2", "ATGA")], "identifier"),
        ([("seq 1", "ATGC"), ("seq2", "ATGA")], "whitespace"),
        ([("seq1", ""), ("seq2", "ATGA")], "empty"),
        ([("seq1", "ATGX"), ("seq2", "ATGA")], "invalid nucleotide"),
        ([("seq1", 123), ("seq2", "ATGA")], "string or Bio.Seq.Seq"),
        ([("seq1", "ATGC", "extra"), ("seq2", "ATGA")], "identifier and sequence"),
    ],
)
def test_validate_sequences_rejects_invalid_input(
    sequences: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        msa._validate_sequences(sequences)  # type: ignore[arg-type]


def test_analyze_alignment_statistics() -> None:
    aligned = [
        ("seq1", "ATGCCGTAGC"),
        ("seq2", "ATG-CGTAGC"),
        ("seq3", "ATGTCGTAGC"),
    ]
    original = [
        ("seq1", "ATGCCGTAGC"),
        ("seq2", "ATGCGTAGC"),
        ("seq3", "ATGTCGTAGC"),
    ]

    result = msa._analyze_alignment(aligned, original, "mafft")

    assert result["mode"] == "mafft"
    assert result["sequence_count"] == 3
    assert result["alignment_length"] == 10
    assert result["consensus_sequence"] == "ATGYCGTAGC"
    assert result["conserved_positions"] == [1, 2, 3, 5, 6, 7, 8, 9, 10]
    assert result["variable_positions"] == [4]
    assert result["gap_positions"] == [4]
    assert result["conserved_position_count"] == 9
    assert result["variable_position_count"] == 1
    assert result["gap_position_count"] == 1
    assert result["total_gap_characters"] == 1
    assert result["gap_percentage"] == pytest.approx(3.33)
    assert result["per_sequence"][1]["gap_count"] == 1
    assert result["columns"][3]["residue_counts"] == {"C": 1, "T": 1}
    assert result["columns"][3]["gap_count"] == 1
    assert result["columns"][3]["conservation_percent"] == 50.0


def test_column_consensus_handles_iupac_ambiguity() -> None:
    assert msa._column_consensus(["A", "G"]) == "R"
    assert msa._column_consensus(["C", "T"]) == "Y"
    assert msa._column_consensus(["A", "C", "G", "T"]) == "N"
    assert msa._column_consensus(["A", "A"]) == "A"


def test_validate_alignment_rejects_wrong_sequence_count() -> None:
    with pytest.raises(RuntimeError, match="sequence count"):
        msa._validate_alignment(
            [("seq1", "ATGC")],
            [("seq1", "ATGC"), ("seq2", "ATGC")],
        )


def test_validate_alignment_rejects_changed_identifiers() -> None:
    with pytest.raises(RuntimeError, match="identifiers"):
        msa._validate_alignment(
            [("seq1", "ATGC"), ("other", "ATGC")],
            [("seq1", "ATGC"), ("seq2", "ATGC")],
        )


def test_validate_alignment_rejects_inconsistent_lengths() -> None:
    with pytest.raises(RuntimeError, match="inconsistent"):
        msa._validate_alignment(
            [("seq1", "ATGC"), ("seq2", "ATG")],
            [("seq1", "ATGC"), ("seq2", "ATG")],
        )


def test_validate_alignment_rejects_invalid_characters() -> None:
    with pytest.raises(RuntimeError, match="invalid characters"):
        msa._validate_alignment(
            [("seq1", "ATGX"), ("seq2", "ATGX")],
            [("seq1", "ATGX"), ("seq2", "ATGX")],
        )


def test_validate_alignment_rejects_changed_sequence() -> None:
    with pytest.raises(RuntimeError, match="does not preserve"):
        msa._validate_alignment(
            [("seq1", "ATGA"), ("seq2", "ATGC")],
            [("seq1", "ATGC"), ("seq2", "ATGC")],
        )


def test_align_multiple_sequences_returns_analysis(
    monkeypatch: pytest.MonkeyPatch,
    aligned_output: str,
) -> None:
    monkeypatch.setattr(msa, "_run_mafft", lambda *args: aligned_output)

    result = msa.align_multiple_sequences(
        [("seq1", "ATGCCGTAGC"), ("seq2", "ATGCGTAGC"), ("seq3", "ATGTCGTAGC")]
    )

    assert result["mode"] == "mafft"
    assert result["sequence_count"] == 3
    assert result["alignment_length"] == 10
    assert result["aligned_sequences"][1]["sequence"] == "ATG-CGTAGC"


def test_align_multiple_sequences_passes_execution_settings(
    monkeypatch: pytest.MonkeyPatch,
    aligned_output: str,
) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_runner(*args: object) -> str:
        calls.append(args)
        return aligned_output

    monkeypatch.setattr(msa, "_run_mafft", fake_runner)

    msa.align_multiple_sequences(
        [("seq1", "ATGCCGTAGC"), ("seq2", "ATGCGTAGC"), ("seq3", "ATGTCGTAGC")],
        mafft_root="C:/mafft",
        timeout=45,
        max_output_bytes=4096,
    )

    assert calls == [
        (
            [("seq1", "ATGCCGTAGC"), ("seq2", "ATGCGTAGC"), ("seq3", "ATGTCGTAGC")],
            "C:/mafft",
            45,
            4096,
        )
    ]


@pytest.mark.parametrize("output", ["", "not fasta", ">seq1\nATGC\n"])
def test_align_multiple_sequences_rejects_missing_records(
    monkeypatch: pytest.MonkeyPatch,
    output: str,
) -> None:
    monkeypatch.setattr(msa, "_run_mafft", lambda *args: output)

    with pytest.raises(RuntimeError):
        msa.align_multiple_sequences([("seq1", "ATGC"), ("seq2", "ATGC")])


def test_align_multiple_sequences_rejects_reordered_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = ">seq2\nATGC\n>seq1\nATGC\n"
    monkeypatch.setattr(msa, "_run_mafft", lambda *args: output)

    with pytest.raises(RuntimeError, match="identifiers"):
        msa.align_multiple_sequences([("seq1", "ATGC"), ("seq2", "ATGC")])


def test_align_fasta_reads_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    aligned_output: str,
) -> None:
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">seq1\nATGCCGTAGC\n>seq2\nATGCGTAGC\n>seq3\nATGTCGTAGC\n")

    monkeypatch.setattr(msa, "_run_mafft", lambda *args: aligned_output)

    result = msa.align_fasta(fasta)

    assert result["source_file"] == "input.fasta"
    assert result["sequence_count"] == 3


def test_align_fasta_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        msa.align_fasta(tmp_path / "missing.fasta")


def test_align_fasta_rejects_empty_file(tmp_path: Path) -> None:
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("")

    with pytest.raises(ValueError, match="no sequence records"):
        msa.align_fasta(fasta)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            Path(r"C:\Users\test\mafft\input.fasta"),
            "/cygdrive/c/Users/test/mafft/input.fasta",
        ),
        (Path(r"D:\Temp Folder\input.fasta"), "/cygdrive/d/Temp Folder/input.fasta"),
    ],
)
def test_to_cygwin_path(path: Path, expected: str) -> None:
    assert msa._to_cygwin_path(path) == expected


def test_to_cygwin_path_rejects_non_windows_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Path, "resolve", lambda self: Path("/tmp/input.fasta"))

    with pytest.raises(ValueError, match="absolute Windows drive"):
        msa._to_cygwin_path(Path("input.fasta"))


def test_resolve_mafft_root_rejects_missing_root() -> None:
    with pytest.raises(ValueError, match="MAFFT_ROOT"):
        msa._resolve_mafft_root(None)


def test_resolve_mafft_root_rejects_missing_distribution(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        msa._resolve_mafft_root(tmp_path / "missing")


def test_resolve_mafft_root_validates_distribution(tmp_path: Path) -> None:
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    assert msa._resolve_mafft_root(root) == root.resolve()


def test_run_mafft_rejects_invalid_timeout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timeout"):
        msa._run_mafft([("seq1", "ATGC"), ("seq2", "ATGC")], tmp_path, 0, 1024)


def test_run_mafft_rejects_invalid_output_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_output_bytes"):
        msa._run_mafft([("seq1", "ATGC"), ("seq2", "ATGC")], tmp_path, 10, 0)


def test_run_mafft_handles_launch_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    def fake_popen(*args: object, **kwargs: object) -> object:
        raise OSError("simulated execution failure")

    monkeypatch.setattr(msa.subprocess, "Popen", fake_popen)

    with pytest.raises(RuntimeError, match="Unable to execute MAFFT"):
        msa._run_mafft([("seq1", "ATGC"), ("seq2", "ATGC")], root, 10, 1024)


def test_run_mafft_collects_successful_subprocess_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    expected = b">seq1\nATGC\n>seq2\nATGC\n"

    class FakeProcess:
        stdout = io.BytesIO(expected)
        returncode = 0

        def wait(self, timeout: int | None = None) -> int:
            return 0

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr(
        msa.subprocess,
        "Popen",
        lambda *args, **kwargs: FakeProcess(),
    )

    result = msa._run_mafft(
        [("seq1", "ATGC"), ("seq2", "ATGC")],
        root,
        10,
        1024,
    )

    assert result == expected.decode()


def test_run_mafft_reports_nonzero_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    class FakeProcess:
        stdout = io.BytesIO(b"")
        returncode = 2

        def wait(self, timeout: int | None = None) -> int:
            return self.returncode

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    def fake_popen(*args: object, **kwargs: object) -> FakeProcess:
        stderr = kwargs["stderr"]
        assert hasattr(stderr, "write")
        stderr.write(b"simulated MAFFT diagnostic\n")
        return FakeProcess()

    monkeypatch.setattr(msa.subprocess, "Popen", fake_popen)

    with pytest.raises(RuntimeError, match="simulated MAFFT diagnostic"):
        msa._run_mafft(
            [("seq1", "ATGC"), ("seq2", "ATGC")],
            root,
            10,
            1024,
        )


def test_run_mafft_enforces_output_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    class FakeProcess:
        stdout = io.BytesIO(b"x" * 100)
        returncode = 0

        def wait(self, timeout: int | None = None) -> int:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr(
        msa.subprocess,
        "Popen",
        lambda *args, **kwargs: FakeProcess(),
    )

    with pytest.raises(RuntimeError, match="output exceeded"):
        msa._run_mafft(
            [("seq1", "ATGC"), ("seq2", "ATGC")],
            root,
            10,
            10,
        )


def test_run_mafft_handles_reader_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    class FailingStdout:
        def __enter__(self) -> FailingStdout:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            raise OSError("simulated stdout read failure")

    class FakeProcess:
        stdout = FailingStdout()
        returncode = 0
        killed = False

        def wait(self, timeout: int | None = None) -> int:
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        def terminate(self) -> None:
            self.returncode = -15

    process = FakeProcess()

    monkeypatch.setattr(
        msa.subprocess,
        "Popen",
        lambda *args, **kwargs: process,
    )

    with pytest.raises(RuntimeError, match="Unable to collect MAFFT output"):
        msa._run_mafft(
            [("seq1", "ATGC"), ("seq2", "ATGC")],
            root,
            10,
            1024,
        )

    assert process.killed or process.returncode == -15


def test_run_mafft_terminates_process_on_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    class FakeProcess:
        stdout = io.BytesIO(b"")
        returncode = None
        killed = False
        wait_calls = 0

        def wait(self, timeout: int | None = None) -> int:
            self.wait_calls += 1

            if self.wait_calls == 1:
                assert timeout is not None
                raise msa.subprocess.TimeoutExpired("mafft", timeout)

            assert self.returncode is not None
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        def terminate(self) -> None:
            self.returncode = -15

    process = FakeProcess()

    monkeypatch.setattr(
        msa.subprocess,
        "Popen",
        lambda *args, **kwargs: process,
    )

    with pytest.raises(RuntimeError, match="execution timeout"):
        msa._run_mafft(
            [("seq1", "ATGC"), ("seq2", "ATGC")],
            root,
            1,
            1024,
        )

    assert process.killed
    assert process.wait_calls == 2


def test_mafft_integration_with_real_binary() -> None:
    import os

    mafft_root = os.environ.get("MAFFT_ROOT")

    if not mafft_root:
        pytest.skip("MAFFT_ROOT is not configured.")

    try:
        msa._resolve_mafft_root(mafft_root)
    except ValueError as exc:
        pytest.skip(f"MAFFT installation is unavailable: {exc}")

    sequences = [
        ("reference", "ATGCCGTAGC"),
        ("identical", "ATGCCGTAGC"),
        ("insertion", "ATGACCGTAGC"),
    ]

    result = msa.align_multiple_sequences(
        sequences,
        mafft_root=mafft_root,
        timeout=30,
        max_output_bytes=1024 * 1024,
    )

    assert result["mode"] == "mafft"
    assert result["sequence_count"] == 3
    assert result["alignment_length"] >= 11

    aligned = {
        record["id"]: record["sequence"] for record in result["aligned_sequences"]
    }

    assert set(aligned) == {"reference", "identical", "insertion"}
    assert len({len(sequence) for sequence in aligned.values()}) == 1

    for sequence_id, original in sequences:
        assert aligned[sequence_id].replace("-", "") == original

    assert result["total_gap_characters"] > 0
    assert result["gap_position_count"] > 0
    assert len(result["consensus_sequence"]) == result["alignment_length"]


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ("ATGC\n>seq1\nATGC\n>seq2\nATGC\n", "before the first header"),
        (">\nATGC\n>seq2\nATGC\n", "header.*empty"),
        (">seq1\n>seq2\nATGC\n", "cannot be empty"),
        (">seq1\nATGC\n>seq1\nATGC\n", "Duplicate sequence identifier"),
        (">seq1\nATGX\n>seq2\nATGC\n", "invalid nucleotide"),
        (">seq1\nATGC\n", "At least two sequences"),
    ],
)
def test_align_fasta_rejects_malformed_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contents: str,
    expected: str,
) -> None:
    fasta = tmp_path / "malformed.fasta"
    fasta.write_text(contents, encoding="utf-8")

    def unexpected_alignment(*args: object, **kwargs: object) -> dict:
        pytest.fail("MAFFT must not run for invalid FASTA input.")

    monkeypatch.setattr(msa, "align_multiple_sequences", unexpected_alignment)

    with pytest.raises(ValueError, match=expected):
        msa.align_fasta(fasta)


def test_align_fasta_accepts_wrapped_sequences_and_descriptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    aligned_output: str,
) -> None:
    fasta = tmp_path / "described.fasta"
    fasta.write_text(
        ">seq1 reference sequence\nATGC\nCGTA\n>seq2 another sequence\nATGC\nCGTA\n",
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    def fake_alignment(sequences: list[tuple[str, str]], **kwargs: object) -> dict:
        captured["sequences"] = sequences
        return {"sequence_count": len(sequences)}

    monkeypatch.setattr(msa, "align_multiple_sequences", fake_alignment)

    result = msa.align_fasta(fasta)

    assert captured["sequences"] == [
        ("seq1", "ATGCCGTA"),
        ("seq2", "ATGCCGTA"),
    ]
    assert result["source_file"] == "described.fasta"
    assert result["sequence_count"] == 2


def test_terminate_process_tree_uses_windows_taskkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 1234
        waited = False

        def wait(self, timeout: int | None = None) -> int:
            self.waited = True
            return 0

        def kill(self) -> None:
            pytest.fail("Direct kill should not be needed.")

        def terminate(self) -> None:
            pytest.fail("Direct termination should not be needed.")

    process = FakeProcess()
    calls: list[list[str]] = []

    def fake_run(
        command: list[str],
        **kwargs: object,
    ) -> object:
        calls.append(command)

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr(msa.os, "name", "nt")
    monkeypatch.setattr(msa.subprocess, "run", fake_run)

    msa._terminate_process_tree(process)  # type: ignore[arg-type]

    assert calls == [["taskkill", "/PID", "1234", "/T", "/F"]]
    assert process.waited


def test_terminate_process_tree_falls_back_when_taskkill_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 5678
        killed = False
        waited = False

        def wait(self, timeout: int | None = None) -> int:
            self.waited = True
            return -9

        def kill(self) -> None:
            self.killed = True

        def terminate(self) -> None:
            pytest.fail("Kill should be attempted first.")

    process = FakeProcess()

    class Result:
        returncode = 1

    monkeypatch.setattr(msa.os, "name", "nt")
    monkeypatch.setattr(msa.subprocess, "run", lambda *args, **kwargs: Result())

    msa._terminate_process_tree(process)  # type: ignore[arg-type]

    assert process.killed
    assert process.waited


def test_terminate_process_tree_falls_back_when_taskkill_launch_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 9012
        killed = False

        def wait(self, timeout: int | None = None) -> int:
            return -9

        def kill(self) -> None:
            self.killed = True

        def terminate(self) -> None:
            pytest.fail("Kill should be attempted first.")

    process = FakeProcess()

    def failed_run(*args: object, **kwargs: object) -> object:
        raise OSError("taskkill unavailable")

    monkeypatch.setattr(msa.os, "name", "nt")
    monkeypatch.setattr(msa.subprocess, "run", failed_run)

    msa._terminate_process_tree(process)  # type: ignore[arg-type]

    assert process.killed


class _FakeWindowsFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


def _install_fake_windows_api(monkeypatch: pytest.MonkeyPatch):
    import ctypes

    calls: list[tuple[object, ...]] = []

    kernel32 = SimpleNamespace(
        CreateJobObjectW=_FakeWindowsFunction(lambda *_: 101),
        SetInformationJobObject=_FakeWindowsFunction(
            lambda *args: calls.append(("configure", *args[1:])) or 1
        ),
        CloseHandle=_FakeWindowsFunction(
            lambda handle: calls.append(("close", handle)) or 1
        ),
        OpenProcess=_FakeWindowsFunction(lambda *_: 202),
        AssignProcessToJobObject=_FakeWindowsFunction(
            lambda *_: calls.append(("assign",)) or 1
        ),
        TerminateJobObject=_FakeWindowsFunction(
            lambda *args: calls.append(("terminate_job", *args)) or 1
        ),
        TerminateProcess=_FakeWindowsFunction(
            lambda *args: calls.append(("terminate_process", *args)) or 1
        ),
    )
    ntdll = SimpleNamespace(
        NtResumeProcess=_FakeWindowsFunction(lambda *_: calls.append(("resume",)) or 0)
    )

    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda name, **kwargs: kernel32 if name == "kernel32" else ntdll,
        raising=False,
    )

    return calls, kernel32, ntdll


def test_windows_job_object_initializes_kill_on_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _, _ = _install_fake_windows_api(monkeypatch)

    job = msa._WindowsJobObject()

    assert job._job == 101
    assert msa._WindowsJobObject.creation_flags() == 0x00000004
    assert calls[0][0] == "configure"
    assert calls[0][1] == msa._WindowsJobObject._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION
    assert calls[0][3] > 0

    job.close()


def test_windows_job_object_assigns_before_resuming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _, _ = _install_fake_windows_api(monkeypatch)
    job = msa._WindowsJobObject()

    job.assign_and_resume(1234)

    assert [call[0] for call in calls if call[0] in {"assign", "resume"}] == [
        "assign",
        "resume",
    ]
    assert ("close", 202) in calls

    job.close()


def test_windows_job_object_terminates_process_when_assignment_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, kernel32, _ = _install_fake_windows_api(monkeypatch)
    kernel32.AssignProcessToJobObject = _FakeWindowsFunction(lambda *_: 0)
    job = msa._WindowsJobObject()

    with pytest.raises(OSError):
        job.assign_and_resume(1234)

    assert any(call[0] == "terminate_process" for call in calls)
    assert not any(call[0] == "resume" for call in calls)
    assert ("close", 202) in calls

    job.close()


def test_windows_job_object_terminates_job_when_resume_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _, ntdll = _install_fake_windows_api(monkeypatch)
    ntdll.NtResumeProcess = _FakeWindowsFunction(
        lambda *_: calls.append(("resume",)) or -1
    )
    job = msa._WindowsJobObject()

    with pytest.raises(OSError, match="NtResumeProcess"):
        job.assign_and_resume(1234)

    assert any(call[0] == "terminate_job" for call in calls)
    assert ("close", 202) in calls

    job.close()


def test_windows_job_object_propagates_termination_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, kernel32, _ = _install_fake_windows_api(monkeypatch)
    kernel32.TerminateJobObject = _FakeWindowsFunction(lambda *_: 0)
    job = msa._WindowsJobObject()

    with pytest.raises(OSError):
        job.terminate()

    job.close()


def test_windows_job_object_close_releases_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _, _ = _install_fake_windows_api(monkeypatch)
    job = msa._WindowsJobObject()

    job.close()

    assert job._job is None
    assert ("close", 101) in calls

    job.close()
    assert calls.count(("close", 101)) == 1


def test_windows_job_object_closes_handle_when_configuration_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    calls, kernel32, _ = _install_fake_windows_api(monkeypatch)

    kernel32.SetInformationJobObject = _FakeWindowsFunction(
        lambda *args: calls.append(("configure_failed",)) or 0
    )

    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(
        ctypes,
        "WinError",
        lambda error: OSError(f"simulated Windows error {error}"),
        raising=False,
    )

    with pytest.raises(OSError, match="simulated Windows error 5"):
        msa._WindowsJobObject()

    assert ("close", 101) in calls
    assert calls.count(("close", 101)) == 1


def test_validate_sequences_rejects_non_iterable() -> None:
    with pytest.raises(ValueError, match="must be iterable"):
        msa._validate_sequences(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("missing_path", "message"),
    [
        ("bash.exe", "Bash executable"),
        ("mafft", "launcher script"),
        ("binaries", "binaries directory"),
    ],
)
def test_resolve_mafft_root_rejects_missing_distribution_component(
    tmp_path: Path,
    missing_path: str,
    message: str,
) -> None:
    root = tmp_path / "mafft"
    binary_directory = root / "usr" / "bin"
    binaries_directory = root / "usr" / "lib" / "mafft"
    binary_directory.mkdir(parents=True)
    binaries_directory.mkdir(parents=True)

    if missing_path != "bash.exe":
        (binary_directory / "bash.exe").touch()

    if missing_path != "mafft":
        (binary_directory / "mafft").touch()

    if missing_path != "binaries":
        binaries_directory.mkdir(parents=True, exist_ok=True)

    if missing_path == "binaries":
        binaries_directory.rmdir()

    with pytest.raises(ValueError, match=message):
        msa._resolve_mafft_root(root)


def test_analyze_alignment_handles_all_gap_column() -> None:
    aligned = [
        ("seq1", "A--T"),
        ("seq2", "A--T"),
    ]
    original = [
        ("seq1", "AT"),
        ("seq2", "AT"),
    ]

    result = msa._analyze_alignment(aligned, original, "test")

    assert result["consensus_sequence"] == "ANNT"
    assert result["gap_positions"] == [2, 3]
    assert result["conserved_positions"] == [1, 4]
    assert result["variable_positions"] == []
    assert result["columns"][1]["conservation_percent"] == 0.0
    assert result["columns"][1]["conserved"] is False
    assert result["columns"][1]["variable"] is False
    assert result["columns"][1]["residue_counts"] == {}


def test_align_fasta_wraps_file_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fasta = tmp_path / "unreadable.fasta"
    fasta.touch()

    def fail_open(*args: object, **kwargs: object) -> object:
        raise OSError("simulated read failure")

    monkeypatch.setattr(Path, "open", fail_open)

    with pytest.raises(ValueError, match="Unable to read FASTA file"):
        msa.align_fasta(fasta)


def test_windows_job_object_rejects_failed_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    _, kernel32, _ = _install_fake_windows_api(monkeypatch)
    kernel32.CreateJobObjectW = _FakeWindowsFunction(lambda *_: 0)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)

    with pytest.raises(OSError):
        msa._WindowsJobObject()


def test_windows_job_object_rejects_failed_process_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    _, kernel32, _ = _install_fake_windows_api(monkeypatch)
    kernel32.OpenProcess = _FakeWindowsFunction(lambda *_: 0)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)

    job = msa._WindowsJobObject()

    with pytest.raises(OSError):
        job.assign_and_resume(1234)

    job.close()


def test_windows_job_object_propagates_close_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    _, kernel32, _ = _install_fake_windows_api(monkeypatch)
    job = msa._WindowsJobObject()
    kernel32.CloseHandle = _FakeWindowsFunction(lambda *_: 0)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)

    with pytest.raises(OSError):
        job.close()

    assert job._job == 101


def test_terminate_process_tree_falls_back_after_job_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeJob:
        def terminate(self) -> None:
            raise OSError("simulated job termination failure")

    class FakeProcess:
        pid = 4321
        waited = False

        def wait(self, timeout: int | None = None) -> int:
            self.waited = True
            return 0

        def kill(self) -> None:
            pytest.fail("Taskkill should terminate the process.")

    process = FakeProcess()
    monkeypatch.setattr(msa.os, "name", "nt")
    monkeypatch.setattr(
        msa.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    msa._terminate_process_tree(process, FakeJob())  # type: ignore[arg-type]

    assert process.waited


def test_run_mafft_uses_default_execution_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    expected = b">seq1\nATGC\n>seq2\nATGC\n"
    calls: list[dict[str, object]] = []

    class FakeProcess:
        stdout = io.BytesIO(expected)
        returncode = 0

        def wait(self, timeout: int | None = None) -> int:
            calls.append({"timeout": timeout})
            return 0

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    def fake_popen(*args: object, **kwargs: object) -> FakeProcess:
        calls.append(kwargs)
        return FakeProcess()

    monkeypatch.setattr(msa.subprocess, "Popen", fake_popen)

    result = msa._run_mafft(
        [("seq1", "ATGC"), ("seq2", "ATGC")],
        root,
        None,
        None,
    )

    assert result == expected.decode()
    assert "timeout" not in calls[0]
    assert calls[1]["timeout"] == msa.DEFAULT_MAFFT_TIMEOUT


def test_run_mafft_rejects_empty_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa, "_WindowsJobObject", lambda: None)
    root = tmp_path / "mafft"
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "lib" / "mafft").mkdir(parents=True)
    (root / "usr" / "bin" / "bash.exe").touch()
    (root / "usr" / "bin" / "mafft").touch()

    class FakeProcess:
        stdout = io.BytesIO(b"")
        returncode = 0

        def wait(self, timeout: int | None = None) -> int:
            return 0

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr(
        msa.subprocess,
        "Popen",
        lambda *args, **kwargs: FakeProcess(),
    )

    with pytest.raises(RuntimeError, match="empty alignment output"):
        msa._run_mafft(
            [("seq1", "ATGC"), ("seq2", "ATGC")],
            root,
            10,
            1024,
        )


def test_validate_alignment_rejects_empty_sequences() -> None:
    with pytest.raises(RuntimeError, match="empty sequence"):
        msa._validate_alignment(
            [("seq1", ""), ("seq2", "")],
            [("seq1", "ATGC"), ("seq2", "ATGC")],
        )


def test_terminate_process_tree_returns_after_job_termination() -> None:
    class FakeJob:
        def terminate(self) -> None:
            return None

    class FakeProcess:
        waited = False

        def wait(self, timeout: int | None = None) -> int:
            self.waited = True
            return 0

    process = FakeProcess()

    msa._terminate_process_tree(
        process,  # type: ignore[arg-type]
        FakeJob(),  # type: ignore[arg-type]
    )

    assert process.waited
