from io import StringIO

from Bio import SeqIO
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from bio_toolkit.alignment_analyzer import align_sequences
from bio_toolkit.api.dependencies import require_roles
from bio_toolkit.genome_analyzer import (
    analyze_genome,
    calculate_gc_windows,
    compare_genome_analyses,
)
from bio_toolkit.persistence.models import User
from bio_toolkit.sequence_analyzer import calculate_nucleotide_frequencies

router = APIRouter(prefix="/api/v1/genomes", tags=["genomes"])

MAX_UPLOAD_BYTES = 1024 * 1024
MAX_RECORDS = 50
MAX_SEQUENCE_LENGTH = 100_000
MAX_ALIGNMENT_RECORDS = 5
MAX_ALIGNMENT_SEQUENCE_LENGTH = 2_000


@router.post("/analyze")
async def analyze_genomes(
    file: UploadFile = File(...),
    include_windows: bool = Form(False),
    window_size: int | None = Form(None),
    step_size: int | None = Form(None),
    include_alignments: bool = Form(False),
    alignment_mode: str = Form("global"),
    user: User = Depends(require_roles("admin", "researcher")),
) -> dict:
    """Analyze DNA sequences supplied as a FASTA upload."""
    del user

    if include_windows and window_size is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="window_size is required when include_windows is enabled.",
        )

    if not include_windows and (window_size is not None or step_size is not None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Window parameters require include_windows to be enabled.",
        )

    if window_size is not None and window_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="window_size must be greater than zero.",
        )

    if step_size is not None and step_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="step_size must be greater than zero.",
        )

    if include_alignments and alignment_mode not in ("global", "local"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="alignment_mode must be global or local.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="FASTA upload exceeds the 1 MiB limit.",
        )

    if not content:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded FASTA file is empty.",
        )

    try:
        fasta_text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="FASTA files must use UTF-8 encoding.",
        ) from None

    try:
        records = list(SeqIO.parse(StringIO(fasta_text), "fasta"))
    except ValueError, UnicodeError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded file could not be parsed as FASTA.",
        ) from None

    if not records:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No FASTA sequences were found in the uploaded file.",
        )

    if len(records) > MAX_RECORDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"A maximum of {MAX_RECORDS} FASTA records is allowed.",
        )

    record_ids = [record.id for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Every FASTA sequence identifier must be unique.",
        )

    sequence_records = []
    for record in records:
        sequence = str(record.seq).upper()
        if not record.id or not sequence:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Every FASTA record must have an identifier and sequence.",
            )
        if len(sequence) > MAX_SEQUENCE_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Sequence '{record.id}' exceeds the 100,000-residue limit.",
            )
        sequence_records.append((record.id, sequence))

    if include_alignments:
        if len(sequence_records) > MAX_ALIGNMENT_RECORDS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Alignment supports at most {MAX_ALIGNMENT_RECORDS} sequences.",
            )
        for sequence_id, sequence in sequence_records:
            if len(sequence) > MAX_ALIGNMENT_SEQUENCE_LENGTH:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        f"Sequence '{sequence_id}' exceeds the "
                        f"{MAX_ALIGNMENT_SEQUENCE_LENGTH}-base alignment limit."
                    ),
                )

    sequence_results = []
    for sequence_id, sequence in sequence_records:
        try:
            result = analyze_genome(sequence_id, sequence)
            result["nucleotide_frequencies"] = calculate_nucleotide_frequencies(
                sequence
            )
            result["gc_windows"] = (
                calculate_gc_windows(sequence, window_size, step_size)
                if include_windows and window_size is not None
                else []
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Genome analysis failed for '{sequence_id}': {exc}",
            ) from None

        sequence_results.append(result)

    comparison = compare_genome_analyses(sequence_results)
    alignments = None
    if include_alignments:
        pairs = []
        for index, (first_id, first_sequence) in enumerate(sequence_records):
            for second_id, second_sequence in sequence_records[index + 1 :]:
                try:
                    result = align_sequences(
                        first_id,
                        first_sequence,
                        second_id,
                        second_sequence,
                        mode=alignment_mode,
                    )
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=(
                            f"Alignment failed for '{first_id}' and "
                            f"'{second_id}': {exc}"
                        ),
                    ) from None

                aligned_first = result["aligned_sequence1"]
                aligned_second = result["aligned_sequence2"]
                conserved = []
                variable = []
                gap_positions = []
                for column, (first_base, second_base) in enumerate(
                    zip(aligned_first, aligned_second, strict=True), start=1
                ):
                    if first_base == "-" or second_base == "-":
                        gap_positions.append(column)
                    elif first_base == second_base:
                        conserved.append(column)
                    else:
                        variable.append(column)

                result["conserved_positions"] = conserved
                result["variable_positions"] = variable
                result["gap_positions"] = gap_positions
                result["conserved_position_count"] = len(conserved)
                result["variable_position_count"] = len(variable)
                result["gap_position_count"] = len(gap_positions)
                pairs.append(result)

        alignments = {
            "mode": alignment_mode,
            "pair_count": len(pairs),
            "pairs": pairs,
        }

    return {
        "filename": file.filename,
        "record_count": len(sequence_records),
        "analyses": {
            "sequence": sequence_results,
            "comparison": comparison,
            "alignments": alignments,
        },
    }
