"""REST API for six-frame open reading frame analysis."""

from io import StringIO

from Bio import SeqIO
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from bio_toolkit.api.dependencies import require_roles
from bio_toolkit.orf_analyzer import analyze_orfs
from bio_toolkit.persistence.models import User

router = APIRouter(prefix="/api/v1/orfs", tags=["open reading frames"])

MAX_UPLOAD_BYTES = 1024 * 1024
MAX_RECORDS = 50
# Nested ORFs can produce large responses; keep the API limit below the
# general-purpose analyzer's limit to bound response size and computation.
MAX_SEQUENCE_LENGTH = 10_000


@router.post("/analyze")
async def analyze_open_reading_frames(
    file: UploadFile = File(...),
    min_orf_length: int = Form(1),
    table: str = Form("1"),
    user: User = Depends(require_roles("admin", "researcher")),
) -> dict:
    """Detect complete ORFs in all six frames of uploaded DNA FASTA records."""
    del user

    if min_orf_length < 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="min_orf_length must be at least 1.",
        )

    selected_table: int | str = int(table) if table.isdecimal() else table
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
                detail=(
                    f"Sequence '{record.id}' exceeds the "
                    f"{MAX_SEQUENCE_LENGTH}-base ORF API limit."
                ),
            )
        sequence_records.append((record.id, sequence))

    try:
        analyses = [
            analyze_orfs(sequence_id, sequence, min_orf_length, selected_table)
            for sequence_id, sequence in sequence_records
        ]
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from None

    return {
        "filename": file.filename,
        "record_count": len(analyses),
        "analyses": {"sequences": analyses},
    }
