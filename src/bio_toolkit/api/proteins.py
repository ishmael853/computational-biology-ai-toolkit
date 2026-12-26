import json
import tempfile
from io import StringIO
from itertools import combinations
from pathlib import Path

from Bio import SeqIO
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from bio_toolkit.api.dependencies import require_roles
from bio_toolkit.persistence.models import User
from bio_toolkit.protein_analyzer import (
    analyze_protein_sequence,
    calculate_amino_acid_composition,
    calculate_amino_acid_frequencies,
)
from bio_toolkit.protein_domain_analyzer import analyze_protein_domains_fasta
from bio_toolkit.protein_motif_analyzer import find_protein_motifs
from bio_toolkit.protein_properties_analyzer import analyze_protein_properties
from bio_toolkit.protein_secondary_structure import (
    analyze_protein_secondary_structure,
)
from bio_toolkit.protein_similarity_analyzer import align_protein_sequences

router = APIRouter(prefix="/api/v1/proteins", tags=["proteins"])

MAX_UPLOAD_BYTES = 1024 * 1024
MAX_RECORDS = 50
MAX_SEQUENCE_LENGTH = 100_000
MAX_ALIGNMENT_RECORDS = 10
MAX_MOTIFS = 20
MAX_MOTIF_LENGTH = 100


@router.post("/analyze")
async def analyze_proteins(
    file: UploadFile = File(...),
    include_properties: bool = Form(True),
    motifs: str | None = Form(None),
    include_similarity: bool = Form(False),
    alignment_mode: str = Form("global"),
    domain_file: UploadFile | None = File(None),
    secondary_structure_assignments: str | None = Form(None),
    user: User = Depends(require_roles("admin", "researcher")),
) -> dict:
    """Analyze protein sequences supplied as a FASTA upload."""
    del user  # Authentication and authorization are enforced by the dependency.

    if alignment_mode not in {"global", "local"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="alignment_mode must be 'global' or 'local'.",
        )

    motif_list = []
    if motifs is not None and motifs.strip():
        motif_list = list(
            dict.fromkeys(motif.strip().upper() for motif in motifs.split(","))
        )
        if len(motif_list) > MAX_MOTIFS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"No more than {MAX_MOTIFS} motifs may be submitted.",
            )
        if any(not motif or len(motif) > MAX_MOTIF_LENGTH for motif in motif_list):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Motifs must contain between 1 and 100 characters.",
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

    record_ids = [record.id for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Every FASTA sequence identifier must be unique.",
        )

    if len(records) > MAX_RECORDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"A maximum of {MAX_RECORDS} FASTA records is allowed.",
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

    if include_similarity and len(sequence_records) > MAX_ALIGNMENT_RECORDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Pairwise alignment is limited to "
                f"{MAX_ALIGNMENT_RECORDS} FASTA records per request."
            ),
        )

    domain_results = []
    if domain_file is not None:
        domain_content = await domain_file.read(MAX_UPLOAD_BYTES + 1)
        await domain_file.close()

        if len(domain_content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="HMMER domain table exceeds the 1 MiB limit.",
            )

        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                fasta_path = Path(temporary_directory) / "proteins.fasta"
                domain_path = Path(temporary_directory) / "domains.domtblout"
                fasta_path.write_text(fasta_text, encoding="utf-8")
                domain_path.write_bytes(domain_content)
                domain_results = analyze_protein_domains_fasta(
                    fasta_path,
                    domain_path,
                )
        except (OSError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Domain analysis failed: {exc}",
            ) from None

    secondary_structure_results = []
    if secondary_structure_assignments is not None:
        try:
            assignments_by_id = json.loads(secondary_structure_assignments)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Secondary-structure assignments must be valid JSON.",
            ) from None

        if not isinstance(assignments_by_id, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Secondary-structure assignments must be a JSON object.",
            )

        fasta_ids = {sequence_id for sequence_id, _ in sequence_records}
        assignment_ids = set(assignments_by_id)
        if fasta_ids != assignment_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "Secondary-structure assignment IDs must exactly match "
                    "the FASTA sequence IDs."
                ),
            )

        try:
            secondary_structure_results = [
                analyze_protein_secondary_structure(
                    sequence_id,
                    sequence,
                    assignments_by_id[sequence_id],
                )
                for sequence_id, sequence in sequence_records
            ]
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Secondary-structure analysis failed: {exc}",
            ) from None

    sequence_results = []
    for sequence_id, sequence in sequence_records:
        sequence_results.append(
            {
                **analyze_protein_sequence(sequence_id, sequence),
                "amino_acid_composition": calculate_amino_acid_composition(sequence),
                "amino_acid_frequencies": calculate_amino_acid_frequencies(sequence),
            }
        )

    property_results = []
    motif_results = []
    analysis_errors = []

    for sequence_id, sequence in sequence_records:
        if include_properties:
            try:
                property_results.append(
                    analyze_protein_properties(sequence_id, sequence)
                )
            except (TypeError, ValueError) as exc:
                analysis_errors.append(
                    {
                        "sequence_id": sequence_id,
                        "analysis": "properties",
                        "error": str(exc),
                    }
                )

        if motif_list:
            try:
                motif_results.append(
                    find_protein_motifs(sequence_id, sequence, motif_list)
                )
            except (TypeError, ValueError) as exc:
                analysis_errors.append(
                    {
                        "sequence_id": sequence_id,
                        "analysis": "motifs",
                        "error": str(exc),
                    }
                )

    alignment_results = []
    if include_similarity:
        for first, second in combinations(sequence_records, 2):
            try:
                alignment_results.append(
                    align_protein_sequences(
                        first[0],
                        first[1],
                        second[0],
                        second[1],
                        mode=alignment_mode,
                    )
                )
            except (TypeError, ValueError) as exc:
                analysis_errors.append(
                    {
                        "sequence_id": f"{first[0]}:{second[0]}",
                        "analysis": "similarity",
                        "error": str(exc),
                    }
                )

    return {
        "filename": file.filename,
        "record_count": len(sequence_records),
        "analyses": {
            "sequence": sequence_results,
            "properties": property_results,
            "motifs": motif_results,
            "similarity": alignment_results,
            "domains": domain_results,
            "secondary_structure": secondary_structure_results,
        },
        "analysis_errors": analysis_errors,
    }
