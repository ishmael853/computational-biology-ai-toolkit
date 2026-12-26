import math
from pathlib import Path

from Bio import SearchIO, SeqIO

HMMER_DOMTAB_FORMAT = "hmmscan3-domtab"


def _validate_evalue_threshold(evalue_threshold: float) -> None:
    """Validate the independent domain E-value threshold."""
    if (
        isinstance(evalue_threshold, bool)
        or not isinstance(evalue_threshold, (int, float))
        or not math.isfinite(evalue_threshold)
        or evalue_threshold < 0
    ):
        raise ValueError("evalue_threshold must be a finite non-negative number.")


def _validate_query_result(query_result) -> tuple[str, int]:
    """Validate a HMMER query result and return its ID and sequence length."""
    sequence_id = getattr(query_result, "id", None)
    protein_length = getattr(query_result, "seq_len", None)

    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("HMMER query must have a non-empty sequence ID.")

    if (
        isinstance(protein_length, bool)
        or not isinstance(protein_length, int)
        or protein_length <= 0
    ):
        raise ValueError("HMMER query must have a positive sequence length.")

    return sequence_id, protein_length


def _analyze_domain_hit(
    hit, protein_length: int, evalue_threshold: float
) -> list[dict]:
    """Extract qualifying domain annotations from a HMMER hit."""
    annotations = []

    for hsp in hit.hsps:
        evalue = hsp.evalue

        if not math.isfinite(evalue) or evalue < 0:
            raise ValueError("Domain E-value must be finite and non-negative.")

        if evalue > evalue_threshold:
            continue

        domain_length = hit.seq_len
        query_start = hsp.query_start
        query_end = hsp.query_end
        hmm_start = hsp.hit_start
        hmm_end = hsp.hit_end

        if not isinstance(domain_length, int) or domain_length <= 0:
            raise ValueError("HMM profile length must be a positive integer.")

        if not (0 <= query_start < query_end <= protein_length):
            raise ValueError("Invalid protein alignment coordinates.")

        if not (0 <= hmm_start < hmm_end <= domain_length):
            raise ValueError("Invalid HMM profile coordinates.")

        conditional_evalue = hsp.evalue_cond
        bitscore = hsp.bitscore

        if (
            not math.isfinite(conditional_evalue)
            or conditional_evalue < 0
            or not math.isfinite(bitscore)
        ):
            raise ValueError("Domain statistics must contain finite valid values.")

        sequence_span = query_end - query_start
        domain_span = hmm_end - hmm_start

        annotations.append(
            {
                "domain_id": hit.id,
                "domain_accession": hit.accession or None,
                "description": hit.description,
                "domain_index": hsp.domain_index,
                "start": query_start + 1,
                "end": query_end,
                "hmm_start": hmm_start + 1,
                "hmm_end": hmm_end,
                "domain_length": domain_length,
                "protein_length": protein_length,
                "evalue": evalue,
                "conditional_evalue": conditional_evalue,
                "bitscore": round(bitscore, 4),
                "sequence_coverage": round(
                    sequence_span / protein_length * 100,
                    4,
                ),
                "domain_coverage": round(
                    domain_span / domain_length * 100,
                    4,
                ),
                "overlaps": False,
            }
        )

    return annotations


def analyze_protein_domains(
    query_result,
    evalue_threshold: float = 1e-5,
) -> dict:
    """
    Analyze domain annotations from one HMMER QueryResult.

    Protein and HMM coordinates are returned as 1-based inclusive positions.
    Sequence coverage measures the fraction of the protein covered by the
    alignment. Domain coverage measures the fraction of the HMM profile covered.
    Filtering uses the independent domain E-value.
    """
    _validate_evalue_threshold(evalue_threshold)
    sequence_id, protein_length = _validate_query_result(query_result)

    domains = []

    for hit in query_result:
        domains.extend(_analyze_domain_hit(hit, protein_length, evalue_threshold))

    domains.sort(
        key=lambda domain: (
            domain["start"],
            domain["end"],
            domain["domain_id"],
            domain["evalue"],
        )
    )

    for index, domain in enumerate(domains):
        domain["overlaps"] = any(
            domain["start"] <= other["end"] and other["start"] <= domain["end"]
            for other_index, other in enumerate(domains)
            if index != other_index
        )

    return {
        "sequence_id": sequence_id,
        "protein_length": protein_length,
        "domain_count": len(domains),
        "domains": domains,
    }


def analyze_protein_domains_domtblout(
    file_path: str | Path,
    evalue_threshold: float = 1e-5,
) -> list[dict]:
    """Parse and analyze protein domain annotations from hmmscan domtblout."""
    _validate_evalue_threshold(evalue_threshold)

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"HMMER domain table not found: {path}")

    parser = iter(SearchIO.parse(path, HMMER_DOMTAB_FORMAT))
    query_results = []

    while True:
        try:
            query_result = next(parser)
        except StopIteration:
            break
        except (AssertionError, IndexError, ValueError) as error:
            raise ValueError(f"Malformed HMMER domain table: {path}") from error

        query_results.append(query_result)

    return [
        analyze_protein_domains(query_result, evalue_threshold)
        for query_result in query_results
    ]


def analyze_protein_domains_fasta(
    fasta_path: str | Path,
    domtblout_path: str | Path,
    evalue_threshold: float = 1e-5,
) -> list[dict]:
    """
    Associate HMMER domain annotations with FASTA protein records.

    FASTA records without qualifying domain matches are included with an
    empty domain list. Query IDs and sequence lengths must match HMMER results.
    """
    _validate_evalue_threshold(evalue_threshold)

    fasta_file = Path(fasta_path)

    if not fasta_file.is_file():
        raise FileNotFoundError(f"Protein FASTA file not found: {fasta_file}")

    records = list(SeqIO.parse(fasta_file, "fasta"))

    if not records:
        raise ValueError("Protein FASTA file contains no sequences.")

    fasta_records = {}

    for record in records:
        if not record.id.strip():
            raise ValueError("FASTA records must have non-empty sequence IDs.")

        if record.id in fasta_records:
            raise ValueError(f"Duplicate FASTA sequence ID: {record.id}")

        if len(record.seq) == 0:
            raise ValueError(f"FASTA sequence cannot be empty: {record.id}")

        fasta_records[record.id] = len(record.seq)

    annotations = analyze_protein_domains_domtblout(
        domtblout_path,
        evalue_threshold,
    )

    annotation_by_id = {}

    for annotation in annotations:
        sequence_id = annotation["sequence_id"]

        if sequence_id in annotation_by_id:
            raise ValueError(f"Duplicate HMMER query sequence ID: {sequence_id}")

        annotation_by_id[sequence_id] = annotation

    unknown_ids = set(annotation_by_id) - set(fasta_records)

    if unknown_ids:
        raise ValueError(
            "HMMER results contain sequence IDs absent from FASTA: "
            f"{', '.join(sorted(unknown_ids))}"
        )

    results = []

    for record_id, protein_length in fasta_records.items():
        matched_annotation = annotation_by_id.get(record_id)

        if matched_annotation is not None:
            if matched_annotation["protein_length"] != protein_length:
                raise ValueError(
                    f"Sequence length mismatch for {record_id}: "
                    f"FASTA has {protein_length}, "
                    f"HMMER reports {matched_annotation['protein_length']}."
                )
            results.append(matched_annotation)
        else:
            results.append(
                {
                    "sequence_id": record_id,
                    "protein_length": protein_length,
                    "domain_count": 0,
                    "domains": [],
                }
            )

    return results
