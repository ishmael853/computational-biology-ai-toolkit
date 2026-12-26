from collections.abc import Iterable

from Bio import Restriction
from Bio.Restriction import Restriction_Dictionary
from Bio.Seq import Seq

VALID_DNA_BASES = frozenset("ACGT")


def _normalize_sequence(sequence: str | Seq) -> str:
    """Validate and normalize an unambiguous DNA sequence."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(normalized) - VALID_DNA_BASES
    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    return normalized


def _normalize_enzymes(
    enzymes: str | Iterable[str],
) -> list:
    """Resolve enzyme names using Biopython's restriction database."""
    if isinstance(enzymes, str):
        names = [enzymes]
    elif isinstance(enzymes, Iterable):
        names = list(enzymes)
    else:
        raise TypeError("enzymes must be a string or an iterable of strings.")

    if not names:
        raise ValueError("At least one restriction enzyme must be provided.")

    normalized = []

    for name in names:
        if not isinstance(name, str):
            raise TypeError("Every enzyme name must be a string.")

        name = name.strip()

        if not name:
            raise ValueError("Enzyme names cannot be empty.")

        if name not in Restriction_Dictionary.rest_dict:
            raise ValueError(f"Unknown restriction enzyme: {name}")

        enzyme = getattr(Restriction, name, None)

        if enzyme is None:
            raise ValueError(f"Unknown restriction enzyme: {name}")

        if enzyme not in normalized:
            normalized.append(enzyme)

    return normalized


def _find_cuts(sequence: str, enzymes: list, circular: bool) -> list[dict]:
    """Find recognition sites and strand-specific cleavage positions."""
    seq = Seq(sequence)
    sites = []

    for enzyme in enzymes:
        positions = enzyme.search(seq, linear=not circular)

        for cut_position in positions:
            recognition_length = len(enzyme.site)

            if enzyme.is_palindromic():
                start = cut_position - enzyme.fst5
            else:
                start = cut_position - enzyme.fst5

            if circular:
                start = ((start - 1) % len(sequence)) + 1

            end = start + recognition_length - 1

            if circular and end > len(sequence):
                end = ((end - 1) % len(sequence)) + 1

            cut_top = cut_position
            cut_bottom = cut_position + enzyme.fst3 - enzyme.fst5

            sites.append(
                {
                    "enzyme": str(enzyme),
                    "recognition_site": enzyme.site,
                    "start": start,
                    "end": end,
                    "cut_positions": [cut_top, cut_bottom],
                    "overhang": enzyme.ovhg,
                    "overhang_sequence": enzyme.ovhgseq,
                    "is_blunt": enzyme.is_blunt(),
                }
            )

    return sorted(
        sites,
        key=lambda item: (
            item["start"],
            item["enzyme"],
            item["cut_positions"],
        ),
    )


def find_restriction_sites(
    sequence: str | Seq,
    enzymes: str | Iterable[str],
    circular: bool = False,
) -> list[dict]:
    """
    Find restriction enzyme recognition sites and cleavage positions.

    Recognition-site coordinates are 1-based. Cleavage positions follow
    Biopython's convention: the number of bases before each cut.
    """
    if not isinstance(circular, bool):
        raise TypeError("circular must be a boolean.")

    normalized_sequence = _normalize_sequence(sequence)
    normalized_enzymes = _normalize_enzymes(enzymes)

    return _find_cuts(normalized_sequence, normalized_enzymes, circular)


def _fragment_boundaries(length: int, cuts: list[int], circular: bool) -> list[int]:
    """Build sequence slicing boundaries from cleavage positions."""
    valid_cuts = sorted({cut for cut in cuts if 0 < cut < length})

    if circular:
        return valid_cuts

    return [0, *valid_cuts, length]


def simulate_restriction_digest(
    sequence: str | Seq,
    enzymes: str | Iterable[str],
    circular: bool = False,
) -> dict:
    """Simulate a restriction digest and report fragment sizes."""
    if not isinstance(circular, bool):
        raise TypeError("circular must be a boolean.")

    normalized_sequence = _normalize_sequence(sequence)
    normalized_enzymes = _normalize_enzymes(enzymes)
    sites = _find_cuts(normalized_sequence, normalized_enzymes, circular)

    cuts = [site["cut_positions"][0] for site in sites]
    boundaries = _fragment_boundaries(len(normalized_sequence), cuts, circular)

    if circular:
        if not boundaries:
            fragment_sizes = [len(normalized_sequence)]
        else:
            fragment_sizes = [
                boundaries[index + 1] - boundaries[index]
                for index in range(len(boundaries) - 1)
            ]
            fragment_sizes.append(
                len(normalized_sequence) - boundaries[-1] + boundaries[0]
            )
    else:
        fragment_sizes = [
            boundaries[index + 1] - boundaries[index]
            for index in range(len(boundaries) - 1)
        ]

    return {
        "sequence_length": len(normalized_sequence),
        "enzymes": [str(enzyme) for enzyme in normalized_enzymes],
        "circular": circular,
        "sites": sites,
        "fragment_sizes": fragment_sizes,
        "total_length": sum(fragment_sizes),
        "fragment_count": len(fragment_sizes),
    }


def calculate_restriction_fragments(
    sequence: str | Seq,
    enzymes: str | Iterable[str],
    circular: bool = False,
) -> list[dict]:
    """Return restriction digest fragments with their sequences and lengths."""
    normalized_sequence = _normalize_sequence(sequence)
    digest = simulate_restriction_digest(
        normalized_sequence,
        enzymes,
        circular=circular,
    )

    cuts = sorted(
        {
            site["cut_positions"][0]
            for site in digest["sites"]
            if 0 < site["cut_positions"][0] < len(normalized_sequence)
        }
    )

    if circular and cuts:
        boundaries = cuts
        raw_fragments = [
            normalized_sequence[boundaries[index] : boundaries[index + 1]]
            for index in range(len(boundaries) - 1)
        ]
        raw_fragments.append(
            normalized_sequence[boundaries[-1] :] + normalized_sequence[: boundaries[0]]
        )
    elif circular:
        raw_fragments = [normalized_sequence]
    else:
        boundaries = [0, *cuts, len(normalized_sequence)]
        raw_fragments = [
            normalized_sequence[boundaries[index] : boundaries[index + 1]]
            for index in range(len(boundaries) - 1)
        ]

    fragments = [
        {
            "sequence": fragment,
            "length": len(fragment),
        }
        for fragment in raw_fragments
    ]

    return fragments
