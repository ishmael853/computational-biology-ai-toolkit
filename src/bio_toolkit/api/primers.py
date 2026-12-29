"""REST API for DNA primer design."""

from fastapi import APIRouter, Depends, HTTPException, status

from bio_toolkit.api.dependencies import require_roles
from bio_toolkit.api.schemas import PrimerDesignRequest
from bio_toolkit.persistence.models import User
from bio_toolkit.primer_analyzer import design_primers

router = APIRouter(prefix="/api/v1/primers", tags=["primer design"])


@router.post("/design")
def design_primer_pairs(
    request: PrimerDesignRequest,
    user: User = Depends(require_roles("admin", "researcher")),
) -> dict:
    """Design compatible forward and reverse primers for a DNA template."""
    del user

    try:
        results = design_primers(
            template=request.template,
            min_length=request.min_length,
            max_length=request.max_length,
            min_gc=request.min_gc,
            max_gc=request.max_gc,
            min_tm=request.min_tm,
            max_tm=request.max_tm,
            min_amplicon_size=request.min_amplicon_size,
            max_amplicon_size=request.max_amplicon_size,
            max_results=request.max_results,
        )
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from None

    return {
        "template_length": len(request.template.strip()),
        "primer_pair_count": len(results),
        "primer_pairs": results,
    }
