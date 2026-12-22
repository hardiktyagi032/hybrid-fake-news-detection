"""Integration point for the SEPARATE DeBERTa NLI module (owned by another developer).

This package does NOT implement NLI. It defines what it will send and what it expects back, and
validates the answer. Until the NLI owner confirms the real interface, wire it in by writing a
small class that satisfies :class:`NLIVerifier` (see README, "NLI integration").

Assumed contract (TO BE CONFIRMED with the NLI developer)
---------------------------------------------------------
    verifier.verify(pairs: Sequence[NLIPair]) -> Sequence[NLIOutput | dict]

* one output per input pair, in the SAME ORDER;
* ``label`` is one of Supported / Contradicted / Unknown (common synonyms such as
  entailment / contradiction / neutral are mapped; anything else is rejected, never guessed);
* ``scores`` optional ``{label_name: float}``; ``claim_id`` / ``evidence_id`` optional echo
  (checked against the request when present).
"""
from __future__ import annotations

from typing import Any, List, Protocol, Sequence, runtime_checkable

from .exceptions import NLIError
from .schemas import NLIOutput, NLIPair, NLIResult

_LABELS = {
    "supported": "Supported", "support": "Supported", "supports": "Supported", "entailment": "Supported",
    "entailed": "Supported", "entails": "Supported",
    "contradicted": "Contradicted", "contradict": "Contradicted", "contradicts": "Contradicted",
    "contradiction": "Contradicted", "refuted": "Contradicted", "refutes": "Contradicted",
    "unknown": "Unknown", "neutral": "Unknown", "insufficient": "Unknown", "insufficient evidence": "Unknown",
    "not enough info": "Unknown", "not_enough_info": "Unknown", "nei": "Unknown", "unverified": "Unknown",
}


@runtime_checkable
class NLIVerifier(Protocol):
    name: str

    def verify(self, pairs: Sequence[NLIPair]) -> Sequence[Any]:
        """Return one NLI output per pair, in order."""


def normalize_label(label: Any) -> str:
    key = str(label).strip().lower().replace("-", " ")
    if key not in _LABELS:
        raise NLIError(f"unrecognised NLI label: {str(label)[:40]!r}")
    return _LABELS[key]


class NLIAdapter:
    """Calls a verifier and returns validated :class:`NLIResult`s aligned with the input pairs."""

    def __init__(self, verifier: NLIVerifier):
        if not hasattr(verifier, "verify"):
            raise NLIError("verifier must provide verify(pairs)")
        self.verifier = verifier
        self.name = getattr(verifier, "name", type(verifier).__name__)

    def verify(self, pairs: Sequence[NLIPair]) -> List[NLIResult]:
        if not pairs:
            return []
        try:
            raw = list(self.verifier.verify(list(pairs)))
        except NLIError:
            raise
        except Exception as exc:
            raise NLIError(f"NLI verifier failed: {type(exc).__name__}") from exc
        if len(raw) != len(pairs):
            raise NLIError(f"NLI verifier returned {len(raw)} results for {len(pairs)} pairs")
        results = []
        for pair, item in zip(pairs, raw):
            try:
                out = item if isinstance(item, NLIOutput) else NLIOutput.model_validate(item)
            except Exception as exc:
                raise NLIError("NLI output does not match the expected schema") from exc
            for field, expected in (("claim_id", pair.claim_id), ("evidence_id", pair.evidence_id)):
                got = getattr(out, field)
                if got is not None and got != expected:
                    raise NLIError(f"NLI output {field} mismatch (got {got!r}, expected {expected!r})")
            results.append(NLIResult(label=normalize_label(out.label), scores=out.scores, verifier=self.name))
        return results
