"""
Ep. 8 — Profundizando en Grounding
El contrato operacional del veredicto: schema explícito que Ep.7 consume.

Este módulo define la *interfaz* entre el verificador de Index-Aware
Retrieval y el generador de Trustworthy Generation. Sin un schema
estable, "qué pasa intacto / atenuado / descartado" es solo intención;
aquí lo convertimos en un objeto verificable, hasheable y auditable.

Convenciones heredadas (Ep.1-7, no se redefinen):
  - `[chunk:42]`           : ID público del chunk HIJO.
  - parent_id en metadata  : padre como chunk de primera clase.
  - chunk_size fijo = 256  : mean_std ≈ 0.09 en el proyecto-hilo.
  - parent-child 128+512   : ratio 1:4, s_parent = max(s_hijos).
  - versión propia del hijo: nunca heredar la del padre.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# --------------------------------------------------------------------------- #
# 1. Vocabulario del veredicto                                                 #
# --------------------------------------------------------------------------- #

class VerdictLabel(StrEnum):
    """Decisión final por *claim*, consumida por Ep. 7."""
    SUPPORTED  = "supported"   # pasa intacto al LLM
    ATTENUATED = "attenuated"  # pasa con prefijo `[chunk:X] no completamente verificado`
    REFUTED    = "refuted"     # bloqueado; se descarta del contexto
    UNVERIFIED = "unverified"  # sin evidencia suficiente; cae fuera del círculo


class ChunkRole(StrEnum):
    CHILD  = "child"   # lo que se indexa y recupera
    PARENT = "parent"  # lo que se devuelve cuando el hijo gana (small-to-big)


# --------------------------------------------------------------------------- #
# 2. Chunk anchor: el `chunk:42` que el usuario ve                             #
# --------------------------------------------------------------------------- #

class ChunkAnchor(BaseModel):
    """Identidad pública y trazabilidad de un chunk.

    Importante: el `chunk_id` es el del *hijo*. El padre aparece solo en
    `parent_id`. Nunca mezclamos `parent_id+offset` con `chunk_id` porque
    los anchored vs. no-anchored rompen el voto NLI.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(..., pattern=r"^chunk:[A-Za-z0-9_-]+$")
    parent_id: str | None = Field(default=None, pattern=r"^chunk:[A-Za-z0-9_-]+$")
    role: ChunkRole
    text: str = Field(..., min_length=1)
    char_span: tuple[int, int] = Field(..., description="(start, end) sobre el documento fuente")
    token_count: int = Field(..., ge=1, le=2048)
    version: str = Field(..., description="Versión del chunk HIJO; nunca la del padre.")
    embedding_frozen: bool = Field(default=True)
    reranker_frozen: bool = Field(default=True)


# --------------------------------------------------------------------------- #
# 3. Evidencia y voto NLI                                                      #
# --------------------------------------------------------------------------- #

class EvidenceVote(BaseModel):
    """Un voto NLI individual: premisa=evidencia, hipótesis=claim."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    nli_label: VerdictLabel       # entailment | neutral | contradiction
    nli_score: float = Field(..., ge=0.0, le=1.0)
    model_id: str                 # p.ej. "nli-deberta-v3-large@<hash>"

    @field_validator("nli_score")
    @classmethod
    def _score_strict(cls, v: float) -> float:
        # T_verif ≈ n_claims × n_evid × t_NLI: cada voto cuenta en presupuesto.
        if not 0.0 <= v <= 1.0:
            raise ValueError("nli_score fuera de rango; presupuesto NLI corrupto.")
        return round(v, 4)


class EvidenceBundle(BaseModel):
    """Síntesis de los votos para un chunk ancla."""

    model_config = ConfigDict(extra="forbid")

    anchor: ChunkAnchor
    votes: list[EvidenceVote] = Field(..., min_length=1, max_length=64)
    std_votes: float = Field(..., ge=0.0, description="std(vote_NLI); < 0.1 ⇒ veredicto estable")

    @model_validator(mode="after")
    def _stability_gate(self) -> "EvidenceBundle":
        # Métrica de éxito del Ep.6: std < 0.1 sobre 50-100 pares ground truth.
        # Aquí lo aplicamos por bundle: si std ≥ 0.1 el veredicto NO es estable
        # y Ep.7 debe tratarlo como no confiable.
        if self.std_votes >= 0.1:
            raise ValueError(
                f"veredicto inestable (std={self.std_votes:.3f} ≥ 0.1); "
                "reducir τ(q) o aumentar n_evid antes de entregar a Ep.7."
            )
        return self


# --------------------------------------------------------------------------- #
# 4. Veredicto por claim + contrato operacional                               #
# --------------------------------------------------------------------------- #

class ClaimVerdict(BaseModel):
    """Lo que Ep. 7 consume por afirmación."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str = Field(..., min_length=1)
    label: VerdictLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    bundles: list[EvidenceBundle] = Field(default_factory=list)
    parent_context: ChunkAnchor | None = Field(
        default=None,
        description="Padre small-to-big si fue devuelto; Ep.7 lo usa para matizar.",
    )

    @property
    def is_citable(self) -> bool:
        """Ep. 7 decide con esto qué pasa intacto al LLM."""
        return self.label in (VerdictLabel.SUPPORTED, VerdictLabel.ATTENUATED)


class GroundingContract(BaseModel):
    """El sobre que Index-Aware entrega a Trustworthy Generation.

    Es el *plano* de la interfaz: cualquier cambio de campos aquí rompe
    el contrato. Versionamos el schema para que Ep.7 valide compat.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0")
    produced_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    tau_query: float = Field(..., ge=0.0, le=1.0, description="τ(q) usado; congelado por query")
    child_chunk_size: int = Field(default=256, ge=128, le=512)
    parent_chunk_size: int = Field(default=512, ge=256, le=2048)
    ratio: tuple[int, int] = Field(default=(1, 4), description="child:parent; 1:4 ganador")
    claims: list[ClaimVerdict] = Field(..., min_length=1)

    # ---------------- helpers para Ep. 7 ---------------- #

    def attenuate(self, claim_id: str) -> ClaimVerdict:
        """Marca un claim para que Ep.7 lo prefije con `[chunk:X] no
        completamente verificado` antes de enviarlo al LLM."""
        cv = self._by_id(claim_id)
        if cv.label == VerdictLabel.SUPPORTED:
            cv = cv.model_copy(update={"label": VerdictLabel.ATTENUATED})
        return cv

    def discard(self, claim_id: str) -> None:
        """Saca un claim refutado del contrato; Ep.7 ya no lo verá."""
        self.claims = [c for c in self.claims if c.claim_id != claim_id]

    def canonical_hash(self) -> str:
        """Hash del contrato serializado canónicamente.
        Sirve para auditoría y para que Ep.7 detecte drift de schema."""
        payload = self.model_dump(mode="json")
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    # ---------------- interno ---------------- #

    def _by_id(self, claim_id: str) -> ClaimVerdict:
        for c in self.claims:
            if c.claim_id == claim_id:
                return c
        raise KeyError(f"claim_id={claim_id!r} no presente en el contrato")


# --------------------------------------------------------------------------- #
# 5. Demostración: construir un contrato y entregárselo a Ep.7                #
# --------------------------------------------------------------------------- #

def build_demo_contract() -> GroundingContract:
    """Arma un contrato mínimo válido para ilustrar la interfaz."""
    anchor = ChunkAnchor(
        chunk_id="chunk:42",
        parent_id="chunk:7",
        role=ChunkRole.CHILD,
        text="El proyecto-hilo fija chunk_size=256 con mean_std≈0.09.",
        char_span=(1024, 1098),
        token_count=18,
        version="2025-01-15",          # versión PROPIA del hijo
        embedding_frozen=True,
        reranker_frozen=True,
    )
    parent = anchor.model_copy(update={
        "chunk_id": "chunk:7",
        "parent_id": None,
        "role": ChunkRole.PARENT,
        "text": "...contexto parent 512 tok...",
        "token_count": 487,
    })

    bundle = EvidenceBundle(
        anchor=anchor,
        votes=[
            EvidenceVote(evidence_id="ev:1", nli_label=VerdictLabel.SUPPORTED,
                         nli_score=0.91, model_id="nli-deberta-v3-large@a1b2"),
            EvidenceVote(evidence_id="ev:2", nli_label=VerdictLabel.SUPPORTED,
                         nli_score=0.88, model_id="nli-deberta-v3-large@a1b2"),
        ],
        std_votes=0.021,               # < 0.1 ⇒ estable, apto para Ep.7
    )

    claim = ClaimVerdict(
        claim_id="c:001",
        claim_text="El chunk_size ganador del proyecto-hilo es 256.",
        label=VerdictLabel.SUPPORTED,
        confidence=0.89,
        bundles=[bundle],
        parent_context=parent,
    )

    return GroundingContract(
        tau_query=0.73,
        claims=[claim],
    )


if __name__ == "__main__":
    contract = build_demo_contract()
    print("schema_version :", contract.schema_version)
    print("tau(q)         :", contract.tau_query)
    print("chunk:42 citable:", contract.claims[0].is_citable)
    print("contract hash  :", contract.canonical_hash()[:16], "…")
    # Demostración del flujo hacia Ep. 7:
    #   intacto     -> label == SUPPORTED
    #   atenuado    -> contract.attenuate("c:001")
    #   descartado  -> contract.discard("c:001")