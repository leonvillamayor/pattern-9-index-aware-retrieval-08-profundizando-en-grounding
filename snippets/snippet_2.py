"""
Episodio 8 — Pattern 9: Index-Aware Retrieval
Profundizando en Grounding: Observabilidad y bucles de auto-corrección (Reflection)

Proyecto-hilo (retomado): Parent-Child 128+512 (ratio 1:4), τ(q) por hijos,
franja viable 256-512 tok. Contrato ya firmado en Ep. 6/7:
    VerifiedChunk(id, parent_id, label, score, freshness, ...)
Aquí añadimos el panel de instrumentos y el reflector que cierra el bucle.
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import sys
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Deque, Iterable

# ----------------------------------------------------------------------
# Recap (2-3 frases) — enlace con el cierre del Ep. 7
# ----------------------------------------------------------------------
RECAP = (
    "En el Ep. 7 cerramos el ciclo del embudo: el LLM consume el veredicto "
    "estable por chunk y decide — pieza a pieza — qué afirmación pasa intacta, "
    "cuál se atenúa con `[chunk:X] no completamente verificado` y cuál se "
    "descarta por estar STALE. Tener el contrato firmado no basta: ahora "
    "necesitamos un tablero de instrumentos que nos diga si esa firma se "
    "mantiene estable bajo carga real."
)

PUENTE_AWS = (
    "Cuando el reflector deja de proponer ajustes y las métricas se estabilizan, "
    "el siguiente paso (Ep. 9) es portar este lazo a AWS: OpenSearch para el "
    "índice jerárquico, Lambda para el verificador NLI y CloudWatch para el "
    "panel que aquí hemos prototipado en proceso."
)

# ----------------------------------------------------------------------
# Contrato — NO redefinimos la semántica ya enseñada, solo la reutilizamos
# ----------------------------------------------------------------------
VALID_LABELS = {"ENTAILMENT", "NEUTRAL", "CONTRADICTION"}


@dataclass(slots=True)
class VerifiedChunk:
    """Schema firmado en Ep. 6/7. Cada chunk viaja con su veredicto NLI."""

    id: str
    parent_id: str
    label: str
    score: float
    freshness: str  # ISO-8601, p.ej. "2025-01-15T10:00:00Z"
    text: str = ""
    tokens: int = 0


# ----------------------------------------------------------------------
# Observabilidad — logging estructurado + métricas in-memory
# ----------------------------------------------------------------------
logger = logging.getLogger("grounding")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    stream=sys.stdout,
)


@dataclass
class GroundingMetrics:
    """Panel mínimo viable. En prod -> Prometheus / CloudWatch."""

    n_verified: int = 0
    n_stale: int = 0
    n_contradiction: int = 0
    n_neutral: int = 0
    n_entailment: int = 0
    latencies_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=512))
    nli_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=512))

    # std(vote_NLI(p)) — nuestra métrica de éxito canónica
    per_parent_score_std: dict[str, Deque[float]] = field(default_factory=dict)

    def observe(self, chunk: VerifiedChunk, latency_ms: float) -> None:
        self.n_verified += 1
        if chunk.label == "CONTRADICTION" and chunk.freshness.endswith("Z") is False:
            # Marca blanda: parent contradice versión vigente
            self.n_stale += 1
        bucket = self.per_parent_score_std.setdefault(chunk.parent_id, deque(maxlen=64))
        bucket.append(chunk.score)
        self.nli_scores.append(chunk.score)
        self.latencies_ms.append(latency_ms)
        if chunk.label in VALID_LABELS:
            setattr(self, f"n_{chunk.label.lower()}", getattr(self, f"n_{chunk.label.lower()}") + 1)

    def snapshot(self) -> dict:
        std_global = statistics.pstdev(self.nli_scores) if len(self.nli_scores) > 1 else 0.0
        p95_lat = (
            sorted(self.latencies_ms)[int(0.95 * len(self.latencies_ms))]
            if self.latencies_ms
            else 0.0
        )
        return {
            "n_verified": self.n_verified,
            "label_mix": {
                "ENTAILMENT": self.n_entailment,
                "NEUTRAL": self.n_neutral,
                "CONTRADICTION": self.n_contradiction,
                "STALE_flag": self.n_stale,
            },
            "nli_score_std_global": round(std_global, 4),
            "p95_latency_ms": round(p95_lat, 2),
            "n_parents_seen": len(self.per_parent_score_std),
        }


# ----------------------------------------------------------------------
# Motor NLI — stub asíncrono. En prod: CrossEncoder / Bedrock / SageMaker
# ----------------------------------------------------------------------
class NLIEngine:
    """Simula latencia y voto NLI. La API real es async y remota."""

    def __init__(self, base_latency_ms: float = 35.0) -> None:
        self.base_latency_ms = base_latency_ms

    async def verify(self, claim: str, evidence: str) -> tuple[str, float]:
        # Simulación determinista pero ruidosa para que el reflector tenga trabajo.
        await asyncio.sleep(self.base_latency_ms / 1000)
        s = (hash(claim + evidence) % 1000) / 1000.0
        if s > 0.75:
            return "ENTAILMENT", 0.6 + s / 4
        if s > 0.35:
            return "NEUTRAL", 0.4 + s / 3
        return "CONTRADICTION", 0.3 + s / 2


# ----------------------------------------------------------------------
# Reflector — cierra el bucle de auto-corrección
# ----------------------------------------------------------------------
@dataclass
class ReflectionVerdict:
    stable: bool
    reason: str
    proposed_action: str | None = None


class Reflector:
    """
    Aplica la métrica de éxito canónica: std(vote_NLI(p)) < 0.1
    sobre 50-100 pares ground truth. Si se degrada, propone acciones.
    """

    def __init__(
        self,
        std_threshold: float = 0.1,
        min_samples_per_parent: int = 5,
        stale_ratio_threshold: float = 0.05,
    ) -> None:
        self.std_threshold = std_threshold
        self.min_samples = min_samples_per_parent
        self.stale_ratio_threshold = stale_ratio_threshold

    def evaluate(self, metrics: GroundingMetrics) -> ReflectionVerdict:
        # 1) std por padre (goldilocks: solo miramos padres con suficientes hijos)
        unstable_parents: list[str] = []
        for pid, scores in metrics.per_parent_score_std.items():
            if len(scores) < self.min_samples:
                continue
            std = statistics.pstdev(scores)
            if std >= self.std_threshold:
                unstable_parents.append(pid)

        # 2) ratio STALE global
        stale_ratio = (
            metrics.n_stale / metrics.n_verified if metrics.n_verified else 0.0
        )

        if unstable_parents and stale_ratio > self.stale_ratio_threshold:
            return ReflectionVerdict(
                stable=False,
                reason=(
                    f"{len(unstable_parents)} padres con std≥{self.std_threshold} "
                    f"y stale_ratio={stale_ratio:.2%}"
                ),
                proposed_action="rebuild_parent_child_index_and_reverify",
            )
        if unstable_parents:
            return ReflectionVerdict(
                stable=False,
                reason=f"{len(unstable_parents)} padres inestables",
                proposed_action="rerank_with_dedicated_nli_pass",
            )
        if stale_ratio > self.stale_ratio_threshold:
            return ReflectionVerdict(
                stable=False,
                reason=f"stale_ratio={stale_ratio:.2%} > umbral",
                proposed_action="reindex_fresh_evidence",
            )
        return ReflectionVerdict(stable=True, reason="OK")


# ----------------------------------------------------------------------
# Tubería — index-aware + verificación + observación + reflexión
# ----------------------------------------------------------------------
Pipeline = Callable[[str, int], Awaitable[list[VerifiedChunk]]]


def build_pipeline(
    metrics: GroundingMetrics,
    nli: NLIEngine,
    parent_id_of: Callable[[str], str],
    freshness_of: Callable[[str], str],
    k: int = 8,
) -> Pipeline:
    """
    Compone retrieval (simulado) + verificación + observación.
    El retrieval real vive en el Ep. 5; aquí solo ejercitamos el lazo.
    """

    async def fetch_candidates(query: str, top_k: int) -> list[tuple[str, str]]:
        # Placeholder: en prod -> OpenSearch / pgvector / Bedrock Retrieve.
        # Devuelve pares (chunk_id, texto_evidencia) coherentes con la query.
        await asyncio.sleep(0.005)
        return [(uuid.uuid4().hex[:8], f"evidencia de {query} #{i}") for i in range(top_k)]

    async def run(query: str, top_k: int = k) -> list[VerifiedChunk]:
        cands = await fetch_candidates(query, top_k)
        out: list[VerifiedChunk] = []
        for cid, ev in cands:
            t0 = time.perf_counter()
            label, score = await nli.verify(query, ev)
            dt_ms = (time.perf_counter() - t0) * 1000
            chunk = VerifiedChunk(
                id=cid,
                parent_id=parent_id_of(cid),
                label=label,
                score=score,
                freshness=freshness_of(cid),
                text=ev,
                tokens=len(ev.split()),
            )
            metrics.observe(chunk, dt_ms)
            out.append(chunk)
        return out

    return run


# ----------------------------------------------------------------------
# Demo del episodio
# ----------------------------------------------------------------------
async def episode_8_demo() -> None:
    logger.info("RECAP: %s", RECAP)

    metrics = GroundingMetrics()
    nli = NLIEngine(base_latency_ms=20.0)
    reflector = Reflector(std_threshold=0.1)

    # Metadata helpers (simulan índice parent-child 128+512 ya montado).
    parent_index = {f"c{i}": f"p{i // 4}" for i in range(64)}
    freshness_index = {f"c{i}": "2025-01-15T10:00:00Z" for i in range(64)}
    # Inyectamos 6 chunks STALE para que el reflector tenga algo que decir.
    for i in (5, 12, 19, 27, 33, 41):
        freshness_index[f"c{i}"] = "2024-08-01T10:00:00Z"

    pipeline = build_pipeline(
        metrics=metrics,
        nli=nli,
        parent_id_of=lambda cid: parent_index.get(cid, "p?"),
        freshness_of=lambda cid: freshness_index.get(cid, "1970-01-01T00:00:00Z"),
        k=8,
    )

    queries = [
        "¿Cuál es el plazo de prescripción de la deuda X?",
        "¿Qué jurisdicciones aplican al contrato Y?",
        "¿Cuál es el límite de responsabilidad Z?",
        "¿Qué cláusulas de fuerza mayor están vigentes?",
    ]

    # Varias rondas: dejamos que las métricas acumulen muestras suficientes.
    for round_idx in range(3):
        for q in queries:
            await pipeline(q, top_k=8)
        verdict = reflector.evaluate(metrics)
        logger.info(
            "round=%d snapshot=%s",
            round_idx,
            metrics.snapshot(),
        )
        logger.info(
            "round=%d reflection stable=%s reason=%s action=%s",
            round_idx,
            verdict.stable,
            verdict.reason,
            verdict.proposed_action or "—",
        )
        if verdict.stable:
            break
        # Bucle de auto-corrección: aplicamos la acción propuesta.
        if verdict.proposed_action == "reindex_fresh_evidence":
            # Acción barata: marcamos como fresh los chunks viejos.
            for cid in list(freshness_index.keys()):
                freshness_index[cid] = "2025-01-15T10:00:00Z"

    logger.info("PUENTE: %s", PUENTE_AWS)


if __name__ == "__main__":
    asyncio.run(episode_8_demo())