import re
import time
from typing import Any

from django.db import transaction
from django.db.models import Count, F, OuterRef, Prefetch, Subquery
from django.utils import timezone

from .models import AgentRun, AgentStep, Ticket

MAX_AGENT_STEPS = 12
DEFAULT_MODEL_NAME = "gpt-4o-mini"
DEFAULT_PROMPT_VERSION = "v1"


class TicketAlreadyProcessingError(Exception):
    """Levée lorsqu'une exécution d'agent est déjà en cours sur le ticket."""


class ToolExecutionError(Exception):
    """Levée lorsqu'un outil échoue ou reçoit des paramètres invalides."""


class MaxStepsExceededError(Exception):
    """Levée lorsque l'agent dépasse le nombre maximal d'étapes autorisées."""


# ---------------------------------------------------------------------------
# 1. Requêtes ORM & transactions courtes
# ---------------------------------------------------------------------------

def list_active_tickets_with_telemetry():
    """Liste les tickets actifs avec leur dernier run et le nombre total d'étapes."""
    steps_prefetch = Prefetch(
        "steps",
        queryset=AgentStep.objects.order_by("step_number", "id"),
    )
    runs_prefetch = Prefetch(
        "runs",
        queryset=AgentRun.objects.order_by("-created_at", "-id").prefetch_related(steps_prefetch),
        to_attr="ordered_runs",
    )
    latest_run_status = Subquery(
        AgentRun.objects.filter(ticket=OuterRef("pk"))
        .order_by("-created_at", "-id")
        .values("status")[:1]
    )

    return (
        Ticket.objects.filter(status__in=[Ticket.Status.PENDING, Ticket.Status.RUNNING])
        .select_related("owner")
        .prefetch_related(runs_prefetch)
        .annotate(
            latest_run_status=latest_run_status,
            steps_count=Count("runs__steps", distinct=True),
        )
    )


def start_agent_run(
    ticket_id: int,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[Ticket, AgentRun]:
    """Verrouille le ticket brièvement, passe son statut en running et crée un AgentRun."""
    now = timezone.now()
    with transaction.atomic():
        ticket = Ticket.objects.select_for_update().select_related("owner").get(pk=ticket_id)

        if ticket.status == Ticket.Status.RUNNING:
            raise TicketAlreadyProcessingError(
                f"Le ticket #{ticket.pk} est déjà en cours de traitement."
            )

        ticket.status = Ticket.Status.RUNNING
        ticket.save(update_fields=["status", "updated_at"])

        run = AgentRun.objects.create(
            ticket=ticket,
            model_name=model_name,
            prompt_version=prompt_version,
            status=AgentRun.Status.RUNNING,
            started_at=now,
        )

    return ticket, run


def _record_step(
    run: AgentRun,
    *,
    step_number: int,
    step_type: str,
    tool_name: str = "",
    input_payload: dict[str, Any] | None = None,
    output_payload: dict[str, Any] | None = None,
    tokens_delta: int = 0,
) -> AgentStep:
    """Enregistre une étape d'agent de façon atomique et met à jour le compteur de tokens."""
    with transaction.atomic():
        step = AgentStep.objects.create(
            run=run,
            step_number=step_number,
            step_type=step_type,
            tool_name=tool_name,
            input_payload=input_payload or {},
            output_payload=output_payload or {},
        )
        if tokens_delta > 0:
            AgentRun.objects.filter(pk=run.pk).update(
                tokens_used=F("tokens_used") + tokens_delta
            )
    return step


def _finalize_run(
    ticket: Ticket,
    run: AgentRun,
    *,
    success: bool,
    started_monotonic: float,
    suggested_priority: str | None = None,
    error_message: str = "",
) -> AgentRun:
    """Clôture l'AgentRun et met à jour l'état final du Ticket."""
    elapsed_ms = int((time.monotonic() - started_monotonic) * 1000)
    finished_at = timezone.now()

    with transaction.atomic():
        locked_ticket = Ticket.objects.select_for_update().get(pk=ticket.pk)
        locked_run = AgentRun.objects.select_for_update().get(pk=run.pk)

        if success:
            locked_run.status = AgentRun.Status.COMPLETED
            locked_run.error_message = ""
            locked_ticket.status = Ticket.Status.COMPLETED
            if suggested_priority in dict(Ticket.Priority.choices):
                locked_ticket.priority = suggested_priority
            locked_ticket.save(update_fields=["status", "priority", "updated_at"])
        else:
            locked_run.status = AgentRun.Status.FAILED
            locked_run.error_message = error_message[:2000]
            locked_ticket.status = Ticket.Status.FAILED
            locked_ticket.save(update_fields=["status", "updated_at"])

        locked_run.latency_ms = elapsed_ms
        locked_run.finished_at = finished_at
        locked_run.save(
            update_fields=["status", "error_message", "latency_ms", "finished_at"]
        )

    return locked_run


# ---------------------------------------------------------------------------
# 2. Outils simulés (mock tools) avec validation
# ---------------------------------------------------------------------------

def get_order_status(order_id: str) -> dict[str, Any]:
    """Simule la consultation de l'état d'une commande externe."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ToolExecutionError("Paramètre 'order_id' invalide ou manquant.")

    cleaned_id = order_id.strip()
    if cleaned_id.upper() == "FAIL":
        raise ToolExecutionError("Service commande indisponible (simulation d'erreur).")

    time.sleep(0.05)
    return {
        "order_id": cleaned_id,
        "delivery_status": "delayed",
        "carrier": "ChronoExpress",
        "eta_days": 2,
    }


def get_customer_history(customer_id: int) -> dict[str, Any]:
    """Simule la récupération de l'historique d'un client."""
    if not isinstance(customer_id, int) or customer_id <= 0:
        raise ToolExecutionError("Paramètre 'customer_id' doit être un entier positif.")

    time.sleep(0.05)
    return {
        "customer_id": customer_id,
        "tier": "vip" if customer_id % 2 == 0 else "standard",
        "open_tickets_count": 1,
        "past_refunds": 0,
    }


TOOLS_REGISTRY = {
    "get_order_status": get_order_status,
    "get_customer_history": get_customer_history,
}


# ---------------------------------------------------------------------------
# 3. Boucle d'exécution bornée de l'agent
# ---------------------------------------------------------------------------

def _plan_next_action(
    ticket: Ticket,
    iteration: int,
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Simule la décision du LLM à l'itération courante."""
    time.sleep(0.05)

    # Recherche un numéro de commande du type #1042 ou commande 1042
    order_match = re.search(r"#?(\d{3,})", f"{ticket.title} {ticket.description}")
    has_order_lookup = any(obs.get("tool") == "get_order_status" for obs in observations)
    has_customer_lookup = any(obs.get("tool") == "get_customer_history" for obs in observations)

    if order_match and not has_order_lookup:
        return {
            "thought": "Un identifiant de commande est détecté ; je vérifie son statut.",
            "action": "tool_call",
            "tool_name": "get_order_status",
            "arguments": {"order_id": order_match.group(1)},
            "tokens": 120,
        }

    if not has_customer_lookup:
        return {
            "thought": "Je vérifie l'historique du client pour évaluer l'impact.",
            "action": "tool_call",
            "tool_name": "get_customer_history",
            "arguments": {"customer_id": ticket.owner_id},
            "tokens": 110,
        }

    text_lower = f"{ticket.title} {ticket.description}".lower()
    if "urgent" in text_lower or "facturation" in text_lower or "doublé" in text_lower:
        priority = Ticket.Priority.URGENT
    elif "retard" in text_lower or "transit" in text_lower or "non reçue" in text_lower:
        priority = Ticket.Priority.HIGH
    else:
        priority = ticket.priority

    return {
        "thought": "Toutes les informations utiles sont collectées ; je produis le diagnostic final.",
        "action": "final_answer",
        "output": {
            "recommended_priority": priority,
            "summary": f"Ticket '{ticket.title}' analysé après {len(observations)} observation(s).",
            "observations_count": len(observations),
        },
        "tokens": 140,
    }


def run_triage_agent(
    ticket: Ticket,
    run: AgentRun,
    *,
    max_steps: int = MAX_AGENT_STEPS,
) -> AgentRun:
    """Exécute la boucle d'agent de manière bornée et trace chaque étape en base."""
    started_monotonic = time.monotonic()
    step_counter = 0
    observations: list[dict[str, Any]] = []

    try:
        for iteration in range(1, max_steps + 1):
            decision = _plan_next_action(ticket, iteration, observations)

            step_counter += 1
            _record_step(
                run,
                step_number=step_counter,
                step_type=AgentStep.StepType.THOUGHT,
                input_payload={"iteration": iteration},
                output_payload={"thought": decision["thought"]},
                tokens_delta=decision.get("tokens", 0),
            )

            if decision["action"] == "tool_call":
                tool_name = decision["tool_name"]
                arguments = decision.get("arguments", {})

                if step_counter + 1 > max_steps:
                    raise MaxStepsExceededError(
                        f"Limite de {max_steps} étapes atteinte avant l'appel d'outil '{tool_name}'."
                    )

                step_counter += 1
                _record_step(
                    run,
                    step_number=step_counter,
                    step_type=AgentStep.StepType.TOOL_CALL,
                    tool_name=tool_name,
                    input_payload=arguments,
                )

                tool_fn = TOOLS_REGISTRY.get(tool_name)
                if tool_fn is None:
                    raise ToolExecutionError(f"Outil inconnu : '{tool_name}'.")

                tool_result = tool_fn(**arguments)

                if step_counter + 1 > max_steps:
                    raise MaxStepsExceededError(
                        f"Limite de {max_steps} étapes atteinte après l'outil '{tool_name}'."
                    )

                step_counter += 1
                _record_step(
                    run,
                    step_number=step_counter,
                    step_type=AgentStep.StepType.TOOL_RESULT,
                    tool_name=tool_name,
                    input_payload=arguments,
                    output_payload=tool_result,
                )
                observations.append({"tool": tool_name, "result": tool_result})

            elif decision["action"] == "final_answer":
                if step_counter + 1 > max_steps:
                    raise MaxStepsExceededError(
                        f"Limite de {max_steps} étapes atteinte avant la réponse finale."
                    )

                output = decision["output"]
                step_counter += 1
                _record_step(
                    run,
                    step_number=step_counter,
                    step_type=AgentStep.StepType.FINAL_ANSWER,
                    input_payload={"ticket_id": ticket.id},
                    output_payload=output,
                )

                return _finalize_run(
                    ticket,
                    run,
                    success=True,
                    started_monotonic=started_monotonic,
                    suggested_priority=output.get("recommended_priority"),
                )

            else:
                raise ToolExecutionError(f"Action d'agent non reconnue : {decision['action']}")

        raise MaxStepsExceededError(f"Nombre maximal d'étapes ({max_steps}) dépassé.")

    except Exception as exc:
        return _finalize_run(
            ticket,
            run,
            success=False,
            started_monotonic=started_monotonic,
            error_message=f"{type(exc).__name__}: {exc}",
        )