from django.db.models import Count, OuterRef, Prefetch, Subquery
from rest_framework import status, viewsets
from rest_framework.decorators import action
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from .models import AgentRun, AgentStep, Ticket
from .permissions import IsTicketOwnerOrStaff
from .serializers import (
    TicketCreateSerializer,
    TicketDetailSerializer,
    TicketListSerializer,
)
from .services import TicketAlreadyProcessingError, start_agent_run


class TicketViewSet(viewsets.ModelViewSet):
    """CRUD + déclenchement et relance de l'agent sur les tickets."""

    permission_classes = [IsAuthenticated, IsTicketOwnerOrStaff]
    http_method_names = ["get", "post", "head", "options"]

    def get_queryset(self):
        user = self.request.user
        qs = Ticket.objects.select_related("owner")

        if not user.is_staff:
            qs = qs.filter(owner=user)

        if self.action == "list":
            latest_run_id = Subquery(
                AgentRun.objects.filter(ticket=OuterRef("pk"))
                .order_by("-created_at", "-id")
                .values("id")[:1]
            )
            runs_prefetch = Prefetch(
                "runs",
                queryset=AgentRun.objects.order_by("-created_at", "-id"),
                to_attr="ordered_runs",
            )
            return (
                qs.prefetch_related(runs_prefetch)
                .annotate(
                    latest_run_id=latest_run_id,
                    total_steps=Count("runs__steps", distinct=True),
                )
            )

        steps_prefetch = Prefetch(
            "steps",
            queryset=AgentStep.objects.order_by("step_number", "id"),
        )
        runs_prefetch = Prefetch(
            "runs",
            queryset=AgentRun.objects.order_by("-created_at", "-id").prefetch_related(steps_prefetch),
        )
        return qs.prefetch_related(runs_prefetch)

    def get_serializer_class(self):
        if self.action == "create":
            return TicketCreateSerializer
        if self.action == "list":
            return TicketListSerializer
        return TicketDetailSerializer

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        ticket = serializer.save()

        try:
            _, run = start_agent_run(
                ticket.id,
                model_name="gpt-4o-mini",
                prompt_version="v1",
            )
        except TicketAlreadyProcessingError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)

        # Ici, en production, on déclencherait la boucle agent dans un worker (Celery/RQ/async task)
        # plutôt que d'attendre la fin du LLM dans la requête HTTP.
        detail = TicketDetailSerializer(ticket, context=self.get_serializer_context())
        return Response(
            {
                "ticket": detail.data,
                "run_id": run.id,
            },
            status=status.HTTP_202_ACCEPTED,
        )

    @action(detail=True, methods=["post"], url_path="retry")
    def retry(self, request, pk=None):
        ticket = self.get_object()  # Déclenche get_queryset() + has_object_permission()

        if ticket.status == Ticket.Status.RUNNING:
            return Response(
                {"detail": "Un traitement est déjà en cours pour ce ticket."},
                status=status.HTTP_409_CONFLICT,
            )

        try:
            _, run = start_agent_run(
                ticket.id,
                model_name="gpt-4o-mini",
                prompt_version="v1",
            )
        except TicketAlreadyProcessingError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)

        return Response(
            {
                "ticket_id": ticket.id,
                "run_id": run.id,
                "status": run.status,
            },
            status=status.HTTP_202_ACCEPTED,
        )