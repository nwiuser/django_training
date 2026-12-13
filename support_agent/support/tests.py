from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from support.models import AgentRun, AgentStep, Ticket
from support.services import ToolExecutionError, run_triage_agent, start_agent_run

User = get_user_model()


class TicketAgentAPITests(APITestCase):
    def setUp(self):
        self.user_a = User.objects.create_user(
            username="alice",
            password="Password123!",
            email="alice@example.com",
        )
        self.user_b = User.objects.create_user(
            username="bob",
            password="Password123!",
            email="bob@example.com",
        )
        self.list_url = reverse("ticket-list")

    def _detail_url(self, ticket_id: int) -> str:
        return reverse("ticket-detail", kwargs={"pk": ticket_id})

    def _retry_url(self, ticket_id: int) -> str:
        return reverse("ticket-retry", kwargs={"pk": ticket_id})

    def test_unauthenticated_request_is_rejected(self):
        response = self.client.get(self.list_url)
        self.assertIn(
            response.status_code,
            [status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN],
        )

    def test_create_ticket_and_run_agent_creates_run_and_steps(self):
        self.client.force_authenticate(user=self.user_a)
        payload = {
            "title": "Commande #1042 en retard",
            "description": "Le colis n'est toujours pas arrivé après 5 jours.",
            "priority": "medium",
        }

        response = self.client.post(self.list_url, data=payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_202_ACCEPTED)

        ticket_id = response.data["ticket"]["id"]
        run_id = response.data["run_id"]

        ticket = Ticket.objects.get(pk=ticket_id)
        run = AgentRun.objects.get(pk=run_id)

        self.assertEqual(ticket.owner, self.user_a)
        self.assertEqual(run.ticket, ticket)

        # Exécution de la boucle d'agent sur le run créé
        finished_run = run_triage_agent(ticket, run)
        ticket.refresh_from_db()

        self.assertEqual(finished_run.status, AgentRun.Status.COMPLETED)
        self.assertEqual(ticket.status, Ticket.Status.COMPLETED)
        self.assertGreater(finished_run.tokens_used, 0)
        self.assertGreater(finished_run.steps.count(), 0)
        self.assertTrue(
            finished_run.steps.filter(step_type=AgentStep.StepType.FINAL_ANSWER).exists()
        )

    def test_create_ticket_validation_error_on_short_title(self):
        self.client.force_authenticate(user=self.user_a)
        payload = {
            "title": "Bug",
            "description": "Description suffisamment longue pour passer la validation.",
            "priority": "low",
        }

        response = self.client.post(self.list_url, data=payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("title", response.data)
        self.assertEqual(Ticket.objects.count(), 0)

    def test_user_cannot_access_or_retry_another_users_ticket(self):
        other_ticket = Ticket.objects.create(
            owner=self.user_b,
            title="Facture en double sur le compte",
            description="Deux prélèvements apparaissent ce mois-ci.",
            priority="high",
            status=Ticket.Status.FAILED,
        )

        self.client.force_authenticate(user=self.user_a)

        detail_resp = self.client.get(self._detail_url(other_ticket.id))
        # Selon get_queryset() (filtrage par owner) ou has_object_permission(),
        # un objet d'un autre utilisateur renvoie 404 ou 403.
        self.assertIn(
            detail_resp.status_code,
            [status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND],
        )

        retry_resp = self.client.post(self._retry_url(other_ticket.id), format="json")
        self.assertIn(
            retry_resp.status_code,
            [status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND],
        )
        self.assertEqual(AgentRun.objects.filter(ticket=other_ticket).count(), 0)

    def test_agent_marks_run_and_ticket_failed_when_tool_raises_error(self):
        ticket = Ticket.objects.create(
            owner=self.user_a,
            title="Problème avec commande #9999",
            description="Besoin d'une vérification urgente de la commande.",
            priority="medium",
            status=Ticket.Status.PENDING,
        )
        locked_ticket, run = start_agent_run(ticket.id)

        failing_tool = MagicMock(
            side_effect=ToolExecutionError("Timeout externe sur l'API commande")
        )
        with patch.dict(
            "support.services.TOOLS_REGISTRY",
            {"get_order_status": failing_tool},
        ):
            finished_run = run_triage_agent(locked_ticket, run)

        locked_ticket.refresh_from_db()
        self.assertEqual(finished_run.status, AgentRun.Status.FAILED)
        self.assertEqual(locked_ticket.status, Ticket.Status.FAILED)
        self.assertIn("Timeout externe", finished_run.error_message)

    def test_retry_endpoint_creates_new_run_on_existing_ticket(self):
        ticket = Ticket.objects.create(
            owner=self.user_a,
            title="Relance analyse commande #2026",
            description="Le premier traitement a échoué, merci de relancer.",
            priority="medium",
            status=Ticket.Status.FAILED,
        )
        first_run = AgentRun.objects.create(
            ticket=ticket,
            model_name="gpt-4o-mini",
            prompt_version="v1",
            status=AgentRun.Status.FAILED,
            error_message="Erreur précédente",
        )

        self.client.force_authenticate(user=self.user_a)
        response = self.client.post(self._retry_url(ticket.id), format="json")

        self.assertEqual(response.status_code, status.HTTP_202_ACCEPTED)
        self.assertNotEqual(response.data["run_id"], first_run.id)
        self.assertEqual(AgentRun.objects.filter(ticket=ticket).count(), 2)