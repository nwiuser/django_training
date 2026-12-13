from django.conf import settings
from django.db import models
from django.db.models import F, Q


class Ticket(models.Model):
    class Priority(models.TextChoices):
        LOW = "low", "Low"
        MEDIUM = "medium", "Medium"
        HIGH = "high", "High"
        URGENT = "urgent", "Urgent"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="tickets",
    )
    title = models.CharField(max_length=200)
    description = models.TextField()
    priority = models.CharField(
        max_length=16,
        choices=Priority.choices,
        default=Priority.MEDIUM,
    )
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.PENDING,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["owner", "status", "-created_at"], name="idx_ticket_owner_status_dt"),
            models.Index(fields=["priority", "status"], name="idx_ticket_prio_status"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(priority__in=["low", "medium", "high", "urgent"]),
                name="chk_ticket_valid_priority",
            ),
            models.CheckConstraint(
                condition=Q(status__in=["pending", "running", "completed", "failed"]),
                name="chk_ticket_valid_status",
            ),
        ]

    def __str__(self) -> str:
        return f"#{self.pk} - {self.title} [{self.status}]"


class AgentRun(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    ticket = models.ForeignKey(
        Ticket,
        on_delete=models.CASCADE,
        related_name="runs",
    )
    model_name = models.CharField(max_length=100)
    prompt_version = models.CharField(max_length=50, default="v1")
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.PENDING,
    )
    tokens_used = models.PositiveIntegerField(default=0)
    latency_ms = models.PositiveIntegerField(null=True, blank=True)
    error_message = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["ticket", "-created_at"], name="idx_run_ticket_created"),
            models.Index(fields=["status", "-created_at"], name="idx_run_status_created"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(status__in=["pending", "running", "completed", "failed"]),
                name="chk_run_valid_status",
            ),
        ]

    def __str__(self) -> str:
        return f"Run #{self.pk} on Ticket #{self.ticket_id} ({self.status})"


class AgentStep(models.Model):
    class StepType(models.TextChoices):
        THOUGHT = "thought", "Thought"
        TOOL_CALL = "tool_call", "Tool Call"
        TOOL_RESULT = "tool_result", "Tool Result"
        FINAL_ANSWER = "final_answer", "Final Answer"

    run = models.ForeignKey(
        AgentRun,
        on_delete=models.CASCADE,
        related_name="steps",
    )
    step_number = models.PositiveIntegerField()
    step_type = models.CharField(
        max_length=20,
        choices=StepType.choices,
    )
    tool_name = models.CharField(max_length=100, blank=True)
    input_payload = models.JSONField(default=dict, blank=True)
    output_payload = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["step_number", "id"]
        indexes = [
            models.Index(fields=["run", "step_number"], name="idx_step_run_num"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["run", "step_number"],
                name="uq_step_run_step_number",
            ),
            models.CheckConstraint(
                condition=Q(step_number__gte=1),
                name="chk_step_number_positive",
            ),
            models.CheckConstraint(
                condition=Q(step_type__in=["thought", "tool_call", "tool_result", "final_answer"]),
                name="chk_step_valid_type",
            ),
            models.CheckConstraint(
                condition=(
                    ~Q(step_type="tool_call")
                    | ~Q(tool_name="")
                ),
                name="chk_tool_call_requires_tool_name",
            ),
        ]

    def __str__(self) -> str:
        return f"Run #{self.run_id} - Step {self.step_number} ({self.step_type})"