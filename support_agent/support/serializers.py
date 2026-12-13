from rest_framework import serializers

from .models import AgentRun, AgentStep, Ticket


class AgentStepSerializer(serializers.ModelSerializer):
    class Meta:
        model = AgentStep
        fields = [
            "id",
            "step_number",
            "step_type",
            "tool_name",
            "input_payload",
            "output_payload",
            "created_at",
        ]
        read_only_fields = fields


class AgentRunSerializer(serializers.ModelSerializer):
    steps = AgentStepSerializer(many=True, read_only=True)
    steps_count = serializers.IntegerField(read_only=True)

    class Meta:
        model = AgentRun
        fields = [
            "id",
            "model_name",
            "prompt_version",
            "status",
            "tokens_used",
            "latency_ms",
            "error_message",
            "steps_count",
            "steps",
            "started_at",
            "finished_at",
            "created_at",
        ]
        read_only_fields = fields


class TicketCreateSerializer(serializers.ModelSerializer):
    """Utilisé en écriture (POST) : contrôle strictement les champs acceptés."""

    class Meta:
        model = Ticket
        fields = [
            "id",
            "title",
            "description",
            "priority",
            "status",
            "created_at",
        ]
        read_only_fields = ["id", "status", "created_at"]

    def validate_title(self, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise serializers.ValidationError("Le titre doit contenir au moins 5 caractères.")
        return cleaned

    def validate(self, attrs: dict) -> dict:
        description = (attrs.get("description") or "").strip()
        if len(description) < 10:
            raise serializers.ValidationError(
                {"description": "La description doit contenir au moins 10 caractères."}
            )
        attrs["description"] = description
        return attrs

    def create(self, validated_data: dict) -> Ticket:
        request = self.context.get("request")
        if request is None or not request.user.is_authenticated:
            raise serializers.ValidationError("Utilisateur authentifié requis.")
        return Ticket.objects.create(owner=request.user, **validated_data)


class TicketListSerializer(serializers.ModelSerializer):
    """Version légère pour les listes : évite d'envoyer toutes les étapes de tous les runs."""

    owner_username = serializers.CharField(source="owner.username", read_only=True)
    latest_run = serializers.SerializerMethodField()
    total_steps = serializers.IntegerField(read_only=True)

    class Meta:
        model = Ticket
        fields = [
            "id",
            "title",
            "priority",
            "status",
            "owner",
            "owner_username",
            "latest_run",
            "total_steps",
            "created_at",
            "updated_at",
        ]
        read_only_fields = fields

    def get_latest_run(self, obj: Ticket) -> dict | None:
        # Utilise `ordered_runs` si préparé par Prefetch dans le service/queryset, sinon fallback
        runs = getattr(obj, "ordered_runs", None)
        latest = runs[0] if runs else obj.runs.order_by("-created_at", "-id").first()
        if not latest:
            return None
        return {
            "id": latest.id,
            "status": latest.status,
            "model_name": latest.model_name,
            "tokens_used": latest.tokens_used,
            "latency_ms": latest.latency_ms,
        }


class TicketDetailSerializer(serializers.ModelSerializer):
    """Vue détaillée d'un ticket avec l'historique complet des runs et étapes."""

    owner_username = serializers.CharField(source="owner.username", read_only=True)
    runs = AgentRunSerializer(many=True, read_only=True)

    class Meta:
        model = Ticket
        fields = [
            "id",
            "title",
            "description",
            "priority",
            "status",
            "owner",
            "owner_username",
            "runs",
            "created_at",
            "updated_at",
        ]
        read_only_fields = fields