from rest_framework.permissions import BasePermission


class IsTicketOwnerOrStaff(BasePermission):
    """Autorise l'accès à un ticket uniquement à son propriétaire ou au staff."""

    def has_object_permission(self, request, view, obj) -> bool:
        user = request.user
        if not user or not user.is_authenticated:
            return False
        return bool(user.is_staff or obj.owner_id == user.id)