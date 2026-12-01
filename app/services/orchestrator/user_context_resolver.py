from __future__ import annotations

from sqlalchemy.orm import Session

from app.models.user import User
from app.repositories.agent_repository import AgentRepository
from app.services.agent_service import AgentService


class UserContextResolver:
    def __init__(self, db: Session):
        self.db = db
        self.agents = AgentRepository(db)

    def resolve(self, user_id: str) -> dict:
        user = self.db.query(User).filter(User.id == user_id).first()
        profile = user.profile if user else None
        user_name = (
            (profile.display_name.strip() if profile and profile.display_name else None)
            or (user.email.split("@")[0].strip() if user and user.email else "CEASER User")
            if user
            else "CEASER User"
        )
        user_email = user.email if user else ""
        enabled_agents = [
            {
                "id": agent.id,
                "name": agent.name,
                "enabled": agent.enabled,
                "modules": [module.module_name for module in agent.modules if module.enabled],
            }
            for agent in AgentService(self.db).list(user_id=user_id)
            if agent.enabled
        ]
        return {
            "scope": {
                "id": user_id,
                "name": user_name,
                "email": user_email,
                "type": "personal_ai_os",
            },
            "enabled_agents": enabled_agents,
        }
