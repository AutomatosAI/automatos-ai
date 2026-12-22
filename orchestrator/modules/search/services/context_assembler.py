from __future__ import annotations

from typing import Optional, Dict, Any
from sqlalchemy.orm import Session
from core.models.context_policy import ContextPolicyModel
from modules.search.policies import ContextPolicy, assemble_context, SlotName


class ContextAssembler:
    def __init__(self, db: Session):
        self.db = db

    # Persistence
    def get_policy(self, policy_id: str, tenant_id: Optional[str] = None) -> Optional[ContextPolicy]:
        """The newest version of ``policy_id`` stored for ``tenant_id``, else the newest one stored
        without a tenant: a shared default every workspace reads. Another tenant's row is never read."""
        row = self._newest_row(policy_id, tenant_id) if tenant_id else None
        row = row or self._newest_row(policy_id, None)
        if not row:
            return None
        return ContextPolicy(policy_id=row.policy_id, slots=row.slots, max_total_chars=row.max_total_chars, version=row.version)

    def _newest_row(self, policy_id: str, tenant_id: Optional[str]) -> Optional[ContextPolicyModel]:
        """The newest row of ``policy_id`` stored for ``tenant_id``, or stored without a tenant when it is None."""
        if tenant_id:
            same_tenant = ContextPolicyModel.tenant_id == tenant_id
        else:
            same_tenant = ContextPolicyModel.tenant_id.is_(None)
        q = self.db.query(ContextPolicyModel).filter(ContextPolicyModel.policy_id == policy_id, same_tenant)
        return q.order_by(ContextPolicyModel.version.desc()).first()

    def upsert_policy(self, policy: ContextPolicy, tenant_id: Optional[str] = None, domain: Optional[str] = None, agent_id: Optional[str] = None) -> ContextPolicy:
        row = ContextPolicyModel(
            policy_id=policy.policy_id,
            domain=domain,
            agent_id=agent_id,
            tenant_id=tenant_id,
            slots={k: v.model_dump() for k, v in policy.slots.items()},
            max_total_chars=policy.max_total_chars,
            version=policy.version,
        )
        self.db.add(row)
        self.db.commit()
        return policy

    # Assembly
    def assemble(self, q: str, policy: ContextPolicy, slot_values: Dict[SlotName, str]) -> Dict[str, Any]:
        assembled = assemble_context(q=q, policy=policy, slot_values=slot_values)
        return assembled.model_dump()


