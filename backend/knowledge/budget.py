"""V14 per-turn repair budget and exact display clearance."""
from hashlib import sha256
import json

from backend.review_diagnostics import ErrorCategory

LITE = "v14-lite"
ADAPTIVE = "v14-adaptive"
ENGINES = (LITE, ADAPTIVE)


def patch_b(audit):
    return (audit.get("engine") == ADAPTIVE and audit.get("adaptive_revision") == 5
            and audit.get("adaptive_patch") == "B")


def repair_once(audit, stage):
    if audit.get("engine") not in ENGINES:
        return True
    if audit.get("repair_stage"):
        return False
    audit["repair_stage"] = stage
    return True


def retry_connection(audit, error):
    # Only retry connection setup. A completed, refused or potentially
    # already processed generation cannot be retried by this path.
    diag = error.diagnostics
    if (not diag or diag.http_status is not None or diag.error_category not in (
            ErrorCategory.UPSTREAM_CONNECT_TIMEOUT, ErrorCategory.UPSTREAM_CONNECT_ERROR,
            ErrorCategory.UPSTREAM_POOL_TIMEOUT)):
        return False
    if audit.get("engine") not in ENGINES or not repair_once(audit, "connection"):
        return False
    audit["connection_error"] = diag.error_category.value
    return True


def _context(audit):
    # The audit is per-turn. Bind also to the exact evidence projection,
    # including selected versions, in case the projection is narrowed later.
    fields = ("projected_ids", "time_view", "revision", "language")
    if audit.get("edit_stage") == "fields":
        fields += ("edit_links", "memory_mode", "agent_id")
    if audit.get("guard_revision"):
        fields += ("guard_revision", "binding_revision", "unresolved_fields")
    if audit.get("applied_revision"):
        fields += ("applied_revision",)
    if audit.get("integration_revision"):
        fields += ("integration_revision",)
    if audit.get("alignment_revision"):
        fields += ("alignment_revision",)
    if audit.get("local_revision"):
        fields += ("local_revision",)
    if audit.get("routing_revision"):
        fields += ("routing_revision", "request_route")
    if audit.get("view_revision"):
        fields += ("view_revision", "answer_rows")
    data = json.dumps([audit.get(k) for k in fields], sort_keys=True)
    return sha256(data.encode()).hexdigest()


def bind(audit, answer, target):
    # Never store the proposed prose. A language check applies only to
    # the exact vetted string, before a deterministic option label is added.
    audit["validated_output"] = dict(target=target, digest=sha256(answer.encode()).hexdigest())
    if patch_b(audit):
        audit["validated_output"]["context"] = _context(audit)


def reusable(audit, reply, target):
    check = audit.get("validated_output", {})
    return (audit.get("engine") in ENGINES and check.get("target") == target
            and (not patch_b(audit) or check.get("context") == _context(audit))
            and check.get("digest") == sha256(reply.encode()).hexdigest())
