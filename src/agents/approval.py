"""Approval stage: the approval agent (simulated VP) and the critic loop (D6, D13).

The policy gate sets the hard constraint; the agent decides within it. What it
may decide depends on the gate (ALLOWED). A decision outside that set is
replaced by the gate's fail-closed default, so the agent can never pay an
invoice the gate blocks (D3).

The critic reviews the decision when `critic_required_when` in policy.yaml says
so (over the threshold, or any finding), for up to `max_critic_rounds`, on
every gate except DUPLICATE. Its power depends on the gate, through ALLOWED:
on ELIGIBLE and HOLD it can push the decision toward caution; on RETURN it can
push to REJECT and checks the vendor message; on REJECT the decision is fixed
and it checks that the reasoning matches the findings. It can never move a
decision toward payment (D3). An APPROVE that still has unresolved objections
becomes a HOLD.

If the LLM is unavailable, the decision falls back to the gate's default with
deterministic reasoning: ELIGIBLE becomes HOLD, never APPROVE (D16).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ValidationError

from src.config import ROOT, Policy
from src.llm.client import LLMClient, LLMError, ToolCallRejected
from src.schemas import Action, Finding, FindingSource, Gate, Invoice
from src.tools.db_tools import (
    CRITIC_TOOL_SPECS,
    SUBMIT_REVIEW_TOOL,
    CriticTools,
    InvestigatorTools,
)

APPROVAL_PROMPT = (ROOT / "prompts" / "approval.md").read_text
CRITIC_PROMPT = (ROOT / "prompts" / "critic.md").read_text
MAX_CRITIC_STEPS = 4  # up to three rounds of tool use, then it must submit


class Decision(StrEnum):
    APPROVE = "APPROVE"
    HOLD = "HOLD"
    RETURN_TO_VENDOR = "RETURN_TO_VENDOR"
    REJECT = "REJECT"


ALLOWED: dict[Gate, tuple[Decision, ...]] = {
    Gate.ELIGIBLE: (Decision.APPROVE, Decision.HOLD),
    Gate.HOLD: (Decision.HOLD, Decision.REJECT),
    Gate.RETURN_TO_VENDOR: (Decision.RETURN_TO_VENDOR, Decision.REJECT),
    Gate.REJECT: (Decision.REJECT,),
}


def allowed_decisions(gate: Gate, findings: list[Finding]) -> tuple[Decision, ...]:
    """ALLOWED, narrowed: a HOLD that only LLM findings block can't become a REJECT,
    so the approval agent and critic can't get around the corroboration rule (D3)."""
    blocking = [f for f in findings if f.action in (Action.HOLD, Action.REJECT)]
    if gate == Gate.HOLD and blocking and all(f.source == FindingSource.LLM for f in blocking):
        return (Decision.HOLD,)
    return ALLOWED[gate]


# What a gate decides when the agent can't (or answers outside ALLOWED).
FAIL_CLOSED: dict[Gate, Decision] = {
    Gate.ELIGIBLE: Decision.HOLD,
    Gate.HOLD: Decision.HOLD,
    Gate.RETURN_TO_VENDOR: Decision.RETURN_TO_VENDOR,
    Gate.REJECT: Decision.REJECT,
}


class ApprovalOutput(BaseModel):
    decision: Literal["APPROVE", "HOLD", "RETURN_TO_VENDOR", "REJECT"]
    reasoning: str
    recommended_action: str
    vendor_message: str | None


class CriticOutput(BaseModel):
    verdict: Literal["agree", "object"]
    objections: list[str]
    summary: str


@dataclass
class ApprovalResult:
    decision: Decision
    reasoning: str
    recommended_action: str
    vendor_message: str | None = None
    approver: str = "agent"
    critic_rounds: list[dict] = field(default_factory=list)
    unresolved_objections: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # coercions, fallbacks
    llm_error: str | None = None


CRITIC_SCOPE: dict[Gate, str] = {
    Gate.ELIGIBLE: "The decision is open: you may push APPROVE to HOLD.",
    Gate.HOLD: "You may push HOLD to REJECT, and check the recommended resolution.",
    Gate.RETURN_TO_VENDOR: (
        "The invoice will not be paid. You may push RETURN_TO_VENDOR to REJECT, and check "
        "that the vendor message states the discrepancies accurately."
    ),
    Gate.REJECT: (
        "The rejection is fixed by policy and cannot change. Findings marked REJECT, RETURN "
        "or HOLD all block payment. Check only that the reasoning is accurate and cites the "
        "findings that drive it."
    ),
}


def critic_scope(gate: Gate, allowed: tuple[Decision, ...]) -> str:
    if gate == Gate.HOLD and Decision.REJECT not in allowed:
        return (
            "Only the investigator's own findings block this invoice, so it can't be "
            "rejected without corroboration; check the recommended resolution."
        )
    return CRITIC_SCOPE[gate]


CRITIC_TRIGGERS = {
    "over_threshold": lambda findings: any(f.code == "over_threshold" for f in findings),
    "any_finding": lambda findings: any(f.action != Action.INFO for f in findings),
}


def critic_required(findings: list[Finding], gate: Gate, when: list[str]) -> bool:
    """Whether the critic reviews this decision, per `critic_required_when` in policy.yaml."""
    if gate == Gate.DUPLICATE:
        return False
    unknown = set(when) - CRITIC_TRIGGERS.keys()
    if unknown:
        raise ValueError(f"unknown critic_required_when entries: {sorted(unknown)}")
    return any(CRITIC_TRIGGERS[name](findings) for name in when)


def _money(amount: Decimal | None, currency: str | None) -> str:
    if amount is None:
        return "unknown amount"
    return f"${amount:,.2f}" if (currency or "USD") == "USD" else f"{amount:,.2f} {currency}"


def deterministic_reasoning(gate: Gate, findings: list[Finding], invoice: Invoice) -> str:
    blocking = [f for f in findings if f.action not in (Action.INFO, Action.WARN, Action.SCRUTINY)]
    shown = blocking or [f for f in findings if f.action != Action.INFO]
    detail = " ".join(f"[{f.code}] {f.message}" for f in shown[:6]) or "No findings."
    return f"Policy gate: {gate}. {detail}"


class ApprovalWorkflow:
    def __init__(
        self, llm: LLMClient | None, policy: Policy, tools: InvestigatorTools | None = None
    ):
        self.llm = llm
        self.policy = policy
        self.tools = tools  # gives the critic read-only tools when set (D6)

    def decide(
        self,
        invoice: Invoice,
        findings: list[Finding],
        gate: Gate,
        investigator_summary: str | None = None,
        document: str | None = None,
    ) -> ApprovalResult:
        if gate == Gate.DUPLICATE:
            raise ValueError("duplicates are blocked before approval")
        allowed = allowed_decisions(gate, findings)
        context = self._context(invoice, findings, gate, allowed, investigator_summary)
        messages = [
            {"role": "system", "content": APPROVAL_PROMPT()},
            {"role": "user", "content": context},
        ]
        try:
            output = self._ask_approver(messages)
        except LLMError as e:
            return self._fallback(gate, findings, invoice, str(e))
        result = self._enforce(output, gate, allowed)

        if critic_required(findings, gate, self.policy.approval.critic_required_when):
            tools = CriticTools(self.tools, invoice, document) if self.tools else None
            self._critic_loop(result, output, messages, context, gate, allowed, tools)
        return result

    # ---------- LLM calls ----------

    def _ask_approver(self, messages: list[dict]) -> ApprovalOutput:
        if self.llm is None:
            raise LLMError("no LLM configured")
        output, _ = self.llm.structured("approval", messages, ApprovalOutput)
        return output

    def _critic_loop(
        self,
        result: ApprovalResult,
        output: ApprovalOutput,
        messages: list[dict],
        context: str,
        gate: Gate,
        allowed: tuple[Decision, ...],
        tools: CriticTools | None = None,
    ) -> None:
        max_rounds = self.policy.approval.max_critic_rounds
        objections: list[str] = []
        for round_no in range(1, max_rounds + 1):
            critic_messages = [
                {"role": "system", "content": CRITIC_PROMPT()},
                {
                    "role": "user",
                    "content": f"{context}\n\nYour scope: {critic_scope(gate, allowed)}\n\n"
                    f"VP decision: {result.decision}\n"
                    f"Reasoning: {result.reasoning}\n"
                    f"Recommended action: {result.recommended_action}"
                    + (
                        f"\nVendor message: {result.vendor_message}"
                        if result.vendor_message
                        else ""
                    ),
                },
            ]
            try:
                review, checks = self._review(critic_messages, tools)
            except LLMError as e:
                result.notes.append(f"critic unavailable: {e}")
                objections = ["The critic could not review this decision."]
                break
            result.critic_rounds.append(
                {
                    "round": round_no,
                    "decision": output.decision,
                    "verdict": review.verdict,
                    "objections": review.objections,
                    "summary": review.summary,
                    "checks": checks,
                }
            )
            if review.verdict == "agree" or not review.objections:
                objections = []
                break
            objections = review.objections
            if round_no == max_rounds:
                break
            # The VP revises, addressing each objection.
            messages += [
                {"role": "assistant", "content": output.model_dump_json()},
                {
                    "role": "user",
                    "content": "The internal auditor objects:\n"
                    + "\n".join(f"- {o}" for o in objections)
                    + "\nAddress each objection and give your final decision.",
                },
            ]
            try:
                output = self._ask_approver(messages)
            except LLMError as e:
                result.notes.append(f"approver unavailable during revision: {e}")
                break
            revised = self._enforce(output, gate, allowed)
            result.decision = revised.decision
            result.reasoning = revised.reasoning
            result.recommended_action = revised.recommended_action
            result.vendor_message = revised.vendor_message
            result.notes += revised.notes

        result.unresolved_objections = objections
        if not objections:
            return
        blocks = self.policy.approval.approve_requires_no_unresolved_objections
        if blocks and result.decision == Decision.APPROVE:
            result.decision = Decision.HOLD
            result.notes.append("approval blocked: critic objections unresolved")
            result.recommended_action = (
                "Resolve the auditor's objections before paying: " + "; ".join(objections)
            )
        elif result.decision == Decision.RETURN_TO_VENDOR:
            result.notes.append("critic objections unresolved: review before sending to vendor")
            result.recommended_action += (
                " Before sending, check the auditor's objections: " + "; ".join(objections)
            )
        else:
            result.notes.append("critic objections unresolved; decision stands (fixed by gate)")

    def _review(
        self, messages: list[dict], tools: CriticTools | None
    ) -> tuple[CriticOutput, list[dict]]:
        """One critic review. With tools, the critic can check facts (recompute the
        totals, read the source, look up stock, prices and history) for a few steps,
        then must call submit_review. Without tools it answers in one structured call."""
        if self.llm is None:
            raise LLMError("no LLM configured")
        if tools is None:
            review, _ = self.llm.structured("critic", messages, CriticOutput)
            return review, []
        messages = list(messages)
        checks: list[dict] = []
        must_submit = False
        for step in range(1, MAX_CRITIC_STEPS + 1):
            # After a rejected call (gpt-oss tends to call a tool named "json" when it
            # wants to answer), go straight to submit_review instead of retrying freely.
            last = step == MAX_CRITIC_STEPS or must_submit
            try:
                response = self.llm.complete(
                    "critic",
                    messages,
                    tools=[SUBMIT_REVIEW_TOOL]
                    if last
                    else [*CRITIC_TOOL_SPECS, SUBMIT_REVIEW_TOOL],
                    tool_choice="required" if last else "auto",
                )
            except ToolCallRejected as e:
                must_submit = True
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your tool call was rejected: {str(e)[:300]}\n"
                        "Call submit_review with verdict, objections and summary.",
                    }
                )
                continue
            # gpt-oss sometimes prefixes tool names with its native "functions." namespace.
            calls = [
                {**c, "name": c["name"].removeprefix("functions.")} for c in response.tool_calls
            ]
            submit = next((c for c in calls if c["name"] == "submit_review"), None)
            if submit or not calls:
                payload = submit["arguments"] if submit else (response.content or "")
                try:
                    return CriticOutput.model_validate_json(payload), checks
                except ValidationError:
                    if last:
                        raise LLMError("the critic's review didn't match the schema") from None
                    messages += [
                        {"role": "assistant", "content": response.content or ""},
                        {"role": "user", "content": "Finish by calling submit_review."},
                    ]
                    continue
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
                        for c in calls
                    ],
                }
            )
            for c in calls:
                result = tools.call(c["name"], c["arguments"])
                checks.append({"tool": c["name"], "arguments": c["arguments"], "result": result})
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
        raise LLMError(f"the critic gave no review after {MAX_CRITIC_STEPS} steps")

    # ---------- rules around the agent ----------

    @staticmethod
    def _enforce(
        output: ApprovalOutput, gate: Gate, allowed: tuple[Decision, ...]
    ) -> ApprovalResult:
        decision = Decision(output.decision)
        notes = []
        if decision not in allowed:
            notes.append(
                f"agent chose {decision}, which isn't allowed here "
                f"({', '.join(allowed)}); "
                f"using {FAIL_CLOSED[gate]}"
            )
            decision = FAIL_CLOSED[gate]
        vendor_message = output.vendor_message if decision == Decision.RETURN_TO_VENDOR else None
        return ApprovalResult(
            decision=decision,
            reasoning=output.reasoning,
            recommended_action=output.recommended_action,
            vendor_message=vendor_message,
            notes=notes,
        )

    @staticmethod
    def _fallback(
        gate: Gate, findings: list[Finding], invoice: Invoice, error: str
    ) -> ApprovalResult:
        decision = FAIL_CLOSED[gate]
        action = {
            Decision.HOLD: "Route to a human approver; the approval agent was unavailable.",
            Decision.RETURN_TO_VENDOR: "Return to the vendor with the discrepancies listed.",
            Decision.REJECT: "Do not pay.",
        }[decision]
        return ApprovalResult(
            decision=decision,
            reasoning=deterministic_reasoning(gate, findings, invoice),
            recommended_action=action,
            approver="policy",
            notes=[f"approval agent unavailable: {error}"],
            llm_error=error,
        )

    def _context(
        self,
        invoice: Invoice,
        findings: list[Finding],
        gate: Gate,
        allowed: tuple[Decision, ...],
        investigator_summary: str | None,
    ) -> str:
        lines = [
            f"{li.raw_name} x{li.quantity} @ {_money(li.unit_price, invoice.currency)}"
            + (f" ({li.note})" if li.note else "")
            for li in invoice.line_items
        ]
        listed = (
            "\n".join(f"- {f.code} [{f.action}] ({f.source}): {f.message}" for f in findings)
            or "- none"
        )
        threshold = self.policy.approval.threshold_usd
        return (
            f"Invoice {invoice.invoice_number or '(no number)'} from "
            f"{invoice.vendor_name or '(no vendor)'}\n"
            f"Total: {_money(invoice.total, invoice.currency)}; "
            f"due {invoice.due_date or invoice.due_date_raw}"
            f"; terms {invoice.payment_terms}\n"
            f"Lines: {'; '.join(lines) or 'none'}\n"
            f"Approval threshold: ${threshold:,.0f}\n\n"
            f"Findings:\n{listed}\n\n"
            f"Investigator summary: {investigator_summary or 'n/a'}\n\n"
            f"Policy gate: {gate}. Allowed decisions: {', '.join(allowed)}."
        )
