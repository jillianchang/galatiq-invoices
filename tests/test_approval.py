import json

import pytest

from src.agents.approval import ApprovalWorkflow, Decision, allowed_decisions, critic_required
from src.config import load_policy
from src.rules.codes import finding
from src.schemas import Action, FindingSource, Gate, Invoice
from tests.fakes import FakeOpenAI, completion, make_client

POLICY = load_policy()
INVOICE = Invoice(invoice_number="INV-1", vendor_name="Widgets Inc.", total=5000)


def approval(decision, reasoning="r", action="a", vendor_message=None):
    return completion(
        json.dumps(
            {
                "decision": decision,
                "reasoning": reasoning,
                "recommended_action": action,
                "vendor_message": vendor_message,
            }
        )
    )


def critic(verdict, objections=()):
    return completion(
        json.dumps({"verdict": verdict, "objections": list(objections), "summary": "s"})
    )


def workflow(tmp_path, *responses):
    fake = FakeOpenAI(*responses)
    client, _, _ = make_client(tmp_path, fake, mode="live")
    return ApprovalWorkflow(client, POLICY), fake


def test_clean_invoice_approved_without_critic(tmp_path):
    wf, fake = workflow(tmp_path, approval("APPROVE"))
    result = wf.decide(INVOICE, [], Gate.ELIGIBLE)
    assert result.decision == Decision.APPROVE and result.critic_rounds == []
    assert len(fake.requests) == 1 and fake.requests[0]["model"] == "strong-m"
    assert "Allowed decisions: APPROVE, HOLD" in fake.requests[0]["messages"][1]["content"]


def test_agent_cannot_pay_what_the_gate_blocks(tmp_path):
    wf, _ = workflow(tmp_path, approval("APPROVE"), critic("agree"))
    result = wf.decide(INVOICE, [finding("unknown_item", "WidgetC")], Gate.HOLD)
    assert result.decision == Decision.HOLD
    assert "isn't allowed" in result.notes[0]


def test_eligible_garbage_decision_fails_closed(tmp_path):
    wf, _ = workflow(tmp_path, approval("RETURN_TO_VENDOR"))
    assert wf.decide(INVOICE, [], Gate.ELIGIBLE).decision == Decision.HOLD


def test_critic_objection_revision_then_agreement(tmp_path):
    wf, fake = workflow(
        tmp_path,
        approval("APPROVE", reasoning="looks fine"),
        critic("object", ["Total is over the threshold and the reasoning ignores it."]),
        approval("APPROVE", reasoning="Over threshold, but every check passed."),
        critic("agree"),
    )
    result = wf.decide(INVOICE, [finding("over_threshold", "over")], Gate.ELIGIBLE)
    assert result.decision == Decision.APPROVE and result.unresolved_objections == []
    assert [c["verdict"] for c in result.critic_rounds] == ["object", "agree"]
    revision = fake.requests[2]["messages"][-1]["content"]
    assert "auditor objects" in revision and "threshold" in revision


def test_unresolved_objection_blocks_approval(tmp_path):
    wf, _ = workflow(
        tmp_path,
        approval("APPROVE"),
        critic("object", ["Vendor never seen before."]),
        approval("APPROVE"),
        critic("object", ["Still unverified."]),
    )
    result = wf.decide(INVOICE, [finding("over_threshold", "over")], Gate.ELIGIBLE)
    assert result.decision == Decision.HOLD
    assert result.unresolved_objections == ["Still unverified."]
    assert "critic objections unresolved" in result.notes[-1]


def test_return_critic_reviews_vendor_message(tmp_path):
    wf, fake = workflow(
        tmp_path,
        approval("RETURN_TO_VENDOR", vendor_message="Fix the total."),
        critic("agree"),
    )
    result = wf.decide(INVOICE, [finding("total_mismatch", "off by $110")], Gate.RETURN_TO_VENDOR)
    assert result.decision == Decision.RETURN_TO_VENDOR
    assert result.vendor_message == "Fix the total."
    review = fake.requests[1]["messages"][1]["content"]
    assert "Vendor message: Fix the total." in review
    assert "push RETURN_TO_VENDOR to REJECT" in review


def test_return_critic_objection_revises_vendor_message(tmp_path):
    wf, _ = workflow(
        tmp_path,
        approval("RETURN_TO_VENDOR", vendor_message="Total is off by $100."),
        critic("object", ["The discrepancy is $110, not $100."]),
        approval("RETURN_TO_VENDOR", vendor_message="Total is off by $110."),
        critic("agree"),
    )
    result = wf.decide(INVOICE, [finding("total_mismatch", "off by $110")], Gate.RETURN_TO_VENDOR)
    assert result.vendor_message == "Total is off by $110."
    assert [c["verdict"] for c in result.critic_rounds] == ["object", "agree"]


def test_return_unresolved_objection_flags_vendor_message(tmp_path):
    wf, _ = workflow(
        tmp_path,
        approval("RETURN_TO_VENDOR", vendor_message="m1"),
        critic("object", ["Wrong amount."]),
        approval("RETURN_TO_VENDOR", vendor_message="m2"),
        critic("object", ["Still wrong."]),
    )
    result = wf.decide(INVOICE, [finding("total_mismatch", "x")], Gate.RETURN_TO_VENDOR)
    assert result.decision == Decision.RETURN_TO_VENDOR
    assert "review before sending" in result.notes[-1]
    assert "Still wrong." in result.recommended_action


def test_return_critic_can_escalate_to_reject(tmp_path):
    wf, _ = workflow(
        tmp_path,
        approval("RETURN_TO_VENDOR", vendor_message="m"),
        critic("object", ["The bank details changed; this looks like fraud."]),
        approval("REJECT"),
        critic("agree"),
    )
    result = wf.decide(INVOICE, [finding("total_mismatch", "x")], Gate.RETURN_TO_VENDOR)
    assert result.decision == Decision.REJECT and result.vendor_message is None


def test_reject_critic_cannot_overturn(tmp_path):
    wf, fake = workflow(
        tmp_path,
        approval("REJECT", reasoning="Cites the wrong finding."),
        critic("object", ["The reasoning cites stock, but the rejection is for fraud_pattern."]),
        approval("APPROVE", reasoning="Persuaded."),
        critic("object", ["Still wrong."]),
    )
    result = wf.decide(INVOICE, [finding("fraud_pattern", "x")], Gate.REJECT)
    assert result.decision == Decision.REJECT
    assert any("isn't allowed" in n for n in result.notes)
    assert "decision stands" in result.notes[-1]
    assert "rejection is fixed by policy" in fake.requests[1]["messages"][1]["content"]


def test_llm_unavailable_falls_back_to_gate_never_approves(tmp_path):
    wf = ApprovalWorkflow(None, POLICY)
    result = wf.decide(INVOICE, [], Gate.ELIGIBLE)
    assert result.decision == Decision.HOLD and result.approver == "policy"
    rejected = wf.decide(INVOICE, [finding("missing_vendor", "no vendor")], Gate.REJECT)
    assert rejected.decision == Decision.REJECT and "missing_vendor" in rejected.reasoning


def test_critic_required_rules():
    when = POLICY.approval.critic_required_when
    assert not critic_required([], Gate.ELIGIBLE, when)
    assert not critic_required([finding("reprocessed_submission", "x")], Gate.ELIGIBLE, when)
    assert critic_required([finding("near_threshold", "x")], Gate.ELIGIBLE, when)
    assert critic_required([finding("unknown_item", "x")], Gate.HOLD, when)
    assert critic_required([finding("total_mismatch", "x")], Gate.RETURN_TO_VENDOR, when)
    assert critic_required([finding("fraud_pattern", "x")], Gate.REJECT, when)
    assert not critic_required([finding("duplicate", "x")], Gate.DUPLICATE, when)


def test_critic_required_reads_policy():
    near = [finding("near_threshold", "x")]
    assert not critic_required(near, Gate.ELIGIBLE, ["over_threshold"])
    assert critic_required([finding("over_threshold", "x")], Gate.ELIGIBLE, ["over_threshold"])
    assert not critic_required(near, Gate.ELIGIBLE, [])
    with pytest.raises(ValueError):
        critic_required(near, Gate.ELIGIBLE, ["typo"])


def _llm(code, msg="x"):
    return finding(code, msg, source=FindingSource.LLM)


def test_hold_blocked_only_by_agent_findings_cannot_be_rejected(tmp_path):
    """The approval agent and critic can't get around the corroboration rule (D3)."""
    wf, fake = workflow(
        tmp_path,
        approval("HOLD"),
        critic("object", ["The address is fictional; reject it."]),
        approval("REJECT"),
        critic("agree"),
    )
    uncorroborated = finding("suspected_fraud", "x", action=Action.HOLD, source=FindingSource.LLM)
    findings = [uncorroborated, finding("over_threshold", "x")]
    result = wf.decide(INVOICE, findings, Gate.HOLD)
    assert result.decision == Decision.HOLD
    assert "Allowed decisions: HOLD." in fake.requests[0]["messages"][1]["content"]
    assert "can't be rejected without corroboration" in fake.requests[1]["messages"][1]["content"]


def test_allowed_decisions():
    rule_hold = finding("unknown_item", "WidgetC")
    agent_hold = _llm("suspicious_vendor_address")
    assert allowed_decisions(Gate.HOLD, [agent_hold]) == (Decision.HOLD,)
    assert allowed_decisions(Gate.HOLD, [agent_hold, rule_hold]) == (Decision.HOLD, Decision.REJECT)
    assert allowed_decisions(Gate.ELIGIBLE, [agent_hold]) == (Decision.APPROVE, Decision.HOLD)


# ---------- the critic's tools ----------

from decimal import Decimal  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from src.db import connect, get_inventory, init_db  # noqa: E402
from src.schemas import LineItem  # noqa: E402
from src.tools.db_tools import CriticTools, InvestigatorTools  # noqa: E402

# 1007's arithmetic: lines $14,750 + tax $885 = $15,635, but the invoice says $15,525.
MATH_INVOICE = Invoice(
    invoice_number="INV-1007",
    vendor_name="MegaWidgets Corp",
    line_items=[
        LineItem(raw_name="WidgetA", sku="WidgetA", quantity=Decimal(20), unit_price=Decimal(250)),
        LineItem(raw_name="WidgetB", sku="WidgetB", quantity=Decimal(15), unit_price=Decimal(500)),
        LineItem(raw_name="GadgetX", sku="GadgetX", quantity=Decimal(3), unit_price=Decimal(750)),
    ],
    subtotal=Decimal("14750"),
    tax_amount=Decimal("885"),
    total=Decimal("15525"),
)
DOCUMENT = "INVOICE INV-1007\nWidgetA 20 x 250.00\nTotal: $15,525.00\n"


def tool_call(name, arguments="{}", id="t1"):
    call = SimpleNamespace(id=id, function=SimpleNamespace(name=name, arguments=arguments))
    return completion(None, tool_calls=[call])


def submit(verdict, objections=()):
    args = json.dumps({"verdict": verdict, "objections": list(objections), "summary": "s"})
    return tool_call("submit_review", args, id="s1")


@pytest.fixture
def base_tools(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield InvestigatorTools(conn, get_inventory(conn), POLICY)
    conn.close()


def tools_workflow(tmp_path, base_tools, *responses):
    fake = FakeOpenAI(*responses)
    client, _, _ = make_client(tmp_path, fake, mode="live")
    return ApprovalWorkflow(client, POLICY, base_tools), fake


def test_recompute_totals_and_source_lines(base_tools):
    tools = CriticTools(base_tools, MATH_INVOICE, DOCUMENT)
    totals = json.loads(tools.call("recompute_totals", "{}"))
    assert totals["total_computed"] == "15635" and totals["difference"] == "-110"
    assert totals["subtotal_matches_lines"] is True
    found = json.loads(tools.call("source_lines", '{"text": "total"}'))
    assert found["matches"] == [{"line": 3, "text": "Total: $15,525.00"}]
    assert "error" in json.loads(tools.call("source_lines", '{"text": ""}'))
    # The investigator's tools still work through the critic's toolbox.
    assert json.loads(tools.call("check_stock", '{"sku": "WidgetA", "quantity": 20}')) == {
        "sku": "WidgetA",
        "requested": 20,
        "stock": 15,
        "sufficient": False,
    }


def test_critic_recomputes_and_catches_a_wrong_vendor_message(tmp_path, base_tools):
    wf, fake = tools_workflow(
        tmp_path,
        base_tools,
        approval("RETURN_TO_VENDOR", vendor_message="The total should be $15,600."),
        tool_call("recompute_totals"),
        submit("object", ["recompute_totals gives $15,635, not $15,600."]),
        approval("RETURN_TO_VENDOR", vendor_message="The total should be $15,635.00."),
        submit("agree"),
    )
    result = wf.decide(
        MATH_INVOICE,
        [finding("total_mismatch", "off by $110")],
        Gate.RETURN_TO_VENDOR,
        document=DOCUMENT,
    )
    assert result.vendor_message == "The total should be $15,635.00."
    first, second = result.critic_rounds
    assert first["verdict"] == "object" and [c["tool"] for c in first["checks"]] == [
        "recompute_totals"
    ]
    assert '"difference": "-110"' in first["checks"][0]["result"]
    assert second["verdict"] == "agree" and second["checks"] == []
    # The tool's result went back to the model as a tool message.
    critic_request = fake.requests[2]
    assert critic_request["messages"][-1]["role"] == "tool"
    assert {t["function"]["name"] for t in fake.requests[1]["tools"]} >= {
        "recompute_totals",
        "source_lines",
        "submit_review",
    }


def test_critic_that_never_submits_fails_closed(tmp_path, base_tools):
    wf, _ = tools_workflow(
        tmp_path,
        base_tools,
        approval("APPROVE"),
        *[tool_call("source_lines", '{"text": "Total"}', id=f"t{i}") for i in range(4)],
    )
    result = wf.decide(MATH_INVOICE, [finding("over_threshold", "over")], Gate.ELIGIBLE)
    assert result.decision == Decision.HOLD  # an unreviewed approval never stands
    assert any("critic unavailable" in n for n in result.notes)


def test_critic_answer_in_plain_json_is_accepted(tmp_path, base_tools):
    wf, _ = tools_workflow(tmp_path, base_tools, approval("APPROVE"), critic("agree"))
    result = wf.decide(INVOICE, [finding("over_threshold", "over")], Gate.ELIGIBLE)
    assert result.decision == Decision.APPROVE
    assert result.critic_rounds[0]["checks"] == []


def test_after_a_rejected_call_the_critic_must_submit(tmp_path, base_tools):
    import openai

    from tests.fakes import http_error

    rejection = http_error(
        openai.BadRequestError,
        400,
        body="Tool call validation failed: attempted to call tool 'json' which was not in "
        "request.tools",
    )
    wf, fake = tools_workflow(tmp_path, base_tools, approval("APPROVE"), rejection, submit("agree"))
    result = wf.decide(INVOICE, [finding("over_threshold", "over")], Gate.ELIGIBLE)
    assert result.decision == Decision.APPROVE
    retry = fake.requests[2]
    assert [t["function"]["name"] for t in retry["tools"]] == ["submit_review"]
    assert retry["tool_choice"] == "required"
    assert "was rejected" in retry["messages"][-1]["content"]
