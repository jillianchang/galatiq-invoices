"""Read-only tools the investigator agent can call. None of them change state."""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from typing import Any

from src.config import Policy
from src.normalize import match_item, normalize_vendor
from src.rules.context import Inventory

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_item",
            "description": "Look up an item name in the inventory catalog. Returns the "
            "matching SKU (exact match after case/spacing normalization), stock, and price.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Check whether a quantity of a catalog SKU is available.",
            "parameters": {
                "type": "object",
                "properties": {"sku": {"type": "string"}, "quantity": {"type": "number"}},
                "required": ["sku", "quantity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_price",
            "description": "Compare a unit price with the catalog price for a SKU.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "unit_price": {"type": "number"},
                    "currency": {"type": "string"},
                },
                "required": ["sku", "unit_price", "currency"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "invoice_history",
            "description": "List invoices previously processed from a vendor.",
            "parameters": {
                "type": "object",
                "properties": {"vendor_name": {"type": "string"}},
                "required": ["vendor_name"],
                "additionalProperties": False,
            },
        },
    },
]


class InvestigatorTools:
    def __init__(self, conn: sqlite3.Connection, inventory: Inventory, policy: Policy):
        self.conn = conn
        self.inventory = inventory
        self.policy = policy

    def call(self, name: str, arguments: str) -> str:
        """Run a tool by name with JSON arguments; always returns a JSON string."""
        try:
            args = json.loads(arguments or "{}")
            handler = getattr(self, f"_{name}", None)
            if handler is None or name.startswith("_"):
                return json.dumps({"error": f"unknown tool {name!r}"})
            return json.dumps(handler(**args), default=str)
        except Exception as e:  # bad arguments from the model: report, don't crash
            return json.dumps({"error": f"{type(e).__name__}: {e}"})

    def _lookup_item(self, name: str) -> dict[str, Any]:
        sku, note = match_item(name, self.inventory)
        if sku is None:
            return {"name": name, "in_catalog": False, "catalog": sorted(self.inventory)}
        stock, price = self.inventory[sku]
        return {
            "name": name,
            "in_catalog": True,
            "sku": sku,
            "stock": stock,
            "unit_price": price,
            "note": note,
        }

    def _check_stock(self, sku: str, quantity: float) -> dict[str, Any]:
        if sku not in self.inventory:
            return {"sku": sku, "in_catalog": False}
        stock = self.inventory[sku][0]
        return {"sku": sku, "requested": quantity, "stock": stock, "sufficient": quantity <= stock}

    def _compare_price(self, sku: str, unit_price: float, currency: str = "USD") -> dict[str, Any]:
        if sku not in self.inventory:
            return {"sku": sku, "in_catalog": False}
        catalog = self.inventory[sku][1]
        rate = (
            Decimal(1)
            if currency.upper() == "USD"
            else self.policy.fx_rates_to_usd.get(currency.upper())
        )
        if catalog is None or rate is None:
            return {"sku": sku, "catalog_price": catalog, "comparable": False}
        usd = Decimal(str(unit_price)) * rate
        return {
            "sku": sku,
            "unit_price_usd": f"{usd:.2f}",
            "catalog_price": str(catalog),
            "pct_vs_catalog": f"{(usd - catalog) / catalog:+.1%}",
        }

    def _invoice_history(self, vendor_name: str) -> dict[str, Any]:
        rows = self.conn.execute(
            "SELECT invoice_number_norm AS invoice_number, total, currency, status, created_at "
            "FROM invoices WHERE vendor_norm = ? ORDER BY id DESC LIMIT 10",
            (normalize_vendor(vendor_name),),
        ).fetchall()
        return {"vendor": vendor_name, "prior_invoices": [dict(r) for r in rows]}


# ---------- the critic's tools ----------

CRITIC_TOOL_SPECS: list[dict[str, Any]] = [
    *TOOL_SPECS,
    {
        "type": "function",
        "function": {
            "name": "recompute_totals",
            "description": "Recompute this invoice's arithmetic in code: each line "
            "(quantity x unit price vs the stated amount), the lines' sum, and subtotal + "
            "tax + shipping vs the stated total.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "source_lines",
            "description": "Return the lines of the source document that contain a phrase "
            "(case-insensitive), with line numbers, to confirm what the invoice says.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
]

SUBMIT_REVIEW_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_review",
        "description": "Submit your review of the decision and finish.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["agree", "object"]},
                "objections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific objections; empty if you agree.",
                },
                "summary": {"type": "string"},
            },
            "required": ["verdict", "objections", "summary"],
            "additionalProperties": False,
        },
    },
}


class CriticTools(InvestigatorTools):
    """The investigator's read-only tools, plus two bound to the invoice under review,
    so the critic can check facts instead of taking the decision's word for them."""

    def __init__(self, base: InvestigatorTools, invoice: Any, document: str | None):
        super().__init__(base.conn, base.inventory, base.policy)
        self.invoice = invoice
        self.document = document or ""

    def _recompute_totals(self) -> dict[str, Any]:
        inv = self.invoice
        cents = Decimal("0.01")
        lines, line_sum = [], Decimal(0)
        for li in inv.line_items:
            computed = (
                li.quantity * li.unit_price
                if li.quantity is not None and li.unit_price is not None
                else None
            )
            amount = li.amount if li.amount is not None else computed
            line_sum += amount or Decimal(0)
            lines.append(
                {
                    "item": li.raw_name,
                    "quantity": li.quantity,
                    "unit_price": li.unit_price,
                    "stated_amount": li.amount,
                    "computed_amount": computed,
                    "matches": li.amount is None
                    or computed is None
                    or abs(li.amount - computed) <= cents,
                }
            )
        base = inv.subtotal if inv.subtotal is not None else line_sum
        computed_total = base + (inv.tax_amount or 0) + (inv.shipping or 0)
        return {
            "currency": inv.currency or "USD",
            "lines": lines,
            "lines_sum": line_sum,
            "subtotal_stated": inv.subtotal,
            "subtotal_matches_lines": inv.subtotal is None or abs(inv.subtotal - line_sum) <= cents,
            "tax": inv.tax_amount,
            "shipping": inv.shipping,
            "total_stated": inv.total,
            "total_computed": computed_total,
            "difference": None if inv.total is None else inv.total - computed_total,
        }

    def _source_lines(self, text: str) -> dict[str, Any]:
        needle = (text or "").strip().lower()
        lines = self.document.splitlines()
        if not needle:
            return {"error": "give a phrase to look for"}
        matches = [
            {"line": n, "text": line.strip()}
            for n, line in enumerate(lines, 1)
            if needle in line.lower()
        ]
        return {"query": text, "matches": matches[:8], "document_lines": len(lines)}
