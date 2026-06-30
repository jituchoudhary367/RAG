"""
Grafana Dashboard Generator
============================
Programmatically generates a Grafana dashboard JSON definition for the
RAG pipeline observability stack.

The generated dashboard includes panels for:
  • End-to-end latency (avg, P95, P99)
  • Per-stage latency breakdown
  • Token usage and cost per hour / day
  • Retrieval quality (chunk count, top scores)
  • Failure rate and error breakdown
  • Hallucination score distribution

The JSON can be imported directly into Grafana via the UI or provisioned
automatically via the Grafana provisioning API.

Usage
-----
::

    generator = GrafanaDashboardGenerator()
    dashboard_json = generator.generate()
    generator.save("/etc/grafana/provisioning/dashboards/rag.json")

    # Or push via the Grafana HTTP API
    generator.push(grafana_url="http://localhost:3000", api_key="...")
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import requests as _requests
    _REQUESTS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _REQUESTS_AVAILABLE = False


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class DashboardConfig:
    title: str = "RAG Pipeline Observability"
    uid: str = "rag-observability-v1"
    refresh: str = "30s"
    prometheus_datasource: str = "Prometheus"
    namespace: str = "rag"                # must match MetricsCollector namespace
    environment: str = "production"
    tags: list[str] = field(default_factory=lambda: ["rag", "llm", "observability"])


# ------------------------------------------------------------------
# Panel builders
# ------------------------------------------------------------------

def _stat_panel(
    title: str,
    expr: str,
    unit: str = "ms",
    grid_pos: Optional[dict] = None,
    panel_id: int = 1,
    thresholds: Optional[list[dict]] = None,
) -> dict:
    return {
        "id": panel_id,
        "type": "stat",
        "title": title,
        "gridPos": grid_pos or {"h": 4, "w": 4, "x": 0, "y": 0},
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "thresholds": {
                    "mode": "absolute",
                    "steps": thresholds or [
                        {"color": "green", "value": None},
                        {"color": "yellow", "value": 800},
                        {"color": "red",    "value": 2000},
                    ],
                },
                "color": {"mode": "thresholds"},
            }
        },
        "targets": [{"expr": expr, "instant": True, "datasource": {"type": "prometheus"}}],
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background"},
    }


def _timeseries_panel(
    title: str,
    targets: list[dict],
    unit: str = "ms",
    grid_pos: Optional[dict] = None,
    panel_id: int = 1,
) -> dict:
    return {
        "id": panel_id,
        "type": "timeseries",
        "title": title,
        "gridPos": grid_pos or {"h": 8, "w": 12, "x": 0, "y": 0},
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {"lineWidth": 2, "fillOpacity": 10},
            }
        },
        "targets": targets,
        "options": {"tooltip": {"mode": "multi"}},
    }


def _histogram_panel(title: str, expr: str, unit: str, grid_pos: dict, panel_id: int) -> dict:
    return {
        "id": panel_id,
        "type": "histogram",
        "title": title,
        "gridPos": grid_pos,
        "fieldConfig": {"defaults": {"unit": unit}},
        "targets": [{"expr": expr, "datasource": {"type": "prometheus"}}],
    }


def _table_panel(title: str, targets: list[dict], grid_pos: dict, panel_id: int) -> dict:
    return {
        "id": panel_id,
        "type": "table",
        "title": title,
        "gridPos": grid_pos,
        "targets": targets,
        "options": {"sortBy": [{"displayName": "Value", "desc": True}]},
    }


def _row_panel(title: str, y: int, panel_id: int) -> dict:
    return {
        "id": panel_id,
        "type": "row",
        "title": title,
        "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
        "collapsed": False,
    }


# ------------------------------------------------------------------
# Dashboard generator
# ------------------------------------------------------------------

class GrafanaDashboardGenerator:
    """
    Generate a Grafana dashboard JSON for RAG pipeline observability.
    """

    def __init__(self, config: Optional[DashboardConfig] = None) -> None:
        self.cfg = config or DashboardConfig()
        self._panel_id = 0

    def _next_id(self) -> int:
        self._panel_id += 1
        return self._panel_id

    def _expr(self, metric: str, labels: str = "", fn: str = "") -> str:
        ns = self.cfg.namespace
        base = f"{ns}_{metric}"
        if labels:
            base += f"{{{labels}}}"
        return f"{fn}({base}[5m])" if fn else base

    # ------------------------------------------------------------------
    def generate(self) -> dict:
        """Return the full Grafana dashboard dict."""
        cfg = self.cfg
        ns  = cfg.namespace
        panels: list[dict] = []
        y = 0

        # ── Row: Overview Stats ──────────────────────────────────────
        panels.append(_row_panel("Overview", y, self._next_id())); y += 1

        panels.append(_stat_panel(
            "Avg Latency", f"avg_over_time({ns}_latency_ms{{stage='total'}}[5m])",
            "ms", {"h": 4, "w": 4, "x": 0, "y": y}, self._next_id(),
            thresholds=[{"color": "green"}, {"color": "yellow", "value": 800}, {"color": "red", "value": 2000}],
        ))
        panels.append(_stat_panel(
            "P95 Latency", f"histogram_quantile(0.95, rate({ns}_latency_ms_bucket[5m]))",
            "ms", {"h": 4, "w": 4, "x": 4, "y": y}, self._next_id(),
            thresholds=[{"color": "green"}, {"color": "yellow", "value": 1400}, {"color": "red", "value": 5000}],
        ))
        panels.append(_stat_panel(
            "Failure Rate", f"rate({ns}_errors_total[5m]) / rate({ns}_requests_total[5m]) * 100",
            "percent", {"h": 4, "w": 4, "x": 8, "y": y}, self._next_id(),
            thresholds=[{"color": "green"}, {"color": "yellow", "value": 5}, {"color": "red", "value": 15}],
        ))
        panels.append(_stat_panel(
            "Hallucination Rate", f"avg_over_time({ns}_hallucination_score_sum[5m]) / avg_over_time({ns}_hallucination_score_count[5m]) * 100",
            "percent", {"h": 4, "w": 4, "x": 12, "y": y}, self._next_id(),
            thresholds=[{"color": "green"}, {"color": "yellow", "value": 5}, {"color": "red", "value": 15}],
        ))
        panels.append(_stat_panel(
            "Cost/Hour (USD)", f"sum(rate({ns}_cost_usd_total[1h]))",
            "currencyUSD", {"h": 4, "w": 4, "x": 16, "y": y}, self._next_id(),
            thresholds=[{"color": "green"}, {"color": "yellow", "value": 5}, {"color": "red", "value": 10}],
        ))
        panels.append(_stat_panel(
            "Tokens/Hour", f"sum(rate({ns}_tokens_total[1h]))",
            "short", {"h": 4, "w": 4, "x": 20, "y": y}, self._next_id(),
        ))
        y += 4

        # ── Row: Latency ─────────────────────────────────────────────
        panels.append(_row_panel("Latency", y, self._next_id())); y += 1
        panels.append(_timeseries_panel(
            "Latency Percentiles (ms)",
            targets=[
                {"expr": f"histogram_quantile(0.50, rate({ns}_latency_ms_bucket[5m]))", "legendFormat": "P50"},
                {"expr": f"histogram_quantile(0.95, rate({ns}_latency_ms_bucket[5m]))", "legendFormat": "P95"},
                {"expr": f"histogram_quantile(0.99, rate({ns}_latency_ms_bucket[5m]))", "legendFormat": "P99"},
            ],
            unit="ms", grid_pos={"h": 8, "w": 12, "x": 0, "y": y}, panel_id=self._next_id(),
        ))
        panels.append(_timeseries_panel(
            "Per-Stage Latency (ms)",
            targets=[
                {"expr": f"avg by (stage) (rate({ns}_latency_ms_sum[5m]) / rate({ns}_latency_ms_count[5m]))", "legendFormat": "{{stage}}"},
            ],
            unit="ms", grid_pos={"h": 8, "w": 12, "x": 12, "y": y}, panel_id=self._next_id(),
        ))
        y += 8

        # ── Row: Cost & Tokens ───────────────────────────────────────
        panels.append(_row_panel("Cost & Token Usage", y, self._next_id())); y += 1
        panels.append(_timeseries_panel(
            "Cost per Hour (USD)",
            targets=[{"expr": f"sum by (model) (rate({ns}_cost_usd_total[1h]))", "legendFormat": "{{model}}"}],
            unit="currencyUSD", grid_pos={"h": 8, "w": 12, "x": 0, "y": y}, panel_id=self._next_id(),
        ))
        panels.append(_timeseries_panel(
            "Token Usage per Minute",
            targets=[
                {"expr": f"sum by (type) (rate({ns}_tokens_total[1m]))", "legendFormat": "{{type}}"},
            ],
            unit="short", grid_pos={"h": 8, "w": 12, "x": 12, "y": y}, panel_id=self._next_id(),
        ))
        y += 8

        # ── Row: Retrieval ───────────────────────────────────────────
        panels.append(_row_panel("Retrieval Quality", y, self._next_id())); y += 1
        panels.append(_timeseries_panel(
            "Retrieved Chunks (avg)",
            targets=[{"expr": f"rate({ns}_retrieved_chunks_sum[5m]) / rate({ns}_retrieved_chunks_count[5m])", "legendFormat": "avg chunks"}],
            unit="short", grid_pos={"h": 8, "w": 12, "x": 0, "y": y}, panel_id=self._next_id(),
        ))
        panels.append(_timeseries_panel(
            "Retrieval Score Distribution",
            targets=[
                {"expr": f"histogram_quantile(0.50, rate({ns}_retrieval_score_bucket[5m]))", "legendFormat": "P50 score"},
                {"expr": f"histogram_quantile(0.95, rate({ns}_retrieval_score_bucket[5m]))", "legendFormat": "P95 score"},
            ],
            unit="percentunit", grid_pos={"h": 8, "w": 12, "x": 12, "y": y}, panel_id=self._next_id(),
        ))
        y += 8

        # ── Row: Hallucination ───────────────────────────────────────
        panels.append(_row_panel("Hallucination & Grounding", y, self._next_id())); y += 1
        panels.append(_timeseries_panel(
            "Hallucination Score (rolling avg)",
            targets=[{"expr": f"rate({ns}_hallucination_score_sum[5m]) / rate({ns}_hallucination_score_count[5m])", "legendFormat": "hallucination score"}],
            unit="percentunit", grid_pos={"h": 8, "w": 12, "x": 0, "y": y}, panel_id=self._next_id(),
        ))
        panels.append(_timeseries_panel(
            "Failure Rate (%)",
            targets=[{"expr": f"sum by (stage) (rate({ns}_errors_total[5m]))", "legendFormat": "{{stage}} errors"}],
            unit="reqps", grid_pos={"h": 8, "w": 12, "x": 12, "y": y}, panel_id=self._next_id(),
        ))

        return {
            "uid":           cfg.uid,
            "title":         cfg.title,
            "tags":          cfg.tags,
            "refresh":       cfg.refresh,
            "schemaVersion": 38,
            "version":       1,
            "panels":        panels,
            "time":          {"from": "now-6h", "to": "now"},
            "timepicker":    {},
        }

    def save(self, path: str | Path) -> None:
        """Save dashboard JSON to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        dashboard = self.generate()
        # Grafana provisioning wrapper
        payload = {
            "dashboard": dashboard,
            "overwrite": True,
            "folderId":  0,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Dashboard saved to '%s'.", p)

    def push(self, grafana_url: str, api_key: str) -> bool:
        """Push dashboard to Grafana via HTTP API."""
        if not _REQUESTS_AVAILABLE:
            raise RuntimeError("requests package required. pip install requests")
        payload = {"dashboard": self.generate(), "overwrite": True, "folderId": 0}
        resp = _requests.post(
            f"{grafana_url.rstrip('/')}/api/dashboards/db",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=30,
        )
        if resp.status_code == 200:
            logger.info("Dashboard pushed to Grafana: %s", resp.json().get("url", ""))
            return True
        logger.error("Grafana push failed: %d %s", resp.status_code, resp.text[:200])
        return False
