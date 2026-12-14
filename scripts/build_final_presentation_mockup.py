"""Build a visual mockup package for the final project presentation.

The output is not the final PPTX. It is a generation-ready storyboard:

- exact slide text
- visual direction per slide
- light dashboard-compatible style guide
- generated chart/diagram assets
- HTML visual mockup
- JSON data spec for a later PPTX builder
"""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation_planning" / "mockup_final_presentation_2026_06_16"
ASSETS = OUT / "assets"


STYLE = {
    "name": "Light Grid Advisory",
    "slide_size": "16:9",
    "background": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_alt": "#EEF6F8",
    "ink": "#102033",
    "muted": "#64748B",
    "grid": "#CBD5E1",
    "cyan": "#38BDF8",
    "cyan_dark": "#0E7490",
    "cyan_pale": "#E0F7FF",
    "green": "#22C55E",
    "green_pale": "#DCFCE7",
    "yellow": "#EAB308",
    "yellow_pale": "#FEF9C3",
    "red": "#EF4444",
    "red_pale": "#FEE2E2",
    "purple": "#8B5CF6",
    "purple_pale": "#EDE9FE",
    "blue": "#2563EB",
    "blue_pale": "#DBEAFE",
    "font_title": "Aptos Display / Calibri Light",
    "font_body": "Aptos / Calibri",
}


def ensure_dirs() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)


def wrap(text: str, width: int = 38) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def savefig(path: Path) -> None:
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=STYLE["background"])
    plt.close()


def rounded_box(ax, xy, wh, text, fc, ec="#D5E1EA", color=None, size=12, weight="bold"):
    color = color or STYLE["ink"]
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.045",
        linewidth=1.5,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=color,
        weight=weight,
        linespacing=1.15,
    )
    return patch


def arrow(ax, start, end, color=None, rad=0.0):
    color = color or STYLE["cyan_dark"]
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=18,
        lw=2.0,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def make_architecture() -> Path:
    path = ASSETS / "architecture_overview.png"
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.05, 0.93, "End-to-End Grid EV Advisory Digital Twin", fontsize=22, weight="bold", color=STYLE["ink"])
    ax.text(0.05, 0.885, "Offline truth generation feeds a versioned surrogate and conservative runtime advisory layer.", fontsize=12, color=STYLE["muted"])

    boxes = [
        (0.05, 0.62, 0.22, 0.16, "Scenario\nFactory", STYLE["cyan_pale"]),
        (0.31, 0.62, 0.22, 0.16, "AC-PF / OPF\nLabels", STYLE["purple_pale"]),
        (0.57, 0.62, 0.22, 0.16, "Balanced\nData Lake", STYLE["green_pale"]),
        (0.31, 0.34, 0.22, 0.16, "Temporal\nSurrogate", STYLE["blue_pale"]),
        (0.57, 0.34, 0.22, 0.16, "UQ / OOD /\nPolicy Gates", STYLE["yellow_pale"]),
        (0.83, 0.34, 0.12, 0.16, "API", STYLE["cyan_pale"]),
        (0.62, 0.10, 0.16, 0.14, "Dashboard\nAudit", STYLE["surface"]),
        (0.82, 0.10, 0.13, 0.14, "EV-side\nAPI Boundary", STYLE["surface"]),
    ]
    centers = {}
    for x, y, w, h, label, fc in boxes:
        rounded_box(ax, (x, y), (w, h), label, fc, size=13)
        centers[label] = (x + w / 2, y + h / 2)

    arrow(ax, (0.27, 0.70), (0.31, 0.70))
    arrow(ax, (0.53, 0.70), (0.57, 0.70))
    arrow(ax, (0.68, 0.62), (0.42, 0.50), rad=0.1)
    arrow(ax, (0.53, 0.42), (0.57, 0.42))
    arrow(ax, (0.79, 0.42), (0.83, 0.42))
    arrow(ax, (0.89, 0.34), (0.70, 0.24), rad=-0.1)
    arrow(ax, (0.89, 0.34), (0.885, 0.24))

    rounded_box(
        ax,
        (0.05, 0.08),
        (0.48, 0.20),
        "Scientific control:\nSolved PF/OPF labels are training targets,\nnot runtime input features.\n\nRuntime decision:\nOK / CAUTIOUS / REJECT + reasons + audit.",
        "#F8FAFC",
        size=10.5,
        weight="normal",
    )
    savefig(path)
    return path


def make_class_balance() -> Path:
    path = ASSETS / "class_balance_before_after.png"
    labels = ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"]
    raw = [17.4, 24.6, 51.1, 6.9]
    balanced = [33.3, 33.3, 33.3, 0.0]
    colors = [STYLE["green"], STYLE["yellow"], STYLE["red"], STYLE["muted"]]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    x = range(len(labels))
    ax.bar([i - 0.18 for i in x], raw, width=0.34, label="Raw empirical", color=[c + "AA" for c in colors])
    ax.bar([i + 0.18 for i in x], balanced, width=0.34, label="Accepted temporal", color=colors)
    ax.set_ylim(0, 58)
    ax.set_ylabel("Class share (%)", color=STYLE["muted"])
    ax.set_xticks(list(x), labels)
    ax.set_title("Primary-Class Balance: Before and After", loc="left", fontsize=18, weight="bold", color=STYLE["ink"])
    ax.text(0, 54.5, "Accepted dataset balances SAFE / NEAR / VIOLATION; INFEASIBLE remains status evidence.", color=STYLE["muted"], fontsize=10.5)
    ax.grid(axis="y", color=STYLE["grid"], alpha=0.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", colors=STYLE["muted"])
    ax.legend(frameon=False, loc="upper right")
    for i, v in enumerate(raw):
        ax.text(i - 0.18, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9, color=STYLE["muted"])
    for i, v in enumerate(balanced):
        if v:
            ax.text(i + 0.18, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9, color=STYLE["ink"], weight="bold")
    savefig(path)
    return path


def make_model_safety() -> Path:
    path = ASSETS / "model_safety_false_safe.png"
    models = ["Persistence", "Time-index\nmean", "Ridge", "HistGB", "GConvGRU", "EdgeTemporal\nPFNet"]
    false_safe = [1.0000, 1.0000, 0.6975, 0.7503, 0.3206, 0.3012]
    violation_recall = [0.0000, 0.0000, 0.2622, 0.1255, 0.6598, 0.6981]
    fig, ax = plt.subplots(figsize=(11.5, 5.7))
    x = list(range(len(models)))
    ax.bar(x, false_safe, color=[STYLE["red"], STYLE["red"], "#F97316", "#F97316", STYLE["yellow"], STYLE["green"]], alpha=0.88, label="False-safe rate")
    ax.plot(x, violation_recall, marker="o", ms=9, lw=2.5, color=STYLE["blue"], label="Violation recall")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x, models)
    ax.set_title("Safety View: Low False-Safe Matters More Than Raw Accuracy", loc="left", fontsize=16, weight="bold", color=STYLE["ink"], pad=18)
    ax.text(-0.48, 1.035, "Lower false-safe is better; higher violation recall is better.", fontsize=10.5, color=STYLE["muted"])
    ax.grid(axis="y", color=STYLE["grid"], alpha=0.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", colors=STYLE["muted"])
    ax.legend(frameon=False, loc="upper right")
    for i, v in enumerate(false_safe):
        ax.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=9, color=STYLE["ink"], weight="bold")
    fig.subplots_adjust(top=0.82)
    savefig(path)
    return path


def make_opf_canary() -> Path:
    path = ASSETS / "opf_canary_progression.png"
    runs = ["Initial\ncontract", "Fresh\n100", "Radialized\n1", "Filtered\n20", "Filtered\n20b"]
    valid = [0.0, 38.6, 100.0, 53.8, 80.0]
    rows = [70, 70, 1, 13, 20]
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    colors = [STYLE["red"], "#F97316", STYLE["green"], STYLE["yellow"], STYLE["green"]]
    ax.bar(runs, valid, color=colors, alpha=0.9)
    ax.axhline(50, color=STYLE["cyan_dark"], ls="--", lw=2, label="Readiness gate: 50%+ valid")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Valid regression labels (%)", color=STYLE["muted"])
    ax.set_title("OPF AC-EV Canary Progression", loc="left", fontsize=16, weight="bold", color=STYLE["ink"], pad=18)
    ax.grid(axis="y", color=STYLE["grid"], alpha=0.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", colors=STYLE["muted"])
    ax.legend(frameon=False, loc="upper right")
    for i, (v, n) in enumerate(zip(valid, rows)):
        ax.text(i, v + 2.5, f"{v:.1f}%\n(n={n})", ha="center", fontsize=9, color=STYLE["ink"], weight="bold")
    fig.subplots_adjust(top=0.82)
    savefig(path)
    return path


def make_sequence_diagram() -> Path:
    path = ASSETS / "temporal_sequence_48_steps.png"
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.03, 0.92, "Temporal PF Surrogate: 48-Step Schedule -> 48-Step Grid Response", fontsize=18, weight="bold", color=STYLE["ink"])
    ax.text(0.03, 0.865, "A sequence is one complete all48 trajectory for a root, area, and scenario.", fontsize=11, color=STYLE["muted"])
    # input bars
    for i in range(48):
        x = 0.05 + i * 0.0075
        h = 0.09 + 0.11 * (0.5 + 0.5 * math.sin(i / 4.5))
        ax.add_patch(Rectangle((x, 0.56), 0.0047, h, facecolor=STYLE["cyan"], edgecolor="none", alpha=0.85))
    rounded_box(ax, (0.05, 0.39), (0.34, 0.09), "Input: base P/Q + EV P/Q + topology", STYLE["cyan_pale"], size=11)
    rounded_box(ax, (0.43, 0.48), (0.16, 0.16), "Temporal\nGNN", STYLE["purple_pale"], size=13)
    arrow(ax, (0.39, 0.56), (0.43, 0.56))
    arrow(ax, (0.59, 0.56), (0.64, 0.56))
    for i in range(48):
        x = 0.65 + i * 0.0066
        h = 0.09 + 0.09 * (0.5 + 0.5 * math.cos(i / 5.0))
        color = STYLE["green"] if i < 20 else STYLE["yellow"] if i < 36 else STYLE["red"]
        ax.add_patch(Rectangle((x, 0.56), 0.0042, h, facecolor=color, edgecolor="none", alpha=0.86))
    rounded_box(ax, (0.64, 0.39), (0.31, 0.09), "Output: voltage, loading, stress class", STYLE["green_pale"], size=11)
    ax.text(0.05, 0.22, "Horizon: 48 half-hour steps", fontsize=12, color=STYLE["ink"], weight="bold")
    ax.text(0.05, 0.17, "Split: area-held-out to avoid geography leakage", fontsize=11, color=STYLE["muted"])
    ax.text(0.64, 0.22, "Targets: node voltage + edge/trafo loading", fontsize=12, color=STYLE["ink"], weight="bold")
    ax.text(0.64, 0.17, "Decision metrics: false-safe, violation recall, macro F1", fontsize=11, color=STYLE["muted"])
    savefig(path)
    return path


def make_api_counter_offer() -> Path:
    path = ASSETS / "api_counter_offer_flow.png"
    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.04, 0.92, "Runtime Advisory API: From Proposal to Evidence-Backed Response", fontsize=18, weight="bold", color=STYLE["ink"])
    blocks = [
        (0.04, 0.58, 0.19, 0.17, "EV-side\nproposal\n48 steps", STYLE["cyan_pale"]),
        (0.28, 0.58, 0.18, 0.17, "Feature\nbuilder\nsnapshot", STYLE["blue_pale"]),
        (0.51, 0.58, 0.18, 0.17, "Model +\nUQ/OOD\ngates", STYLE["purple_pale"]),
        (0.74, 0.58, 0.20, 0.17, "Policy\nverdict +\naudit", STYLE["yellow_pale"]),
    ]
    for b in blocks:
        rounded_box(ax, (b[0], b[1]), (b[2], b[3]), b[4], b[5], size=12)
    for sx, ex in [(0.23, 0.28), (0.46, 0.51), (0.69, 0.74)]:
        arrow(ax, (sx, 0.665), (ex, 0.665))
    rounded_box(ax, (0.12, 0.25), (0.25, 0.13), "Response includes:\nverdict, reasons, versions", STYLE["surface"], size=11)
    rounded_box(ax, (0.42, 0.25), (0.25, 0.13), "Counter-offer:\nallowed kW/windows", STYLE["green_pale"], size=11)
    rounded_box(ax, (0.72, 0.25), (0.22, 0.13), "EV-side uses\nconstraints in RL", STYLE["surface"], size=11)
    arrow(ax, (0.84, 0.58), (0.55, 0.38), rad=-0.15)
    arrow(ax, (0.67, 0.315), (0.72, 0.315))
    ax.text(0.04, 0.10, "Boundary: the grid side advises and exposes constraints; it does not directly dispatch customer charging.", fontsize=11.5, color=STYLE["muted"])
    savefig(path)
    return path


def make_testing_pyramid() -> Path:
    path = ASSETS / "testing_validation_pyramid.png"
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.05, 0.93, "Testing and Validation Layers", fontsize=18, weight="bold", color=STYLE["ink"])
    levels = [
        (0.20, 0.10, 0.60, 0.13, "Data contracts: files, schemas, complete all48 sequences", STYLE["cyan_pale"]),
        (0.25, 0.27, 0.50, 0.13, "Model metrics: MAE, macro F1, false-safe, violation recall", STYLE["green_pale"]),
        (0.30, 0.44, 0.40, 0.13, "OPF validation: SOCP slack + post-AC-PF", STYLE["purple_pale"]),
        (0.35, 0.61, 0.30, 0.13, "Runtime API: schema, gates, audit", STYLE["yellow_pale"]),
        (0.40, 0.78, 0.20, 0.10, "Dashboard QA", STYLE["surface"]),
    ]
    for x, y, w, h, label, fc in levels:
        rounded_box(ax, (x, y), (w, h), label, fc, size=11)
    savefig(path)
    return path


def make_assets() -> dict[str, str]:
    return {
        "architecture_overview": str(make_architecture().relative_to(OUT)),
        "class_balance": str(make_class_balance().relative_to(OUT)),
        "model_safety": str(make_model_safety().relative_to(OUT)),
        "opf_canary": str(make_opf_canary().relative_to(OUT)),
        "temporal_sequence": str(make_sequence_diagram().relative_to(OUT)),
        "api_counter_offer": str(make_api_counter_offer().relative_to(OUT)),
        "testing_pyramid": str(make_testing_pyramid().relative_to(OUT)),
    }


SLIDES = [
    {
        "n": 1,
        "title": "Smart Grid Optimization for Demand Response with EV Load Integration",
        "subtitle": "Grid EV Advisory Digital Twin with Physics-Labeled Temporal Surrogates and OPF-Aware Counter-Offers",
        "layout": "title",
        "bullets": ["Presented by: Raya El Said and Youssef Azzam", "Supervised by: Dr. Samer Ibrahim"],
        "visual": "Light title page with subtle feeder lines and EV/grid nodes.",
    },
    {
        "n": 2,
        "title": "Presentation Roadmap",
        "layout": "agenda",
        "bullets": [
            "Problem and motivation",
            "Aim and objectives",
            "Literature and design basis",
            "System architecture and methodology",
            "Data lake, PF/OPF labels, and temporal surrogate",
            "Runtime advisory API, dashboard, testing, and results",
            "Cost, timetable, limitations, and conclusion",
        ],
        "visual": "Numbered agenda grid.",
    },
    {
        "n": 3,
        "title": "EV Charging Schedules Can Be Operationally Valid but Electrically Unsafe",
        "layout": "split",
        "bullets": [
            "EV aggregators optimize users, stations, energy demand, and timing.",
            "Distribution grids are constrained by voltage, line loading, transformer loading, and feasibility margins.",
            "A schedule can be good for users and still unsafe for the feeder.",
            "The project translates EV charging intent into grid-side risk and actionable constraints.",
        ],
        "visual": "Two-column EV-side vs grid-side translation gap.",
    },
    {
        "n": 4,
        "title": "The Speed-Safety-Trust Trade-Off",
        "layout": "concept",
        "bullets": [
            "AC-PF/OPF gives physical meaning but is too slow for broad interactive scenario screening.",
            "Pure AI is fast but unsafe if it returns confident false-safe decisions.",
            "Operators need margins, reasons, counter-offers, and audit records.",
            "The system combines physics labels, temporal surrogates, UQ/OOD gates, OPF repair labels, and dashboard explanations.",
        ],
        "visual": "Triangle: speed, physical validity, explainability.",
    },
    {
        "n": 5,
        "title": "Project Aim",
        "layout": "statement",
        "bullets": [
            "Design, implement, and evaluate a grid-side advisory digital twin.",
            "Input: a 48-step EV/load schedule for an area or station context.",
            "Output: grid-risk class, voltage/loading predictions, UQ/OOD flags, reasons, and counter-offer constraints.",
            "Scope: decision support and advisory evidence, not automatic utility dispatch.",
        ],
        "visual": "Input -> Grid advisory -> Evidence-backed response.",
    },
    {
        "n": 6,
        "title": "Measurable Project Objectives",
        "layout": "tiles",
        "bullets": [
            "Build a V3 all48 data lake from representative LV grid scenarios.",
            "Generate AC-PF labels for voltages, loading, transformer stress, and risk classes.",
            "Create a primary-class-balanced training dataset for SAFE / NEAR / VIOLATION.",
            "Train static and temporal surrogate models for PF response.",
            "Implement OPF-aware label workflow for schedule repair.",
            "Add UQ, OOD, policy, and physics gates.",
            "Expose typed runtime API and operator dashboard.",
            "Keep audit, version metadata, and reproducibility as first-class outputs.",
        ],
        "visual": "2x4 objective tile layout.",
    },
    {
        "n": 7,
        "title": "Application Context: Grid Operator and EV Aggregator",
        "layout": "stakeholder",
        "bullets": [
            "Grid operator: safe voltage/loading operation, escalation, and traceability.",
            "EV aggregator: schedule approval, constraints, and counter-offers.",
            "Dashboard operator: readable evidence rather than raw model internals.",
            "EV-side optimizer: consumes grid constraints through the API boundary.",
        ],
        "visual": "Stakeholder map: EV Aggregator -> Advisory API -> Grid Digital Twin -> Operator Dashboard.",
    },
    {
        "n": 8,
        "title": "Research Basis Behind the Design",
        "layout": "matrix",
        "bullets": [
            "AC-PF/OPF semantics: pandapower and MATPOWER.",
            "Radial branch-flow SOCP: Farivar-Low and Gan-Low.",
            "Grid-constrained EV charging: Sundstrom-Binding style controllable-load formulation.",
            "Temporal GNNs: DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, GConvGRU/GConvLSTM.",
            "Safety controls: conformal prediction, OOD detection, policy gating.",
        ],
        "visual": "Research -> Implementation choice matrix.",
    },
    {
        "n": 9,
        "title": "End-to-End Grid EV Advisory Digital Twin",
        "layout": "image",
        "bullets": [
            "Offline layer: scenario factory, AC-PF labels, OPF repair labels.",
            "Model layer: static/temporal checkpoints, manifests, model cards.",
            "Runtime layer: API, feature builder, model registry, gates, counter-offer, audit.",
            "Dashboard/API boundary: operator evidence and EV-side constraints.",
        ],
        "asset_key": "architecture_overview",
        "visual": "Generated architecture overview diagram.",
    },
    {
        "n": 10,
        "title": "Data Lake: From Raw Roots to Trainable Scenarios",
        "layout": "numbers",
        "bullets": [
            "Primary source: V3 empirical balanced all48 plus older V3 where needed for primary-class balance.",
            "Required files: scenario manifest, injection timeseries, PF node/edge labels, electrical nodes/edges.",
            "A sequence is one complete 48-step trajectory for one root, area, and scenario.",
            "Accepted static rows: 55,755.",
            "Accepted temporal sequences: 62,826.",
            "Classification pool rows: 113,540.",
        ],
        "visual": "Data pipeline from roots to sequences.",
    },
    {
        "n": 11,
        "title": "Balancing the Dataset Around Grid Risk",
        "layout": "image",
        "bullets": [
            "Random sampling produced too many easy/safe cases.",
            "Boundary, near, violation, public-EV, fleet, and diagnostic scenarios were targeted.",
            "Final temporal dataset is primary-class balanced: SAFE / NEAR / VIOLATION = 33.3% each.",
            "INFEASIBLE is preserved as status evidence, not regression target.",
            "Subclasses remain diagnostic metadata, not guaranteed balanced classes.",
        ],
        "asset_key": "class_balance",
        "visual": "Before/after class balance chart.",
    },
    {
        "n": 12,
        "title": "AC-PF Labels: The Physical Ground Truth",
        "layout": "diagram",
        "bullets": [
            "AC power flow generates node voltage, edge loading, transformer loading, and stress labels.",
            "Labels supervise the PF surrogate and define safety/risk classes.",
            "Solved PF labels are never leaked into runtime input features.",
            "The model learns from physical outcomes rather than guessing safety from schedule shape alone.",
        ],
        "visual": "Feeder diagram with voltage/loading labels.",
    },
    {
        "n": 13,
        "title": "OPF-Aware Repair Labels: Radial SOCP + AC-PF Validation",
        "layout": "image",
        "bullets": [
            "Older opf_shift remains a heuristic baseline.",
            "Final opf_ac_ev uses single-step pandapower AC OPF evidence and all48 radial branch-flow SOCP repair labels.",
            "Accepted labels require topology eligibility, solver success, SOCP tightness, energy accounting, and post-control AC-PF validation.",
            "Failures are preserved as auditable statuses, not hidden.",
        ],
        "asset_key": "opf_canary",
        "visual": "OPF progression chart plus repair loop in final PPTX.",
    },
    {
        "n": 14,
        "title": "Methodology: Build Truth, Train Surrogate, Gate Decisions",
        "layout": "process",
        "bullets": [
            "Truth generation: scenario factory plus AC-PF/OPF labels.",
            "Surrogate learning: temporal GNN predicts 48-step physical response.",
            "Runtime advisory: UQ/OOD/policy gates decide OK, CAUTIOUS, REJECT, or counter-offer.",
        ],
        "visual": "Three-lane methodology workflow.",
    },
    {
        "n": 15,
        "title": "Temporal PF Surrogate: 48-Step Schedule to 48-Step Grid Response",
        "layout": "image",
        "bullets": [
            "Input: proposed 48-step injections/schedules.",
            "Output: predicted 48-step voltage, line loading, transformer loading, and stress/risk class.",
            "Area-held-out split prevents geography leakage.",
            "Benchmarked models include statistical baselines, GConvGRU/T-GCN, and EdgeTemporalPFNet.",
        ],
        "asset_key": "temporal_sequence",
        "visual": "Generated 48-step sequence diagram.",
    },
    {
        "n": 16,
        "title": "Model Results: Accuracy Is Not Enough",
        "layout": "image",
        "bullets": [
            "EdgeTemporalPFNet: voltage MAE 0.0099, line MAE 6.2354, macro F1 0.4979, violation recall 0.6981, false-safe 0.3012.",
            "GConvGRU/T-GCN: voltage MAE 0.0109, line MAE 5.2507, macro F1 0.4917, violation recall 0.6598, false-safe 0.3206.",
            "Persistence and time-index mean baselines have false-safe rate 1.0 and are unsafe for approval.",
            "Temporal GNNs are useful, but raw model output still requires gates.",
        ],
        "asset_key": "model_safety",
        "visual": "Generated false-safe and violation-recall chart.",
    },
    {
        "n": 17,
        "title": "Safety Gates Prevent Confident Unsafe Approvals",
        "layout": "flow",
        "bullets": [
            "UQ: prediction intervals for voltage/loading.",
            "OOD: high EV concentration, unusual topology, unfamiliar schedule shape.",
            "Physics gate: checks predicted/evidence fields against hard constraints.",
            "Policy engine maps evidence to OK / CAUTIOUS / REJECT.",
            "Counter-offer engine returns actionable schedule constraints.",
        ],
        "visual": "Model prediction -> UQ -> OOD -> physics -> policy -> verdict.",
    },
    {
        "n": 18,
        "title": "Runtime API: The Contract Between EV Side and Grid Side",
        "layout": "image",
        "bullets": [
            "EV-side submits area/station context, 48-step schedule, energy request, and metadata.",
            "Grid-side returns verdict, risk, UQ/OOD flags, binding constraints, counter-offer, audit ID, and version metadata.",
            "The API exposes grid constraints to EV-side optimization without directly dispatching chargers.",
        ],
        "asset_key": "api_counter_offer",
        "visual": "Generated runtime API flow.",
    },
    {
        "n": 19,
        "title": "From Rejection to Actionable Counter-Offer",
        "layout": "comparison",
        "bullets": [
            "Opaque output: Reject this schedule.",
            "Useful output: thermal headroom, voltage risk, affected window, allowed power envelope, and reevaluation path.",
            "Counter-offers are advisory envelopes, not direct dispatch commands.",
            "EV-side optimizer can adapt schedules using returned constraints.",
        ],
        "visual": "Original schedule vs counter-offer envelope.",
    },
    {
        "n": 20,
        "title": "Dashboard: Evidence for Operators, Not Raw Model Output",
        "layout": "dashboard",
        "bullets": [
            "Role views: Grid Operator, EV Operator, Admin.",
            "Shows topology, station/PCC trace, scenario replay, advisory verdicts, source-status chips, audit IDs, and OPF status.",
            "Missing data is labeled unavailable or partial, not silently shown as zero.",
            "Station views are advisory/source-trace views unless a normalized session ledger is included.",
        ],
        "visual": "Dashboard screenshot or dashboard-inspired layout.",
    },
    {
        "n": 21,
        "title": "System Specifications and Data Contracts",
        "layout": "table",
        "bullets": [
            "Horizon: 48 half-hour timesteps.",
            "Inputs: static node/edge electrical features; base P/Q, EV P/Q, total P/Q.",
            "Targets: node voltage, edge loading, graph stress, class/risk, OPF repair labels.",
            "Split: area-held-out.",
            "Versioning: data, model, OPF contract, API schema, run timestamp.",
        ],
        "visual": "Contract table with input, target, version columns.",
    },
    {
        "n": 22,
        "title": "Testing and Validation Strategy",
        "layout": "image",
        "bullets": [
            "Data tests: required files, complete 48-step sequences, schema consistency, leakage prevention.",
            "Model tests: baseline comparison, area-held-out metrics, false-safe and violation recall.",
            "OPF tests: contract validation, topology eligibility, SOCP tightness, post-AC-PF validation.",
            "Runtime/dashboard tests: schema, gates, counter-offer, audit, role views, source labels.",
        ],
        "asset_key": "testing_pyramid",
        "visual": "Generated validation pyramid.",
    },
    {
        "n": 23,
        "title": "Evaluation Snapshot",
        "layout": "cards",
        "bullets": [
            "62,826 accepted temporal sequences.",
            "55,755 accepted static rows.",
            "SAFE/NEAR/VIOLATION temporal balance: 33.3% each.",
            "EdgeTemporalPFNet measured false-safe: 0.3012.",
            "GConvGRU measured line MAE: 5.2507.",
            "Filtered OPF canary: 80% valid regression labels in 20-row evidence batch.",
        ],
        "visual": "Four to six evidence cards with measured/canary labels.",
    },
    {
        "n": 24,
        "title": "Main Contributions",
        "layout": "cards",
        "bullets": [
            "Grid-side EV advisory architecture connecting schedules to feeder physics.",
            "V3 all48 physics-labeled dataset with primary-class balancing.",
            "Temporal PF surrogate benchmark for 48-to-48 schedule evaluation.",
            "Safety-aware evaluation using false-safe rate, violation recall, and UQ/OOD gates.",
            "OPF AC-EV repair label contract using radial SOCP and post-AC-PF validation.",
            "Runtime advisory API and role-aware dashboard with source-status semantics.",
        ],
        "visual": "2x3 contribution card grid.",
    },
    {
        "n": 25,
        "title": "Cost and Resource Analysis",
        "layout": "table",
        "bullets": [
            "Local workstation compute: cache building, analysis, model training.",
            "Distributed CPU sessions: scenario generation and OPF labeling.",
            "Storage: V3 datasets, temporal cache, checkpoints, dashboard artifacts.",
            "Open-source software stack reduces licensing cost but increases engineering and data-management effort.",
        ],
        "visual": "Cost category table.",
    },
    {
        "n": 26,
        "title": "Timetable and Work Plan",
        "layout": "timeline",
        "bullets": [
            "Problem definition and architecture.",
            "Scenario factory and AC-PF labeling.",
            "Data lake, cleaning, balancing, and manifests.",
            "Static and temporal surrogate notebooks.",
            "OPF AC-EV repair workflow.",
            "Runtime advisory API.",
            "Dashboard and role-based evidence UI.",
            "Final evaluation, thesis, and presentation.",
        ],
        "visual": "Horizontal Gantt-style timeline.",
    },
    {
        "n": 27,
        "title": "Limitations and How We Addressed Them",
        "layout": "table",
        "bullets": [
            "Subclass balance is not perfect -> use primary-class balance and retain subclass diagnostics.",
            "Temporal models have false-safe risk -> use UQ/OOD/policy gates.",
            "Radial SOCP is a relaxation -> use tightness checks and post-AC-PF validation.",
            "Some topologies are not applicable -> preserve auditable status taxonomy.",
            "EV-side RL is separate -> integrate through typed API boundary.",
        ],
        "visual": "Challenge-to-mitigation table.",
    },
    {
        "n": 28,
        "title": "What the System Does and Does Not Claim",
        "layout": "does_does_not",
        "bullets": [
            "Does: evaluate EV schedules against grid constraints.",
            "Does: predict voltage/loading risk and provide conservative verdicts.",
            "Does: return counter-offers, audit IDs, and version metadata.",
            "Does not: directly dispatch chargers or replace the grid operator.",
            "Does not: claim globally exact nonlinear AC OPF for every schedule.",
            "Does not: use solved labels as runtime inputs or claim subclass-perfect balance.",
        ],
        "visual": "Two-column does/does-not table.",
    },
    {
        "n": 29,
        "title": "Conclusion",
        "layout": "summary",
        "bullets": [
            "The project turns EV charging schedules into grid-aware advisory decisions.",
            "It combines physics-labeled data, temporal GNN surrogates, OPF repair labels, and runtime safety gates.",
            "The central contribution is decision support with margins, uncertainty, constraints, and auditability.",
            "The final system gives EV-side planners a way to adapt schedules without hiding grid limits.",
        ],
        "visual": "Schedule -> predict -> gate -> repair/counter-offer -> audit/dashboard.",
    },
    {
        "n": 30,
        "title": "Key References",
        "layout": "references",
        "bullets": [
            "pandapower and MATPOWER for AC-PF/OPF semantics.",
            "Farivar-Low and Gan-Low for radial branch-flow SOCP relaxation.",
            "Sundstrom-Binding for EV charging with distribution-grid constraints.",
            "DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, GConvGRU/GConvLSTM for temporal graph learning.",
            "Conformal prediction and OOD literature for runtime safety gates.",
        ],
        "visual": "Grouped bibliography cards.",
    },
    {
        "n": 31,
        "title": "Thank You",
        "layout": "closing",
        "bullets": ["Questions?"],
        "visual": "Clean closing slide with subtle grid line motif.",
    },
]


BACKUPS = [
    {
        "title": "Backup A: What Is a 48-Step Temporal Sequence?",
        "bullets": [
            "A scenario is one proposed load/EV/PF case.",
            "A sequence is one complete all48 trajectory for a root, area, and scenario.",
            "It contains 48 half-hour timesteps.",
            "Node/edge/timestep rows collapse into one trainable temporal object.",
        ],
    },
    {
        "title": "Backup B: OPF Label Status Taxonomy",
        "bullets": [
            "solved",
            "solver infeasible",
            "formulation not applicable",
            "post-PF infeasible",
            "relaxation failed validation",
            "no controllable EV",
            "no stress / no action needed",
        ],
    },
    {
        "title": "Backup C: Example Advisory Response",
        "bullets": [
            "Request: area, station, 48-step schedule, requested energy.",
            "Response: verdict, reasons, UQ/OOD, counter-offer, audit ID.",
            "All responses carry model/data/API version metadata.",
        ],
    },
]


def render_slide_card(slide: dict, assets: dict[str, str]) -> str:
    number = slide["n"]
    title = slide["title"]
    bullets = "".join(f"<li>{b}</li>" for b in slide["bullets"])
    asset_html = ""
    asset_key = slide.get("asset_key")
    if asset_key:
        asset_html = f'<img class="slide-asset" src="{assets[asset_key].replace("\\\\", "/")}" alt="{asset_key}">'
    else:
        asset_html = f'<div class="visual-placeholder">{slide["visual"]}</div>'
    return f"""
    <section class="slide-card">
      <div class="slide-kicker">Slide {number:02d} | {slide['layout']}</div>
      <h2>{title}</h2>
      <div class="slide-grid">
        <div>
          <ul>{bullets}</ul>
        </div>
        <div>{asset_html}</div>
      </div>
      <p class="visual-note"><strong>Visual direction:</strong> {slide['visual']}</p>
    </section>
    """


def build_html(assets: dict[str, str]) -> None:
    cards = "\n".join(render_slide_card(slide, assets) for slide in SLIDES)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Final Presentation Mockup</title>
<style>
:root {{
  --bg: {STYLE['background']};
  --surface: {STYLE['surface']};
  --ink: {STYLE['ink']};
  --muted: {STYLE['muted']};
  --cyan: {STYLE['cyan']};
  --cyan-dark: {STYLE['cyan_dark']};
  --green: {STYLE['green']};
  --yellow: {STYLE['yellow']};
  --red: {STYLE['red']};
  --grid: {STYLE['grid']};
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: linear-gradient(180deg, #F8FAFC 0%, #EEF6F8 100%);
  color: var(--ink);
  font-family: Aptos, Calibri, Segoe UI, Arial, sans-serif;
}}
.page {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 36px 28px 64px;
}}
.hero {{
  background: #FFFFFF;
  border: 1px solid #D8E5EE;
  border-radius: 18px;
  padding: 34px;
  box-shadow: 0 22px 80px rgba(15, 23, 42, 0.10);
}}
.hero h1 {{
  margin: 0;
  font-size: 42px;
  letter-spacing: 0;
}}
.hero p {{ color: var(--muted); font-size: 17px; line-height: 1.55; max-width: 920px; }}
.tokens {{
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 10px;
  margin-top: 22px;
}}
.token {{
  border-radius: 12px;
  padding: 12px;
  border: 1px solid #D8E5EE;
  background: #F8FAFC;
  font-size: 12px;
  color: var(--muted);
}}
.swatch {{
  width: 100%;
  height: 26px;
  border-radius: 9px;
  margin-bottom: 8px;
}}
.slide-card {{
  margin-top: 28px;
  background: var(--surface);
  border: 1px solid #D8E5EE;
  border-radius: 18px;
  padding: 26px;
  box-shadow: 0 14px 55px rgba(15, 23, 42, 0.08);
}}
.slide-kicker {{
  color: var(--cyan-dark);
  text-transform: uppercase;
  letter-spacing: .12em;
  font-weight: 800;
  font-size: 12px;
}}
.slide-card h2 {{
  margin: 8px 0 18px;
  font-size: 30px;
  letter-spacing: 0;
}}
.slide-grid {{
  display: grid;
  grid-template-columns: 0.98fr 1.02fr;
  gap: 24px;
  align-items: center;
}}
ul {{
  margin: 0;
  padding-left: 20px;
  line-height: 1.45;
  font-size: 16px;
}}
li {{ margin: 8px 0; }}
.slide-asset {{
  width: 100%;
  border-radius: 14px;
  border: 1px solid #D8E5EE;
  background: #F8FAFC;
}}
.visual-placeholder {{
  min-height: 230px;
  border-radius: 14px;
  border: 1px dashed #94A3B8;
  background:
    linear-gradient(135deg, rgba(56,189,248,.10), rgba(34,197,94,.10)),
    #F8FAFC;
  color: var(--muted);
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 26px;
  font-size: 16px;
}}
.visual-note {{
  margin: 18px 0 0;
  color: var(--muted);
  font-size: 13px;
}}
.rule {{
  height: 4px;
  width: 120px;
  background: linear-gradient(90deg, var(--cyan), var(--green), var(--yellow));
  border-radius: 999px;
  margin: 18px 0;
}}
@media (max-width: 860px) {{
  .slide-grid {{ grid-template-columns: 1fr; }}
  .tokens {{ grid-template-columns: repeat(2, 1fr); }}
}}
</style>
</head>
<body>
<main class="page">
  <section class="hero">
    <div class="slide-kicker">Presentation mockup package</div>
    <h1>Smart Grid EV Advisory Digital Twin</h1>
    <div class="rule"></div>
    <p>This mockup defines the light dashboard-compatible style, exact slide content, generated visual assets, and layout intent for the final graduation presentation. It is designed to be converted into a PPTX using the department template while keeping the project's current terminology and final architecture.</p>
    <div class="tokens">
      <div class="token"><div class="swatch" style="background:{STYLE['background']}"></div>Background<br>{STYLE['background']}</div>
      <div class="token"><div class="swatch" style="background:{STYLE['ink']}"></div>Ink<br>{STYLE['ink']}</div>
      <div class="token"><div class="swatch" style="background:{STYLE['cyan']}"></div>Grid cyan<br>{STYLE['cyan']}</div>
      <div class="token"><div class="swatch" style="background:{STYLE['green']}"></div>Safe green<br>{STYLE['green']}</div>
      <div class="token"><div class="swatch" style="background:{STYLE['yellow']}"></div>Near yellow<br>{STYLE['yellow']}</div>
      <div class="token"><div class="swatch" style="background:{STYLE['red']}"></div>Violation red<br>{STYLE['red']}</div>
    </div>
  </section>
  {cards}
</main>
</body>
</html>
"""
    (OUT / "final_presentation_visual_mockup.html").write_text(html, encoding="utf-8")


def build_markdown(assets: dict[str, str]) -> None:
    lines = [
        "# Final Presentation Mockup",
        "",
        "This file is a generation-ready mockup for the final presentation. It includes the light visual style, exact slide text, visual intent, and generated asset paths.",
        "",
        "## Style System",
        "",
        f"- Background: `{STYLE['background']}`",
        f"- Main surface: `{STYLE['surface']}`",
        f"- Text: `{STYLE['ink']}`",
        f"- Muted text: `{STYLE['muted']}`",
        f"- Grid cyan: `{STYLE['cyan']}`",
        f"- Safe green: `{STYLE['green']}`",
        f"- Near yellow: `{STYLE['yellow']}`",
        f"- Violation red: `{STYLE['red']}`",
        f"- Accent purple: `{STYLE['purple']}`",
        "",
        "Design direction: light background, dashboard-compatible cyan/green/yellow/red semantics, rounded evidence cards, clean grid lines, and dense but readable technical content.",
        "",
        "## Generated Assets",
        "",
    ]
    for key, rel in assets.items():
        lines.append(f"- `{key}`: `{rel}`")
    lines.append("")
    lines.append("## Slides")
    lines.append("")
    for slide in SLIDES:
        lines.append(f"### Slide {slide['n']:02d} -- {slide['title']}")
        lines.append("")
        lines.append(f"**Layout:** `{slide['layout']}`")
        lines.append("")
        if slide.get("subtitle"):
            lines.append(f"**Subtitle:** {slide['subtitle']}")
            lines.append("")
        lines.append("**Exact on-slide content:**")
        lines.append("")
        for bullet in slide["bullets"]:
            lines.append(f"- {bullet}")
        lines.append("")
        lines.append(f"**Visual direction:** {slide['visual']}")
        if slide.get("asset_key"):
            rel = assets[slide["asset_key"]].replace("\\", "/")
            lines.append("")
            lines.append(f"**Generated visual asset:** `{rel}`")
            lines.append("")
            lines.append(f"![{slide['asset_key']}]({rel})")
        lines.append("")
    lines.append("## Backup Slides")
    lines.append("")
    for backup in BACKUPS:
        lines.append(f"### {backup['title']}")
        lines.append("")
        for bullet in backup["bullets"]:
            lines.append(f"- {bullet}")
        lines.append("")
    (OUT / "final_presentation_mockup.md").write_text("\n".join(lines), encoding="utf-8")


def build_json(assets: dict[str, str]) -> None:
    data = {
        "style": STYLE,
        "assets": assets,
        "slides": SLIDES,
        "backup_slides": BACKUPS,
        "source_notes": {
            "deck_template": "docs/external_inputs/Presentation_Template.pptx",
            "old_decks": [
                "docs/external_inputs/Final Presentation.pptx",
                "docs/external_inputs/Smart Grid Optimization with EV Load Integration.pptx",
            ],
            "metrics_sources": [
                "docs/latex/grid_ev_advisory_final_technical_report/tables/dataset_summary.tex",
                "docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex",
                "docs/latex/grid_ev_advisory_final_technical_report/tables/opf_canary_progression.tex",
                "docs/latex/grid_ev_advisory_final_technical_report/tables/class_balance_processed.tex",
            ],
        },
    }
    (OUT / "final_presentation_mockup_spec.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    assets = make_assets()
    build_html(assets)
    build_markdown(assets)
    build_json(assets)
    print(f"Wrote mockup package to {OUT}")
    for key, rel in assets.items():
        print(f"{key}: {rel}")


if __name__ == "__main__":
    main()
