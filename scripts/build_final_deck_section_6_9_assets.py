from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation_planning" / "final_deck_sections_6_9_2026_06_17"
ASSETS = OUT / "assets"


COLORS = {
    "ink": "#102033",
    "muted": "#64748B",
    "surface": "#FFFFFF",
    "bg": "#F8FAFC",
    "grid": "#CBD5E1",
    "blue": "#2563EB",
    "cyan": "#0E7490",
    "green": "#16A34A",
    "yellow": "#CA8A04",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "blue_pale": "#DBEAFE",
    "cyan_pale": "#E0F7FF",
    "green_pale": "#DCFCE7",
    "yellow_pale": "#FEF9C3",
    "red_pale": "#FEE2E2",
    "purple_pale": "#EDE9FE",
}


SOURCES = {
    "model_comparison": "docs/latex/grid_ev_advisory_final_technical_report/tables/model_comparison.tex",
    "opf_canary": "docs/latex/grid_ev_advisory_final_technical_report/tables/opf_canary_progression.tex",
    "uq": "docs/latex/grid_ev_advisory_final_technical_report/tables/uq_calibration.tex",
    "ood": "docs/latex/grid_ev_advisory_final_technical_report/tables/ood_groups.tex",
    "dataset": "docs/latex/grid_ev_advisory_final_technical_report/tables/dataset_summary.tex",
    "balance": "docs/latex/grid_ev_advisory_final_technical_report/tables/class_balance_processed.tex",
    "opf_readiness": "docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md",
    "slide_plan": "docs/presentation_planning/final_project_presentation_slide_plan_2026_06_16.md",
}


BENCHMARK_MODELS = [
    {
        "model": "Persistence",
        "v_mae": 0.0083,
        "line_mae": 17.7488,
        "macro_f1": 0.2359,
        "violation_recall": 0.0000,
        "false_safe": 1.0000,
        "status": "measured",
    },
    {
        "model": "Time-index mean",
        "v_mae": 0.0076,
        "line_mae": 16.4686,
        "macro_f1": 0.2359,
        "violation_recall": 0.0000,
        "false_safe": 1.0000,
        "status": "measured",
    },
    {
        "model": "Ridge sequence",
        "v_mae": 0.0063,
        "line_mae": 13.3232,
        "macro_f1": 0.3506,
        "violation_recall": 0.2622,
        "false_safe": 0.6975,
        "status": "measured",
    },
    {
        "model": "HistGradientBoosting",
        "v_mae": 0.0063,
        "line_mae": 13.2150,
        "macro_f1": 0.3222,
        "violation_recall": 0.1255,
        "false_safe": 0.7503,
        "status": "measured",
    },
    {
        "model": "GConvGRU / T-GCN",
        "v_mae": 0.0109,
        "line_mae": 5.2507,
        "macro_f1": 0.4917,
        "violation_recall": 0.6598,
        "false_safe": 0.3206,
        "status": "measured",
    },
    {
        "model": "EdgeTemporalPFNet",
        "v_mae": 0.0099,
        "line_mae": 6.2354,
        "macro_f1": 0.4979,
        "violation_recall": 0.6981,
        "false_safe": 0.3012,
        "status": "measured",
    },
]


SLIDES = [
    {
        "slide": 28,
        "kind": "divider",
        "section": "6",
        "title": "Contributions & Uniqueness",
        "asset": "assets/slide28_divider_contributions.png",
        "content": ["Section divider"],
        "sources": [SOURCES["slide_plan"]],
    },
    {
        "slide": 29,
        "kind": "content",
        "title": "Contributions & Uniqueness",
        "asset": "assets/slide29_contributions_uniqueness.png",
        "content": [
            "Physics-labeled schedule assessment",
            "48-step temporal surrogate screening",
            "UQ/OOD safety gates",
            "OPF-aware counter-offer pathway",
            "API + dashboard audit trail",
        ],
        "speaker_notes": [
            "The contribution is not a single model. It is the integrated chain from schedule proposal to physics labels, surrogate prediction, safety gates, counter-offer constraints, and auditable operator evidence.",
            "The system is grid-side advisory infrastructure. It gives an EV-side optimizer constraints and evidence instead of directly dispatching chargers.",
        ],
        "sources": [
            SOURCES["slide_plan"],
            SOURCES["dataset"],
            SOURCES["model_comparison"],
            SOURCES["opf_readiness"],
        ],
    },
    {
        "slide": 30,
        "kind": "divider",
        "section": "7",
        "title": "Testing Procedures and Results",
        "asset": "assets/slide30_divider_testing.png",
        "content": ["Section divider"],
        "sources": [SOURCES["slide_plan"]],
    },
    {
        "slide": 31,
        "kind": "process",
        "title": "Testing Procedure",
        "asset": "assets/slide31_testing_procedure_flow.png",
        "content": [
            "Input scenarios",
            "AC-PF / OPF truth labels",
            "Train / validation / area-held-out test",
            "Model prediction",
            "Safety gate evaluation",
            "Post-repair AC-PF validation",
        ],
        "speaker_notes": [
            "The test procedure follows the same safety chain as the intended runtime system.",
            "Area-held-out testing is important because the model must generalize across feeders and not memorize one secondary area.",
        ],
        "sources": [
            SOURCES["dataset"],
            SOURCES["model_comparison"],
            SOURCES["opf_canary"],
            SOURCES["opf_readiness"],
        ],
    },
    {
        "slide": 32,
        "kind": "table",
        "title": "Benchmark Results",
        "asset": "assets/slide32_benchmark_results_table.png",
        "content": [
            "Use the benchmark table with false-safe rate as a first-class safety metric.",
            "Best measured false-safe among the shown temporal models: EdgeTemporalPFNet = 0.3012.",
            "Best measured line-loading MAE among the shown temporal models: GConvGRU / T-GCN = 5.2507.",
            "Persistence and time-index baselines have false-safe rate 1.0000 and are not acceptable as approval models.",
        ],
        "speaker_notes": [
            "Lower false-safe rate is better because a false-safe output means the model says the schedule is safe when the physical class is not safe.",
            "The temporal GNNs improve the safety metrics substantially over naive baselines, but the raw model is still not enough for autonomous approval.",
        ],
        "sources": [SOURCES["model_comparison"]],
    },
    {
        "slide": 33,
        "kind": "matrix",
        "title": "Safety Testing",
        "asset": "assets/slide33_safety_testing_matrix.png",
        "content": [
            "Voltage prediction",
            "Line loading prediction",
            "Violation recall",
            "False-safe rate",
            "Area-held-out generalisation",
            "UQ/OOD rejection behaviour",
        ],
        "speaker_notes": [
            "Safety testing is broader than regression error. A model can have good average error and still be unsafe if it misses violations.",
            "UQ and OOD gates are kept in the testing story because final approval must be conservative under unfamiliar schedules or feeders.",
        ],
        "sources": [
            SOURCES["model_comparison"],
            SOURCES["uq"],
            SOURCES["ood"],
            SOURCES["opf_canary"],
        ],
    },
    {
        "slide": 34,
        "kind": "divider",
        "section": "8",
        "title": "Cost Analysis and Timetable",
        "asset": "assets/slide34_divider_cost_timetable.png",
        "content": ["Section divider"],
        "sources": [SOURCES["slide_plan"]],
    },
    {
        "slide": 35,
        "kind": "comparison",
        "title": "Cost Analysis",
        "asset": "assets/slide35_cost_analysis.png",
        "content": [
            "Prototype cost: open-source tools, local development, research-grade dashboard/API, and development/validation time.",
            "Deployment cost: cloud/server hosting, cybersecurity, utility data integration, monitoring, and maintenance.",
            "Main practical cost driver in the prototype is engineering time, data management, and validation rather than software licensing.",
        ],
        "speaker_notes": [
            "The prototype deliberately uses an open-source research stack: Python, pandapower, CVXPY, PyTorch, FastAPI, and dashboard tooling.",
            "A utility deployment would move cost into integration, security, monitoring, data access, and operational certification.",
        ],
        "sources": [
            "docs/obsidian/smart_grid_ev_load_integration_rebuild/42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md",
            SOURCES["slide_plan"],
        ],
    },
    {
        "slide": 36,
        "kind": "gantt",
        "title": "Timetable",
        "asset": "assets/slide36_timetable_gantt.png",
        "content": [
            "Literature + scope",
            "Dataset + AC-PF labels",
            "OPF repair labels",
            "Surrogate modelling",
            "UQ/OOD gates",
            "API + dashboard",
            "Testing + thesis writing",
        ],
        "speaker_notes": [
            "The timetable should be shown as overlapping workstreams because labeling, training, API development, dashboard work, and thesis writing were not strictly serial.",
            "OPF labeling and final model training can run while API/dashboard/thesis work continues.",
        ],
        "sources": [
            SOURCES["slide_plan"],
            "docs/obsidian/smart_grid_ev_load_integration_rebuild/39_Phase2_To_Finish_Grid_EV_Advisory_Project_Plan.md",
            SOURCES["opf_readiness"],
        ],
    },
    {
        "slide": 37,
        "kind": "divider",
        "section": "9",
        "title": "Limitations, Future Work, and Conclusion",
        "asset": "assets/slide37_divider_limitations.png",
        "content": ["Section divider"],
        "sources": [SOURCES["slide_plan"]],
    },
    {
        "slide": 38,
        "kind": "matrix",
        "title": "Limitations and Challenges",
        "asset": "assets/slide38_limitations_matrix.png",
        "content": [
            "Representative feeders, not full utility deployment",
            "Surrogate validity limited by training distribution",
            "OOD schedules require rejection or caution",
            "Counter-offers are advisory, not charger dispatch",
            "Prototype not utility-certified",
        ],
        "speaker_notes": [
            "The limitations should be presented as controlled engineering boundaries, not weaknesses hidden from the examiner.",
            "The system is designed to reject or escalate outside-support cases instead of returning a confident unsafe approval.",
        ],
        "sources": [
            "docs/latex/grid_ev_advisory_final_technical_report/sections/21_limitations.tex",
            SOURCES["ood"],
            SOURCES["opf_readiness"],
        ],
    },
    {
        "slide": 39,
        "kind": "roadmap",
        "title": "Future Work",
        "asset": "assets/slide39_future_work_roadmap.png",
        "content": [
            "More real feeder data",
            "Larger-scale deployment testing",
            "Real-time smart meter integration",
            "Stronger cyber/security layer",
            "Full EV-side closed-loop integration",
        ],
        "speaker_notes": [
            "Future work extends the same architecture rather than replacing it: more data, stronger deployment validation, live telemetry, stronger security, and deeper EV-side integration.",
        ],
        "sources": [
            "docs/latex/grid_ev_advisory_final_technical_report/sections/21_limitations.tex",
            "docs/obsidian/smart_grid_ev_load_integration_rebuild/43_EV_Side_MaskablePPO_Grid_API_Integration_Plan.md",
            SOURCES["slide_plan"],
        ],
    },
    {
        "slide": 40,
        "kind": "summary",
        "title": "Conclusion",
        "asset": "assets/slide40_conclusion_flow.png",
        "content": [
            "This project built a grid-side EV advisory digital twin that translates proposed 48-step charging schedules into physical safety evidence.",
            "The system connects AC-PF/OPF-labeled scenarios, temporal surrogate screening, and UQ/OOD policy gates to evaluate voltage and loading risk before approval.",
            "When a schedule is risky, the output is not only a rejection; it provides grid-side reasons, constraints, and a counter-offer pathway that the EV-side scheduler can adapt.",
            "The system turns EV charging intent into grid-side safety evidence.",
        ],
        "speaker_notes": [
            "End by returning to the system value: the project is an evidence pipeline from EV intent to grid-side decision support.",
        ],
        "sources": [SOURCES["slide_plan"]],
    },
]


CONCLUSION_FLOW_LABELS = [
    "EV\nschedule",
    "Grid-side\nphysics check",
    "Fast surrogate\nscreening",
    "Safety\ngates",
    "Evidence-bound\nverdict or counter-offer",
]


def setup() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, filename: str) -> None:
    path = ASSETS / filename
    fig.savefig(path, dpi=150, facecolor=COLORS["bg"])
    plt.close(fig)


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    fill: str,
    edge: str = COLORS["cyan"],
    fontsize: int = 12,
    weight: str = "bold",
) -> None:
    box = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.03,rounding_size=0.04",
        linewidth=1.5,
        edgecolor=edge,
        facecolor=fill,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=COLORS["ink"],
        wrap=True,
    )


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.4,
            color=COLORS["muted"],
        )
    )


def base_fig(width: float = 13.33, height: float = 7.5) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def draw_divider(section: str, title: str, filename: str) -> None:
    fig, ax = base_fig()
    display_title = title
    title_font = 34
    title_y = 0.42
    if len(title) > 32:
        display_title = title.replace(", and Conclusion", ",\nand Conclusion")
        title_font = 30
        title_y = 0.45
    ax.text(0.08, 0.62, section, fontsize=84, fontweight="bold", color=COLORS["cyan"])
    ax.text(0.08, title_y, display_title, fontsize=title_font, fontweight="bold", color=COLORS["ink"], linespacing=1.05)
    ax.plot([0.08, 0.92], [0.34, 0.34], color=COLORS["grid"], linewidth=2)
    ax.text(0.08, 0.27, "Final deck section", fontsize=16, color=COLORS["muted"])
    save(fig, filename)


def draw_contributions() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Contributions & Uniqueness", fontsize=27, fontweight="bold", color=COLORS["ink"])
    items = [
        ("Physics-labeled\nschedule assessment", COLORS["cyan_pale"]),
        ("48-step temporal\nsurrogate screening", COLORS["blue_pale"]),
        ("UQ/OOD\nsafety gates", COLORS["yellow_pale"]),
        ("OPF-aware\ncounter-offer pathway", COLORS["green_pale"]),
        ("API + dashboard\naudit trail", COLORS["purple_pale"]),
    ]
    positions = [(0.06, 0.58), (0.38, 0.58), (0.70, 0.58), (0.22, 0.24), (0.54, 0.24)]
    for (label, fill), pos in zip(items, positions):
        add_box(ax, pos, (0.24, 0.22), label, fill, fontsize=15)
    save(fig, "slide29_contributions_uniqueness.png")


def draw_testing_flow() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Testing Procedure", fontsize=27, fontweight="bold", color=COLORS["ink"])
    steps = [
        "Input\nscenarios",
        "AC-PF / OPF\ntruth labels",
        "Train / validation /\narea-held-out test",
        "Model\nprediction",
        "Safety gate\nevaluation",
        "Post-repair\nAC-PF validation",
    ]
    x0, y = 0.05, 0.48
    w, h, gap = 0.13, 0.22, 0.025
    fills = [COLORS["cyan_pale"], COLORS["blue_pale"], COLORS["purple_pale"], COLORS["green_pale"], COLORS["yellow_pale"], COLORS["red_pale"]]
    for i, step in enumerate(steps):
        x = x0 + i * (w + gap)
        add_box(ax, (x, y), (w, h), step, fills[i], fontsize=11)
        if i < len(steps) - 1:
            add_arrow(ax, (x + w, y + h / 2), (x + w + gap * 0.85, y + h / 2))
    ax.text(
        0.05,
        0.25,
        "Validation follows the same chain as runtime: physical labels -> model output -> gates -> repair validation.",
        fontsize=15,
        color=COLORS["muted"],
    )
    save(fig, "slide31_testing_procedure_flow.png")


def draw_benchmark_table() -> None:
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.axis("off")
    ax.text(
        0.03,
        0.94,
        "Benchmark Results",
        transform=ax.transAxes,
        fontsize=25,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.03,
        0.885,
        "Measured area-held-out / capped evaluation. Lower false-safe is better.",
        transform=ax.transAxes,
        fontsize=12.5,
        color=COLORS["muted"],
        va="top",
    )
    headers = ["Model", "V MAE", "Line MAE", "Macro F1", "Violation recall", "False-safe", "Status"]
    rows = [
        [
            m["model"].replace("HistGradientBoosting", "HistGradient\nBoosting").replace("GConvGRU / T-GCN", "GConvGRU /\nT-GCN").replace("EdgeTemporalPFNet", "EdgeTemporal\nPFNet"),
            f'{m["v_mae"]:.4f}',
            f'{m["line_mae"]:.4f}',
            f'{m["macro_f1"]:.4f}',
            f'{m["violation_recall"]:.4f}',
            f'{m["false_safe"]:.4f}',
            m["status"],
        ]
        for m in BENCHMARK_MODELS
    ]
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=[0.025, 0.18, 0.95, 0.62],
        colWidths=[0.24, 0.11, 0.13, 0.12, 0.16, 0.12, 0.12],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.2)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS["grid"])
        if r == 0:
            cell.set_facecolor(COLORS["cyan"])
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            model = rows[r - 1][0].replace("\n", "")
            cell.set_facecolor(COLORS["surface"])
            if c == 0:
                cell.get_text().set_weight("bold")
            if c == 5:
                false_safe = float(rows[r - 1][5])
                if false_safe <= 0.35:
                    cell.set_facecolor(COLORS["green_pale"])
                elif false_safe >= 0.9:
                    cell.set_facecolor(COLORS["red_pale"])
                else:
                    cell.set_facecolor(COLORS["yellow_pale"])
            if model == "EdgeTemporalPFNet" and c in (0, 4, 5):
                cell.get_text().set_weight("bold")
    ax.text(
        0.5,
        0.08,
        "Naive baselines are unsafe approval models because false-safe = 1.0000.",
        ha="center",
        fontsize=13,
        color=COLORS["muted"],
    )
    save(fig, "slide32_benchmark_results_table.png")


def draw_safety_matrix() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Safety Testing", fontsize=27, fontweight="bold", color=COLORS["ink"])
    rows = [
        ("Voltage prediction", "Can the model estimate undervoltage margins?", "Voltage MAE, v_min error"),
        ("Line loading prediction", "Can it estimate thermal stress?", "Line / transformer MAE"),
        ("Violation recall", "Does it catch genuinely unsafe cases?", "Recall on violation class"),
        ("False-safe rate", "Does it avoid unsafe approval?", "Non-safe truth predicted safe"),
        ("Area-held-out generalisation", "Does it transfer across areas?", "Held-out secondary areas"),
        ("UQ/OOD rejection", "Does it reject unfamiliar cases?", "Coverage, OOD flags, escalation"),
    ]
    x = [0.05, 0.33, 0.68]
    widths = [0.24, 0.31, 0.25]
    y0, rh = 0.78, 0.105
    for i, header in enumerate(["Tested item", "Safety question", "Evidence metric"]):
        add_box(ax, (x[i], y0), (widths[i], 0.08), header, COLORS["cyan"], edge=COLORS["cyan"], fontsize=12)
    for r, row in enumerate(rows):
        y = y0 - (r + 1) * rh
        fill = COLORS["surface"] if r % 2 == 0 else "#F1F5F9"
        for i, text in enumerate(row):
            add_box(ax, (x[i], y), (widths[i], 0.08), text, fill, edge=COLORS["grid"], fontsize=10.5, weight="normal")
    save(fig, "slide33_safety_testing_matrix.png")


def draw_cost_analysis() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Cost Analysis", fontsize=27, fontweight="bold", color=COLORS["ink"])
    left = [
        "Open-source research stack",
        "Local development and validation",
        "Research-grade dashboard/API",
        "Main cost: engineering and data validation time",
    ]
    right = [
        "Cloud/server hosting",
        "Cybersecurity and access control",
        "Utility data integration",
        "Monitoring and maintenance",
    ]
    add_box(ax, (0.08, 0.70), (0.36, 0.10), "Prototype cost", COLORS["green_pale"], edge=COLORS["green"], fontsize=16)
    add_box(ax, (0.56, 0.70), (0.36, 0.10), "Deployment cost", COLORS["yellow_pale"], edge=COLORS["yellow"], fontsize=16)
    for idx, text in enumerate(left):
        add_box(ax, (0.08, 0.58 - idx * 0.105), (0.36, 0.075), text, COLORS["surface"], edge=COLORS["grid"], fontsize=11.5, weight="normal")
    for idx, text in enumerate(right):
        add_box(ax, (0.56, 0.58 - idx * 0.105), (0.36, 0.075), text, COLORS["surface"], edge=COLORS["grid"], fontsize=11.5, weight="normal")
    ax.text(
        0.5,
        0.12,
        "The prototype minimizes licensing cost; the expensive part is validation, integration, and operational hardening.",
        ha="center",
        fontsize=14,
        color=COLORS["muted"],
    )
    save(fig, "slide35_cost_analysis.png")


def draw_gantt() -> None:
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.patch.set_facecolor(COLORS["bg"])
    phases = [
        ("Literature + scope", 0, 2.0, COLORS["cyan"]),
        ("Dataset + AC-PF labels", 1.2, 3.2, COLORS["blue"]),
        ("OPF repair labels", 3.6, 2.2, COLORS["purple"]),
        ("Surrogate modelling", 2.7, 3.2, COLORS["green"]),
        ("UQ/OOD gates", 4.8, 2.0, COLORS["yellow"]),
        ("API + dashboard", 5.2, 2.6, COLORS["cyan"]),
        ("Testing + thesis writing", 6.6, 2.4, COLORS["red"]),
    ]
    ax.set_facecolor(COLORS["bg"])
    ax.set_title("Timetable", fontsize=24, fontweight="bold", color=COLORS["ink"], pad=16)
    for i, (label, start, duration, color) in enumerate(phases):
        y = len(phases) - i
        ax.barh(y, duration, left=start, height=0.55, color=color, alpha=0.88)
        ax.text(start + 0.08, y, label, va="center", ha="left", fontsize=12, color="white", fontweight="bold")
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0.3, len(phases) + 0.8)
    ax.set_xlabel("Relative project phase", fontsize=12, color=COLORS["muted"])
    ax.set_yticks([])
    ax.grid(axis="x", color=COLORS["grid"], linestyle="--", alpha=0.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=COLORS["muted"])
    save(fig, "slide36_timetable_gantt.png")


def draw_limitations() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Limitations and Challenges", fontsize=27, fontweight="bold", color=COLORS["ink"])
    rows = [
        ("Representative feeders", "Not a full utility deployment", "Extend with more utility feeders"),
        ("Training distribution", "Surrogate validity is bounded", "Reject or caution OOD schedules"),
        ("OOD schedules", "Unfamiliar behavior can be unsafe", "UQ/OOD gates and escalation"),
        ("Counter-offers", "Advisory, not direct dispatch", "API boundary for EV-side optimizer"),
        ("Certification", "Prototype not utility-certified", "Security, monitoring, formal acceptance"),
    ]
    x = [0.05, 0.34, 0.66]
    widths = [0.24, 0.27, 0.27]
    y0, rh = 0.78, 0.115
    for i, header in enumerate(["Boundary", "Challenge", "Handled by"]):
        add_box(ax, (x[i], y0), (widths[i], 0.08), header, COLORS["cyan"], edge=COLORS["cyan"], fontsize=12)
    for r, row in enumerate(rows):
        y = y0 - (r + 1) * rh
        fill = COLORS["surface"] if r % 2 == 0 else "#F1F5F9"
        for i, text in enumerate(row):
            add_box(ax, (x[i], y), (widths[i], 0.085), text, fill, edge=COLORS["grid"], fontsize=10.5, weight="normal")
    save(fig, "slide38_limitations_matrix.png")


def draw_future_work() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Future Work", fontsize=27, fontweight="bold", color=COLORS["ink"])
    items = [
        ("More real\nfeeder data", COLORS["cyan_pale"]),
        ("Larger-scale\ndeployment testing", COLORS["blue_pale"]),
        ("Real-time smart\nmeter integration", COLORS["green_pale"]),
        ("Stronger cyber /\nsecurity layer", COLORS["yellow_pale"]),
        ("Full EV-side\nclosed-loop integration", COLORS["purple_pale"]),
    ]
    positions = [(0.08, 0.56), (0.38, 0.56), (0.68, 0.56), (0.22, 0.30), (0.52, 0.30)]
    for (text, fill), pos in zip(items, positions):
        add_box(ax, pos, (0.22, 0.16), text, fill, fontsize=13)
    ax.text(
        0.5,
        0.14,
        "Future work scales the same advisory architecture with more data, stronger deployment controls, and deeper EV-side integration.",
        ha="center",
        fontsize=13,
        color=COLORS["muted"],
    )
    save(fig, "slide39_future_work_roadmap.png")


def draw_conclusion() -> None:
    fig, ax = base_fig()
    ax.text(0.05, 0.92, "Conclusion", fontsize=27, fontweight="bold", color=COLORS["ink"])
    steps = CONCLUSION_FLOW_LABELS
    fills = [COLORS["cyan_pale"], COLORS["blue_pale"], COLORS["green_pale"], COLORS["yellow_pale"], COLORS["purple_pale"]]
    start_x, y = 0.06, 0.52
    w, h, gap = 0.15, 0.17, 0.035
    for i, step in enumerate(steps):
        x = start_x + i * (w + gap)
        add_box(ax, (x, y), (w, h), step, fills[i], fontsize=11.5)
        if i < len(steps) - 1:
            add_arrow(ax, (x + w, y + h / 2), (x + w + gap * 0.8, y + h / 2))
    add_box(
        ax,
        (0.14, 0.20),
        (0.72, 0.13),
        "The system turns EV charging intent into\ngrid-side safety evidence.",
        COLORS["surface"],
        edge=COLORS["cyan"],
        fontsize=16,
    )
    save(fig, "slide40_conclusion_flow.png")


def draw_all_assets() -> None:
    draw_divider("6", "Contributions & Uniqueness", "slide28_divider_contributions.png")
    draw_contributions()
    draw_divider("7", "Testing Procedures and Results", "slide30_divider_testing.png")
    draw_testing_flow()
    draw_benchmark_table()
    draw_safety_matrix()
    draw_divider("8", "Cost Analysis and Timetable", "slide34_divider_cost_timetable.png")
    draw_cost_analysis()
    draw_gantt()
    draw_divider("9", "Limitations, Future Work, and Conclusion", "slide37_divider_limitations.png")
    draw_limitations()
    draw_future_work()
    draw_conclusion()


def write_markdown() -> None:
    lines: list[str] = []
    lines.append("# Final Presentation Slides 28-40 Content Package")
    lines.append("")
    lines.append("Generated: 2026-06-17")
    lines.append("")
    lines.append("This file contains the exact slide content for sections 6-9 of the final project deck. It is intended to be used as the source document for building the final presentation or PDF.")
    lines.append("")
    lines.append("## Agenda Mapping")
    lines.append("")
    lines.append("| Deck section | Slides | Topic |")
    lines.append("|---|---:|---|")
    lines.append("| 6 | 28-29 | Contributions & Uniqueness |")
    lines.append("| 7 | 30-33 | Testing Procedures and Results |")
    lines.append("| 8 | 34-36 | Cost Analysis and Timetable |")
    lines.append("| 9 | 37-40 | Limitations, Future Work, and Conclusion |")
    lines.append("")
    lines.append("## Slide-by-Slide Content")
    lines.append("")
    for slide in SLIDES:
        lines.append(f"### Slide {slide['slide']} - {slide['title']}")
        lines.append("")
        lines.append(f"- Type: `{slide['kind']}`")
        if slide.get("section"):
            lines.append(f"- Section number: `{slide['section']}`")
        lines.append(f"- Asset: `{slide['asset']}`")
        lines.append("")
        lines.append("On-slide content:")
        for item in slide["content"]:
            lines.append(f"- {item}")
        if slide.get("speaker_notes"):
            lines.append("")
            lines.append("Speaker intent:")
            for item in slide["speaker_notes"]:
                lines.append(f"- {item}")
        lines.append("")
        lines.append("Source references:")
        for src in slide["sources"]:
            lines.append(f"- `{src}`")
        lines.append("")
    lines.append("## Benchmark Table Used For Slide 32")
    lines.append("")
    lines.append("| Model | V MAE | Line MAE | Macro F1 | Violation recall | False-safe | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for m in BENCHMARK_MODELS:
        lines.append(
            f"| {m['model']} | {m['v_mae']:.4f} | {m['line_mae']:.4f} | {m['macro_f1']:.4f} | {m['violation_recall']:.4f} | {m['false_safe']:.4f} | {m['status']} |"
        )
    lines.append("")
    lines.append("## Final Deck Structure")
    lines.append("")
    structure = [
        "Title",
        "Roadmap",
        "Problem Definition",
        "Aim & Objectives",
        "Literature Review",
        "Proposed System",
        "Contributions & Uniqueness",
        "Testing Procedures and Results",
        "Cost Analysis and Timetable",
        "Limitations, Future Work, and Conclusion",
    ]
    for i, item in enumerate(structure, start=1):
        lines.append(f"{i}. {item}")
    lines.append("")
    lines.append("Cost Analysis and Timetable are intentionally kept together as one agenda item.")
    (OUT / "slides_28_40_content.md").write_text("\n".join(lines), encoding="utf-8")


def write_mockup_markdown() -> None:
    visual_direction = {
        28: "Section divider with section number 6 and title.",
        29: "Five contribution cards matching the exact contribution bullets.",
        30: "Section divider with section number 7 and title.",
        31: "Left-to-right testing pipeline from scenarios to post-repair validation.",
        32: "Benchmarked model table with false-safe rate highlighted.",
        33: "Safety testing matrix showing the item, safety question, and evidence metric.",
        34: "Section divider with section number 8 and title.",
        35: "Two-column cost analysis separating prototype cost and deployment cost.",
        36: "Gantt chart showing overlapping project workstreams.",
        37: "Section divider with section number 9 and title.",
        38: "Limitations matrix linking each boundary to its handling approach.",
        39: "Future-work roadmap from data expansion to EV-side closed-loop integration.",
        40: "Conclusion flow from EV schedule to evidence-bound verdict or counter-offer.",
    }
    asset_keys = {
        28: "divider_contributions",
        29: "contributions_uniqueness",
        30: "divider_testing",
        31: "testing_procedure_flow",
        32: "benchmark_results_table",
        33: "safety_testing_matrix",
        34: "divider_cost_timetable",
        35: "cost_analysis",
        36: "timetable_gantt",
        37: "divider_limitations",
        38: "limitations_matrix",
        39: "future_work_roadmap",
        40: "conclusion_flow",
    }
    layout_names = {
        "divider": "divider",
        "content": "cards",
        "process": "flow",
        "table": "table",
        "matrix": "matrix",
        "comparison": "comparison",
        "gantt": "timeline",
        "roadmap": "roadmap",
        "summary": "summary",
    }

    lines: list[str] = []
    lines.append("# Final Presentation Sections 6-9 Mockup")
    lines.append("")
    lines.append("This file is a generation-ready mockup for slides 28-40. It includes exact slide text, visual intent, generated asset paths, and source references.")
    lines.append("")
    lines.append("## Generated Assets")
    lines.append("")
    for slide in SLIDES:
        key = asset_keys[slide["slide"]]
        lines.append(f"- `{key}`: `{slide['asset']}`")
    lines.append("")
    lines.append("## Slides")
    lines.append("")
    for slide in SLIDES:
        lines.append(f"### Slide {slide['slide']:02d} -- {slide['title']}")
        lines.append("")
        lines.append(f"**Layout:** `{layout_names.get(slide['kind'], slide['kind'])}`")
        lines.append("")
        if slide.get("section"):
            lines.append(f"**Divider number:** `{slide['section']}`")
            lines.append("")
        lines.append("**Exact on-slide content:**")
        lines.append("")
        for item in slide["content"]:
            lines.append(f"- {item}")
        lines.append("")
        lines.append(f"**Visual direction:** {visual_direction[slide['slide']]}")
        lines.append("")
        lines.append(f"**Generated visual asset:** `{slide['asset']}`")
        lines.append("")
        lines.append(f"![{asset_keys[slide['slide']]}]({slide['asset']})")
        lines.append("")
        if slide.get("speaker_notes"):
            lines.append("**Presenter notes:**")
            lines.append("")
            for item in slide["speaker_notes"]:
                lines.append(f"- {item}")
            lines.append("")
        lines.append("**Source references:**")
        lines.append("")
        for src in slide["sources"]:
            lines.append(f"- `{src}`")
        lines.append("")
    lines.append("## Benchmark Models Table")
    lines.append("")
    lines.append("Slide 32 uses the following measured benchmark values.")
    lines.append("")
    lines.append("| Model | V MAE | Line MAE | Macro F1 | Violation recall | False-safe | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for m in BENCHMARK_MODELS:
        lines.append(
            f"| {m['model']} | {m['v_mae']:.4f} | {m['line_mae']:.4f} | {m['macro_f1']:.4f} | {m['violation_recall']:.4f} | {m['false_safe']:.4f} | {m['status']} |"
        )
    lines.append("")
    lines.append("## Final Deck Structure")
    lines.append("")
    structure = [
        "Title",
        "Roadmap",
        "Problem Definition",
        "Aim & Objectives",
        "Literature Review",
        "Proposed System",
        "Contributions & Uniqueness",
        "Testing Procedures and Results",
        "Cost Analysis and Timetable",
        "Limitations, Future Work, and Conclusion",
    ]
    for i, item in enumerate(structure, start=1):
        lines.append(f"{i}. {item}")
    lines.append("")
    lines.append("Cost Analysis and Timetable stay together as one agenda item.")
    (OUT / "final_presentation_sections_6_9_mockup.md").write_text("\n".join(lines), encoding="utf-8")


def write_spec_json() -> None:
    payload = {
        "created_utc": "2026-06-17",
        "output_folder": str(OUT.as_posix()),
        "slides": SLIDES,
        "benchmark_models": BENCHMARK_MODELS,
        "source_files": SOURCES,
    }
    (OUT / "slides_28_40_spec.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_matrix_csv() -> None:
    with (OUT / "slides_28_40_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["slide", "title", "type", "asset", "on_slide_content", "source_references"],
        )
        writer.writeheader()
        for slide in SLIDES:
            writer.writerow(
                {
                    "slide": slide["slide"],
                    "title": slide["title"],
                    "type": slide["kind"],
                    "asset": slide["asset"],
                    "on_slide_content": " | ".join(slide["content"]),
                    "source_references": " | ".join(slide["sources"]),
                }
            )


def write_visual_mockup_html() -> None:
    parts = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Slides 28-40 Mockup Assets</title>",
        "<style>body{font-family:Arial,sans-serif;background:#f8fafc;color:#102033;margin:32px}section{margin:0 0 44px}img{width:100%;max-width:1100px;border:1px solid #cbd5e1;background:white}h1,h2{margin-bottom:8px}.meta{color:#64748b}</style>",
        "</head><body>",
        "<h1>Final Presentation Slides 28-40 Mockup Assets</h1>",
        "<p class='meta'>Generated assets for deck sections 6-9.</p>",
    ]
    for slide in SLIDES:
        parts.append("<section>")
        parts.append(f"<h2>Slide {slide['slide']} - {slide['title']}</h2>")
        parts.append(f"<img src='{slide['asset']}' alt='Slide {slide['slide']} asset'>")
        parts.append("</section>")
    parts.extend(["</body></html>"])
    (OUT / "slides_28_40_visual_mockup.html").write_text("\n".join(parts), encoding="utf-8")


def write_visual_qa_contact_sheet() -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    tiles = []
    for path in sorted(ASSETS.glob("slide*.png")):
        image = Image.open(path).convert("RGB")
        image.thumbnail((420, 236))
        tile = Image.new("RGB", (440, 290), "white")
        tile.paste(image, (10, 30))
        ImageDraw.Draw(tile).text((10, 8), path.name, fill=(16, 32, 51))
        tiles.append(tile)
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 440, rows * 290), (248, 250, 252))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % cols) * 440, (index // cols) * 290))
    sheet.save(ASSETS / "_visual_qa_contact_sheet.png")


def main() -> None:
    setup()
    draw_all_assets()
    write_markdown()
    write_mockup_markdown()
    write_spec_json()
    write_matrix_csv()
    write_visual_mockup_html()
    write_visual_qa_contact_sheet()
    print(json.dumps({"output": str(OUT), "asset_count": len(list(ASSETS.glob("slide*.png"))), "slides": len(SLIDES)}, indent=2))


if __name__ == "__main__":
    main()
