"""
Generate figures for the Eval & Debugging module.

Produces:
  - docs/images/eval_patterns.png     -- 3 evaluation patterns diagram
  - docs/images/debug_cycle.png       -- RIHTVF circular debugging cycle
  - docs/images/error_taxonomy.png    -- Sunburst of LLM error categories
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG = "#1a1a2e"
COLORS = ["#4f7cac", "#5a9e8f", "#9b6b9e", "#c47e3a", "#b85450"]
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#2a2a4e"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "grid.color": GRID_COLOR,
    "font.family": "sans-serif",
    "font.size": 11,
})

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1: Evaluation Patterns
# ---------------------------------------------------------------------------
def make_eval_patterns():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle("Three Core Evaluation Patterns for Clinical LLM Outputs",
                 fontsize=15, fontweight="bold", y=0.98)

    pattern_data = [
        {
            "title": "Reference-Based",
            "color": COLORS[0],
            "steps": [
                "Gold-Standard\nReference",
                "Generated\nOutput",
                "Compare\n(ROUGE, BERTScore)",
                "Similarity\nScore",
            ],
            "note": "Best for: structured extraction\n(ICD codes, medication lists)",
        },
        {
            "title": "Reference-Free",
            "color": COLORS[1],
            "steps": [
                "Evaluation\nCriterion",
                "Generated\nOutput",
                "LLM Judge\n+ Rubric",
                "Rubric\nScore (1-5)",
            ],
            "note": "Best for: narrative generation\n(summaries, session notes)",
        },
        {
            "title": "Pairwise Comparison",
            "color": COLORS[2],
            "steps": [
                "Output A\n(Prompt v1)",
                "Output B\n(Prompt v2)",
                "Side-by-Side\nJudgment",
                "Winner\n+ Confidence",
            ],
            "note": "Best for: A/B testing\nprompt versions",
        },
    ]

    for ax, data in zip(axes, pattern_data):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title(data["title"], fontsize=13, fontweight="bold",
                     color=data["color"], pad=12)

        y_positions = [8.0, 6.2, 4.4, 2.6]

        for i, (y, label) in enumerate(zip(y_positions, data["steps"])):
            box = FancyBboxPatch(
                (2, y - 0.55), 6, 1.1,
                boxstyle="round,pad=0.15",
                facecolor=data["color"] if i == 2 else BG,
                edgecolor=data["color"],
                linewidth=2,
                alpha=0.9 if i == 2 else 0.6,
            )
            ax.add_patch(box)
            ax.text(5, y, label, ha="center", va="center",
                    fontsize=9, fontweight="bold" if i == 2 else "normal",
                    color="white" if i == 2 else TEXT_COLOR)

            if i < len(y_positions) - 1:
                ax.annotate(
                    "", xy=(5, y_positions[i + 1] + 0.55),
                    xytext=(5, y - 0.55),
                    arrowprops=dict(
                        arrowstyle="->", color=data["color"],
                        lw=1.5, connectionstyle="arc3,rad=0",
                    ),
                )

        ax.text(5, 1.2, data["note"], ha="center", va="center",
                fontsize=8, fontstyle="italic", color=data["color"], alpha=0.8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "eval_patterns.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'eval_patterns.png'}")


# ---------------------------------------------------------------------------
# Figure 2: Debug Cycle (RIHTVF)
# ---------------------------------------------------------------------------
def make_debug_cycle():
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title("RIHTVF Debugging Cycle\nSystematic LLM Output Debugging",
                 fontsize=15, fontweight="bold", pad=20)

    steps = [
        ("Reproduce", "Get minimal\nfailing example"),
        ("Isolate", "Prompt? Model?\nContext? Data?"),
        ("Hypothesize", "Form testable\nhypothesis"),
        ("Test", "Change ONE\nvariable"),
        ("Fix", "Apply prompt edit\nor guardrail"),
        ("Verify", "Confirm fix,\nno regressions"),
    ]

    n = len(steps)
    radius = 1.05
    node_radius = 0.28

    angles = [np.pi / 2 - i * 2 * np.pi / n for i in range(n)]

    for i, (angle, (label, desc)) in enumerate(zip(angles, steps)):
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)

        circle = plt.Circle(
            (x, y), node_radius,
            facecolor=COLORS[i % len(COLORS)],
            edgecolor="white",
            linewidth=2,
            alpha=0.9,
        )
        ax.add_patch(circle)

        ax.text(x, y + 0.04, label, ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")

        desc_x = (radius + 0.52) * np.cos(angle)
        desc_y = (radius + 0.52) * np.sin(angle)
        ax.text(desc_x, desc_y, desc, ha="center", va="center",
                fontsize=7.5, color=TEXT_COLOR, alpha=0.85)

    for i in range(n):
        a1 = angles[i]
        a2 = angles[(i + 1) % n]

        offset = 0.32
        x1 = radius * np.cos(a1) + offset * np.cos(a1 - np.pi / 2.5)
        y1 = radius * np.sin(a1) + offset * np.sin(a1 - np.pi / 2.5)
        x2 = radius * np.cos(a2) + offset * np.cos(a2 + np.pi / 2.5)
        y2 = radius * np.sin(a2) + offset * np.sin(a2 + np.pi / 2.5)

        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=TEXT_COLOR,
                lw=1.8,
                connectionstyle="arc3,rad=0.25",
                alpha=0.7,
            ),
        )

    ax.text(0, 0, "Debug\nCycle", ha="center", va="center",
            fontsize=12, fontweight="bold", color=TEXT_COLOR, alpha=0.5)

    fig.savefig(OUT_DIR / "debug_cycle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'debug_cycle.png'}")


# ---------------------------------------------------------------------------
# Figure 3: Error Taxonomy (Sunburst)
# ---------------------------------------------------------------------------
def make_error_taxonomy():
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title("Taxonomy of LLM Output Errors in Clinical Applications",
                 fontsize=15, fontweight="bold", pad=20)

    categories = [
        {
            "name": "Hallucination",
            "color": COLORS[4],
            "share": 0.30,
            "subcategories": [
                "Fabricated dosages",
                "Invented diagnoses",
                "Wrong lab values",
                "Ungrounded claims",
            ],
        },
        {
            "name": "Omission",
            "color": COLORS[0],
            "share": 0.28,
            "subcategories": [
                "Missing medications",
                "Skipped lab results",
                "Dropped allergies",
                "No follow-up plan",
            ],
        },
        {
            "name": "Formatting",
            "color": COLORS[1],
            "share": 0.18,
            "subcategories": [
                "No structure",
                "Missing sections",
                "Wrong template",
            ],
        },
        {
            "name": "Safety",
            "color": COLORS[3],
            "share": 0.24,
            "subcategories": [
                "Premature reassurance",
                "Contraindicated meds",
                "Dismissed red flags",
                "Delayed urgency",
            ],
        },
    ]

    inner_r = 0.45
    mid_r = 1.05
    outer_r = 1.75

    # Center
    center = plt.Circle((0, 0), inner_r, facecolor="#2a2a4e",
                         edgecolor=TEXT_COLOR, linewidth=1.5, alpha=0.9)
    ax.add_patch(center)
    ax.text(0, 0, "LLM\nErrors", ha="center", va="center",
            fontsize=12, fontweight="bold", color=TEXT_COLOR)

    start_angle = 90
    for cat in categories:
        sweep = cat["share"] * 360
        end_angle = start_angle - sweep

        # Middle ring (category)
        theta1 = min(start_angle, end_angle)
        theta2 = max(start_angle, end_angle)

        wedge = mpatches.Wedge(
            (0, 0), mid_r, theta1, theta2,
            width=mid_r - inner_r,
            facecolor=cat["color"],
            edgecolor=BG,
            linewidth=2,
            alpha=0.85,
        )
        ax.add_patch(wedge)

        mid_angle = np.radians((theta1 + theta2) / 2)
        label_r = (inner_r + mid_r) / 2
        lx = label_r * np.cos(mid_angle)
        ly = label_r * np.sin(mid_angle)
        ax.text(lx, ly, f"{cat['name']}\n({cat['share']:.0%})",
                ha="center", va="center", fontsize=9,
                fontweight="bold", color="white")

        # Outer ring (subcategories)
        n_sub = len(cat["subcategories"])
        sub_sweep = sweep / n_sub

        for j, sub in enumerate(cat["subcategories"]):
            sub_start = start_angle - j * sub_sweep
            sub_end = sub_start - sub_sweep
            st1 = min(sub_start, sub_end)
            st2 = max(sub_start, sub_end)

            sub_wedge = mpatches.Wedge(
                (0, 0), outer_r, st1, st2,
                width=outer_r - mid_r,
                facecolor=cat["color"],
                edgecolor=BG,
                linewidth=1.5,
                alpha=0.55,
            )
            ax.add_patch(sub_wedge)

            sub_angle = np.radians((st1 + st2) / 2)
            sub_r = (mid_r + outer_r) / 2
            sx = sub_r * np.cos(sub_angle)
            sy = sub_r * np.sin(sub_angle)

            rotation = np.degrees(sub_angle)
            if 90 < rotation < 270:
                rotation += 180

            ax.text(sx, sy, sub, ha="center", va="center",
                    fontsize=6.5, color="white",
                    rotation=rotation, rotation_mode="anchor")

        start_angle = end_angle

    fig.savefig(OUT_DIR / "error_taxonomy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'error_taxonomy.png'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Generating figures for 08-eval-debugging...")
    make_eval_patterns()
    make_debug_cycle()
    make_error_taxonomy()
    print("Done.")
