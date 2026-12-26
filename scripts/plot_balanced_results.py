import sys
from pathlib import Path
from xml.etree import ElementTree as ET

from reliable_tool_calling_lora.archive import read_object, verify_archive
from reliable_tool_calling_lora.tools import JsonObject, require_object, require_string

SETTINGS = (
    ("zero-shot", "Zero-shot"),
    ("few-shot", "Few-shot"),
    ("old-lora-0", "Original LoRA seed 0"),
    ("old-lora-1", "Original LoRA seed 1"),
    ("old-lora-2", "Original LoRA seed 2"),
    ("balanced-lora-0", "Balanced LoRA seed 0"),
    ("balanced-lora-1", "Balanced LoRA seed 1"),
    ("balanced-lora-2", "Balanced LoRA seed 2"),
)
GROUPS = (
    ("complete_totals", "Complete execution (n=100)", "execution_success", 100, "#2563eb"),
    ("missing_prices", "Missing-price no-call (n=50)", "no_call_correct", 50, "#b45309"),
    ("missing_quantities", "Missing-quantity no-call (n=50)", "no_call_correct", 50, "#7c3aed"),
)


def add_text(svg: ET.Element, x: float, y: float, value: str, size: int = 14) -> ET.Element:
    element = ET.SubElement(
        svg,
        "text",
        {
            "x": str(x),
            "y": str(y),
            "font-size": str(size),
            "fill": "#111827",
            "font-family": "Arial, Helvetica, sans-serif",
        },
    )
    element.text = value
    return element


def render_chart(index: JsonObject) -> str:
    runs = index.get("runs")
    if not isinstance(runs, list):
        raise ValueError("results index must contain a run list")
    settings = dict(SETTINGS)
    groups = {name: (field, denominator) for name, _, field, denominator, _ in GROUPS}
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    for value in runs:
        entry = require_object(value)
        if entry.get("study") != "balanced-retail-v1" or entry.get("phase") != "test":
            continue
        setting = require_string(entry.get("setting"))
        group = require_string(entry.get("group"))
        if setting not in settings or group not in groups:
            raise ValueError("unexpected balanced-test setting or group")
        key = setting, group
        if key in counts:
            raise ValueError(f"duplicate balanced-test result: {key}")
        field, expected_denominator = groups[group]
        metric = require_object(require_object(entry.get("metrics")).get(field))
        numerator = metric.get("numerator")
        denominator = metric.get("denominator")
        rate = metric.get("rate")
        if (
            isinstance(numerator, bool)
            or not isinstance(numerator, int)
            or not 0 <= numerator <= expected_denominator
            or isinstance(denominator, bool)
            or denominator != expected_denominator
            or isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or rate != numerator / expected_denominator
        ):
            raise ValueError(f"invalid count, denominator or rate: {key}")
        counts[key] = numerator, expected_denominator
    if set(counts) != {(setting, group) for setting in settings for group in groups}:
        raise ValueError("missing balanced-test results; all eight settings are required")

    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1040 758",
            "width": "1040",
            "height": "758",
            "role": "img",
            "aria-labelledby": "chart-title chart-description",
        },
    )
    ET.SubElement(
        svg, "title", {"id": "chart-title"}
    ).text = "Qwen tool calling: final balanced confirmation"
    ET.SubElement(svg, "desc", {"id": "chart-description"}).text = (
        "Eight settings compared on complete execution and correct no-call responses. "
        "Rates use 100 complete, 50 missing-price and 50 missing-quantity requests. "
        "Every balanced seed improved over its original adapter, but no-call accuracy "
        "remained 26-56%. Archived results, not a new evaluation."
    )
    ET.SubElement(svg, "rect", {"width": "1040", "height": "758", "fill": "#ffffff"})
    add_text(svg, 30, 38, "Qwen tool calling: final balanced confirmation", 24)
    add_text(
        svg,
        30,
        64,
        "200 authored retail-backed requests; archived model outputs, not a new evaluation.",
    )
    for legend_x, (_, label, _, _, color) in zip((30, 360, 690), GROUPS, strict=True):
        ET.SubElement(
            svg,
            "rect",
            {
                "x": str(legend_x),
                "y": "82",
                "width": "14",
                "height": "14",
                "fill": color,
            },
        )
        add_text(svg, legend_x + 21, 94, label, 12)
    for row in range(len(SETTINGS)):
        ET.SubElement(
            svg,
            "rect",
            {
                "x": "20",
                "y": str(146 + row * 67),
                "width": "1000",
                "height": "61",
                "fill": "#f8fafc" if row % 2 == 0 else "#ffffff",
            },
        )
    for percentage in (0, 25, 50, 75, 100):
        tick_x = 245 + 640 * percentage / 100
        ET.SubElement(
            svg,
            "line",
            {
                "x1": str(tick_x),
                "x2": str(tick_x),
                "y1": "140",
                "y2": "684",
                "stroke": "#d1d5db",
                "stroke-width": "1",
            },
        )
        tick = add_text(svg, tick_x, 132, f"{percentage}%", 12)
        tick.set("text-anchor", "middle")
    for row, (setting, label) in enumerate(SETTINGS):
        y = 152 + row * 67
        name = add_text(svg, 30, y + 30, label)
        if setting.startswith("balanced"):
            name.set("font-weight", "700")
        for offset, (group, _, _, _, color) in enumerate(GROUPS):
            numerator, denominator = counts[setting, group]
            rate = numerator / denominator
            bar_y = y + offset * 18
            bar = ET.SubElement(
                svg,
                "rect",
                {
                    "x": "245",
                    "y": str(bar_y),
                    "width": f"{640 * rate:.2f}",
                    "height": "12",
                    "rx": "2",
                    "fill": color,
                    "data-setting": setting,
                    "data-group": group,
                    "data-numerator": str(numerator),
                    "data-denominator": str(denominator),
                    "data-rate": str(rate),
                },
            )
            score = f"{rate:.0%} ({numerator}/{denominator})"
            ET.SubElement(bar, "title").text = f"{label}: {group}, {score}"
            add_text(svg, 898, bar_y + 11, score, 12)
    add_text(
        svg,
        30,
        716,
        "All three balanced seeds improved over their original adapters; "
        "no-call remains unreliable.",
        13,
    )
    add_text(
        svg,
        30,
        739,
        "Source: evidence/index.json, balanced-retail-v1 test runs. "
        "Higher is better within each metric.",
        12,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    try:
        verify_archive(root)
        chart = render_chart(read_object(root / "evidence/index.json"))
        output = root / "reports/balanced_results.svg"
        output.write_text(chart, encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Chart generation failed: {error}", file=sys.stderr)
        return 2
    print("Rendered reports/balanced_results.svg from archived metrics; no model inference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
