"""Render a zero-based, three-panel comparison with no graphics dependencies."""
from html import escape


def render(path, methods, total, metrics):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="390" '
        'viewBox="0 0 1120 390" role="img" aria-labelledby="title desc">',
        '<title id="title">Execution strategies on two LIBERO tasks</title>',
        '<desc id="desc">RTC and ASYNC each succeeded 36 times. RTC had lower '
        'matched jerk and higher median latency. EMA had the lowest matched jerk.</desc>',
        '<rect width="1120" height="390" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#172e42">'
    ]

    def label(x, y, value, size=16, weight=400, color="#172e42", align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')

    def rect(x, y, width, h, color, radius=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{h}" '
                   f'rx="{radius}" fill="{color}"/>')

    muted = "#51697f"
    label(24, 34, "LIBERO    /    2 tasks     ·     40 paired starts     ·     200 simulated rollouts", 18, 600)
    rect(24, 52, 1072, 1, "#d6e0ea")
    axes = [
        (152, "Task success", "Successful runs   /   40", 40, "success"),
        (473, "Matched jerk", "End-effector translation   /   m/s³", 20, "jerk_matched_m_s3"),
        (796, "Median latency", "Per policy call   /   ms", 200, "call_p50_ms"),
    ]
    for x, title, subtitle, high, _ in axes:
        label(x, 86, title, 21, 700)
        label(x, 110, subtitle, 15, 400, muted)
        for i in range(3):
            pos = x + 111 * i
            rect(pos, 126, 1, 224, "#dfe7ee")
            label(pos, 372, high * i // 2, 15, 400, muted, "middle")
    for index, (m, name) in enumerate(methods.items()):
        y = 148 + 45 * index
        color = {"async": "#2a61ac", "rtc": "#007a71"}.get(m, "#70869c")
        label(24, y + 6, name, 18, 700, color if m in ("async", "rtc") else "#344e66")
        for x, _, _, high, key in axes:
            raw = total[m]["success"] if key == "success" else metrics[m, "all"][key]
            rect(x, y - 9, 222, 18, "#eef2f6", 3)
            rect(x, y - 9, 222 * float(raw) / high, 18, color, 3)
            label(x + 280, y + 6, raw, 18, 700, align="end")
    svg.append("</g></svg>")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")
