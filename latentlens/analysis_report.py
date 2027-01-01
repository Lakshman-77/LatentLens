"""Offline tables and accuracy curves for completed benchmark runs."""

from html import escape

STYLE = """<style>
body{font:16px/1.55 system-ui;color:#172843;background:#f4f7fa;max-width:1024px;margin:4vw auto;padding:0 3vw}
small{letter-spacing:.12em;font-weight:700;color:#006c61}h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.04em;margin:10px 0}
section{background:white;border:1px solid #d7e2ed;border-radius:14px;padding:1.2em;margin:1.5em 0;overflow:auto}
h2{font-size:1.3em;margin:0 0 .5em}p{max-width:80ch;color:#435871}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #dce5eb;padding:9px}th{font-size:.88em;color:#53657b}
th:first-child,td:first-child{text-align:left}strong{color:#006c61}svg{width:100%;min-width:540px}
text{font:13px system-ui;fill:#53657b}summary{cursor:pointer;font-weight:600;margin:1em 0}
</style>"""


def table(head, rows):
    header = "".join(f"<th>{v}</th>" for v in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def speed(report):
    val = report["validation"]
    text = f"""<p>Single-thread CPU · {report['cpu']} · NumPy {report['numpy']} · PyTorch {report['torch']}.
    Median of {report['repeats']} measurements after {report['warmups']} warm-ups. Each row compares milliseconds per batch using the same initial weights and inputs. Lower is faster.</p>"""
    for op, title in [("inference", "Inference"), ("sgd_step", "Training step · SGD")]:
        groups = {}
        for r in report["results"]:
            if r["operation"] == op:
                groups.setdefault(r["batch"], {})[r["engine"]] = r
        rows = []
        for batch, engines in groups.items():
            times = [
                f"{engines[e]['median_ms']:.4f}" for e in ("phase2", "numpy", "torch")
            ]
            rows.append(
                [
                    batch,
                    *times,
                    f"<strong>{engines['numpy']['speedup_vs_phase2']:.2f}×</strong>",
                ]
            )
        text += (
            f"<section><h2>{title}</h2>"
            + table(["Batch", "Phase 2", "Optimized", "PyTorch", "NumPy speedup"], rows)
            + "</section>"
        )
    return (
        text
        + f"""<h2>Numerical checks</h2><p>Validation accuracy {val['accuracy']:.2%} on {val['count']:,} images. Agreement with Phase 2 {val['phase2_agreement']:.2%} and with PyTorch {val['torch_agreement']:.2%}. Maximum absolute gradient difference against PyTorch {report['checks']['torch']['gradient_error']:.2e} on 64 training images.</p>
    <p>Inference includes softmax. Each training step includes forward pass, loss, backpropagation and an SGD update. No data loading or checkpoint I/O is timed. This measures step cost, not time to convergence.</p>"""
    )


def curves(report):
    text = f"""<p>Mean validation accuracy on {report['validation_count']:,} images across {len(report['noise_seeds'])} corruption seeds. All models receive the same damaged images. The horizontal axis shows pixel selection probability. The vertical axis shows accuracy. Hover over a point for details.</p>"""
    colors = ["#324bbc", "#007b65", "#b64616", "#8b46b3", "#b52467", "#206e93"]
    names = {
        "gaussian": "Gaussian noise",
        "salt-pepper": "Salt and pepper",
        "mask": "Masked pixels",
    }
    for kind in dict.fromkeys(r["kind"] for r in report["results"]):
        data = [r for r in report["results"] if r["kind"] == kind]
        levels = sorted(set(r["probability"] for r in data))
        svg = '<svg viewBox="0 0 820 310" role="img" aria-label="Accuracy by corruption probability">'
        for v in range(0, 101, 20):
            y = 274 - 2.5 * v
            svg += f'<path stroke="#dee6ed" d="M60 {y}H787"/><text x="8" y="{y+4}">{v}%</text>'

        def pos(q):
            return 60 + 727 * q / (max(levels) or 1)

        for q in levels:
            svg += f'<text text-anchor="middle" x="{pos(q)}" y="300">{q:.1%}</text>'
        stats = []
        for i, model in enumerate(dict.fromkeys(r["model"] for r in data)):
            color = colors[i % len(colors)]
            label = escape(model.split("-", 1)[1])
            points = [r for r in data if r["model"] == model]
            coords = [
                (pos(r["probability"]), 274 - 250 * r["accuracy"]) for r in points
            ]
            path = " ".join(f"{x},{y}" for x, y in coords)
            svg += f'<polyline points="{path}" stroke="{color}" stroke-width="2.5" fill="none"/>'
            for (x, y), r in zip(coords, points):
                svg += f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{label} · {r["probability"]:.1%} noise · {r["accuracy"]:.2%} accuracy · SD {100*r["sd"]:.2f} pp</title></circle>'
            stats.append(
                [
                    f'<b style="color:{color}">● {label}</b>',
                    *[f'{r["accuracy"]:.2%}' for r in points],
                ]
            )
        text += (
            f"<section><h2>{names[kind]}</h2>"
            + svg
            + "</svg>"
            + table(["Model", *[f"{q:.1%}" for q in levels]], stats)
            + "</section>"
        )
    return (
        text
        + "<p>Gaussian noise adds a standard normal value without clipping. Salt and pepper assigns zero or one with equal probability. Masking sets selected pixels to zero. Clean scores use one pass. Variation across seeds reflects corruption only.</p>"
    )


def write(out, report):
    title, content = (
        ("CNN performance", speed(report))
        if "checks" in report
        else ("Robustness by model", curves(report))
    )
    page = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LatentLens · {title}</title>{STYLE}<body><small>LATENTLENS / PHASE 3</small><h1>{title}</h1>{content}</body></html>'
    (out / "report.html").write_text(page, encoding="utf-8")
