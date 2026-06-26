from __future__ import annotations

from pathlib import Path
from datetime import datetime
import textwrap
import json
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

PROJECT = Path(r"C:\Users\zhangzibo\Desktop\summer intership\SakanaAI\Part5\bayesian_agent_evolution_single")
RUN = PROJECT / "outputs" / "rice_next_log_price_fundamental_real_llm_gen6"
OUT = PROJECT / "final_reports"
ASSETS = OUT / "assets"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

FULL_TREE = RUN / "evolution_tree.png"
ACTUAL_Y = RUN / "actual_y_next_log_price_level.png"

FONT_REG = r"C:\Windows\Fonts\arial.ttf"
FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
FONT_CN = r"C:\Windows\Fonts\msyh.ttc"


def font(size: int, bold: bool = False, cn: bool = False):
    path = FONT_CN if cn else (FONT_BOLD if bold else FONT_REG)
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: int):
    lines = []
    for raw in text.split("\n"):
        if not raw:
            lines.append("")
            continue
        words = raw.split(" ")
        current = ""
        for w in words:
            candidate = w if not current else current + " " + w
            bbox = draw.textbbox((0, 0), candidate, font=fnt)
            if bbox[2] - bbox[0] <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = w
        if current:
            lines.append(current)
    return lines


def text_size(draw, text, fnt):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]



def feature_alias(feature: str) -> str:
    """Readable variable name while preserving the original feature identity."""
    # In the final tree overview we should not collapse variables into vague
    # categories such as "fertilizer". The purpose of this figure is to show
    # what each mutation changed, so we keep the original feature components and
    # only replace underscores by spaces for readability.
    return str(feature).replace("_", " ")


def wrap_feature_change(prefix: str, feature: str, max_chars: int = 30, max_lines: int = 3) -> list[str]:
    """Return wrapped lines such as '+ fertilizer phosphate / rock return lag1'."""
    words = feature_alias(feature).split()
    if not words:
        return [prefix.strip()]
    lines: list[str] = []
    current = prefix.rstrip()
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) <= max_chars or current.strip() == prefix.strip():
            current = candidate
        else:
            lines.append(current)
            current = word
            if len(lines) >= max_lines - 1:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    if len(lines) == max_lines and len(" ".join(lines).replace(prefix, "").split()) < len(words):
        lines[-1] = lines[-1].rstrip() + " ..."
    return lines[:max_lines]


def simplify_node_label(node: dict, parent: dict | None = None) -> list[str]:
    """Short multi-line label emphasizing the exact change relative to parent."""
    gen = node.get("generation", "?")
    mutation = str(node.get("mutation_type", ""))
    node_id = str(node.get("node_id", ""))
    posterior = float(node.get("posterior_weight", 0.0) or 0.0)
    features = list(node.get("feature_set") or [])
    parent_features = list(parent.get("feature_set") or []) if parent else []
    added = [f for f in features if f not in parent_features]
    removed = [f for f in parent_features if f not in features]

    if "root" in mutation:
        lines = [f"G{gen} root"]
        if features:
            lines += wrap_feature_change("=", features[0])
        else:
            lines.append("baseline")
    elif "self" in mutation or node_id.endswith("_self"):
        lines = [f"G{gen} copy", "kept parent", "variables"]
    elif "fresh" in node_id:
        lines = [f"G{gen} fresh"]
        lines += wrap_feature_change("+", added[0] if added else (features[0] if features else "new idea"))
    elif added:
        lines = [f"G{gen} mut"]
        lines += wrap_feature_change("+", added[0])
    elif removed:
        lines = [f"G{gen} mut"]
        lines += wrap_feature_change("-", removed[0])
    else:
        lines = [f"G{gen} mut", "model tweak", "same variables"]
    lines.append(f"post {posterior:.2f}")
    return lines

def make_full_tree_overview_image() -> Path:
    """Draw the full evolution tree shape with readable short node labels only."""
    path = ASSETS / "evolution_full_tree_overview_readable.png"
    data = json.loads((RUN / "all_nodes.json").read_text(encoding="utf-8"))
    nodes = list(data.values())
    by_gen: dict[int, list[dict]] = {}
    for n in nodes:
        by_gen.setdefault(int(n.get("generation", 0)), []).append(n)
    for gen, items in by_gen.items():
        # Stable ordering: parents first, then by posterior, then id.
        items.sort(key=lambda x: (x.get("parent_id") or "", -float(x.get("posterior_weight", 0) or 0), x.get("node_id", "")))

    W = 3200
    top = 150
    row_gap = 245
    box_w = 300
    box_h = 154
    H = top + (max(by_gen) + 1) * row_gap + 170
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title_f = font(52, bold=True)
    label_f = font(24, bold=True)
    small_f = font(20)
    d.text((80, 40), "Full evolution tree overview with readable node names", font=title_f, fill=(25, 70, 120))
    d.text((80, 102), "This figure preserves the complete tree shape and labels each node by its mutation/change.", font=small_f, fill=(80, 80, 80))

    pos: dict[str, tuple[int, int, int, int]] = {}
    for gen in sorted(by_gen):
        items = by_gen[gen]
        n = len(items)
        spacing = (W - 2 * 80 - box_w) / max(1, n - 1) if n > 1 else 0
        y = top + gen * row_gap
        for i, node in enumerate(items):
            x = int(80 + i * spacing) if n > 1 else int((W - box_w) / 2)
            posterior = float(node.get("posterior_weight", 0) or 0)
            green = int(238 - min(130, posterior * 150))
            fill = (green, 250, green)
            outline = (55, 115, 55) if posterior > 0.25 else (140, 160, 140)
            d.rounded_rectangle((x, y, x + box_w, y + box_h), radius=18, fill=fill, outline=outline, width=4 if posterior > 0.25 else 2)
            parent = data.get(node.get("parent_id")) if node.get("parent_id") else None
            lines = simplify_node_label(node, parent)
            yy = y + 13
            for line in lines:
                tw, th = text_size(d, line, label_f if yy == y + 13 else small_f)
                d.text((x + (box_w - tw) / 2, yy), line, font=label_f if yy == y + 13 else small_f, fill=(20, 45, 20))
                yy += 26
            pos[node["node_id"]] = (x, y, box_w, box_h)

    # Edges after boxes positions are known.
    for node in nodes:
        pid = node.get("parent_id")
        nid = node.get("node_id")
        if pid in pos and nid in pos:
            x1, y1, w1, h1 = pos[pid]
            x2, y2, w2, h2 = pos[nid]
            draw_arrow(d, (x1 + w1 // 2, y1 + h1), (x2 + w2 // 2, y2), fill=(120, 120, 120), width=3)

    # Generation labels.
    for gen in sorted(by_gen):
        y = top + gen * row_gap + 35
        d.text((18, y), f"G{gen}", font=font(32, bold=True), fill=(55, 90, 130))

    # Legend.
    ly = H - 120
    d.rounded_rectangle((80, ly, W - 80, ly + 70), radius=16, fill=(245, 248, 255), outline=(140, 160, 190), width=2)
    d.text((110, ly + 18), "Darker green = higher posterior-like belief. Mutation labels show the exact added/removed variable, not only a broad category.", font=small_f, fill=(40, 40, 40))
    img.save(path)
    return path


def make_formula_image(name: str, title: str, lines: list[str], width: int = 1800) -> Path:
    title_font = font(38, bold=True)
    line_font = font(34)
    small_font = font(26)
    pad = 50
    line_gap = 22
    dummy = Image.new("RGB", (width, 100), "white")
    d = ImageDraw.Draw(dummy)
    wrapped = []
    for line in lines:
        wrapped.extend(wrap_text(d, line, line_font, width - 2 * pad))
    height = pad + 52 + 28 + len(wrapped) * 50 + max(0, len(wrapped)-1) * line_gap + pad
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((12, 12, width-12, height-12), radius=28, outline=(50, 90, 140), width=4, fill=(248, 252, 255))
    d.text((pad, pad), title, font=title_font, fill=(24, 64, 110))
    y = pad + 78
    for line in wrapped:
        d.text((pad, y), line, font=line_font, fill=(20, 20, 20))
        y += 50 + line_gap
    path = ASSETS / name
    img.save(path)
    return path


def make_latex_formula_image(name: str, title: str, body_tex: str, width: int = 1800) -> Path:
    """Compile a LaTeX formula block and insert it as a high-resolution PNG.

    The final report receives a normal image, so Google Docs will not try to
    reinterpret raw LaTeX, Unicode math symbols, or Word equation markup.
    """
    out_path = ASSETS / name
    build_dir = ASSETS / "_latex_formula_build" / Path(name).stem
    build_dir.mkdir(parents=True, exist_ok=True)
    tex_path = build_dir / "formula.tex"
    escaped_title = title.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    tex = rf"""
\documentclass[border=2pt]{{standalone}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{amsmath,amssymb}}
\usepackage{{xcolor}}
\usepackage{{varwidth}}
\begin{{document}}
\begin{{varwidth}}{{15.5cm}}
{{\sffamily\bfseries\Large\color[RGB]{{24,64,110}} {escaped_title}}}\\[0.9em]
{{\sffamily
{body_tex}
}}
\end{{varwidth}}
\end{{document}}
""".strip()
    tex_path.write_text(tex, encoding="utf-8")

    pdflatex = shutil.which("pdflatex")
    poppler_exe = Path(r"C:\Users\zhangzibo\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin\pdftoppm.exe")
    pdftoppm = str(poppler_exe) if poppler_exe.exists() else shutil.which("pdftoppm")
    if not pdflatex or not pdftoppm:
        return make_formula_image(
            name,
            title,
            ["LaTeX renderer was not available; see the report source for the formula."],
            width=width,
        )

    try:
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=build_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        pdf_path = build_dir / "formula.pdf"
        png_prefix = build_dir / "formula_rendered"
        subprocess.run(
            [pdftoppm, "-png", "-singlefile", "-r", "260", str(pdf_path), str(png_prefix)],
            cwd=build_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        rendered = Image.open(str(png_prefix) + ".png").convert("RGB")
    except Exception as exc:
        return make_formula_image(name, title, [f"LaTeX rendering failed: {exc}"], width=width)

    pad = 58
    max_content_w = width - 2 * pad
    if rendered.width > max_content_w:
        scale = max_content_w / rendered.width
        rendered = rendered.resize((int(rendered.width * scale), int(rendered.height * scale)), Image.Resampling.LANCZOS)
    height = rendered.height + 2 * pad
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((12, 12, width - 12, height - 12), radius=28, outline=(50, 90, 140), width=4, fill=(248, 252, 255))
    img.paste(rendered, (pad, pad))
    img.save(out_path)
    return out_path


def draw_arrow(draw, start, end, fill=(80, 80, 80), width=5):
    import math
    draw.line([start, end], fill=fill, width=width)
    sx, sy = start
    ex, ey = end
    angle = math.atan2(ey - sy, ex - sx)
    head_len = 22
    for delta in (math.pi * 0.82, -math.pi * 0.82):
        x = ex + head_len * math.cos(angle + delta)
        y = ey + head_len * math.sin(angle + delta)
        draw.line([(ex, ey), (x, y)], fill=fill, width=width)


def make_key_path_image() -> Path:
    """Draw a readable enlarged path; all text is kept inside node boxes."""
    path = ASSETS / "evolution_key_path_readable.png"
    W, H = 2200, 1450
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title_f = font(46, bold=True)
    node_f = font(23)
    node_b = font(28, bold=True)
    small_f = font(21)
    d.text((70, 45), "Readable key path from the six-generation evolution tree", font=title_f, fill=(25, 70, 120))
    d.text((70, 112), "The full original tree is kept as a separate artifact, but it is too dense for inline Google Docs display.", font=small_f, fill=(90, 90, 90))

    def split_feature_name(name: str, max_len: int = 34) -> list[str]:
        """Split long snake_case feature names into readable short lines."""
        if len(name) <= max_len:
            return [name]
        parts = name.split("_")
        lines: list[str] = []
        current = ""
        for part in parts:
            candidate = part if not current else current + "_" + part
            if len(candidate) <= max_len:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = part
        if current:
            lines.append(current)
        return lines

    def draw_node_card(title: str, variables: list[str], metrics: list[str], x: int, y: int, w: int, h: int, fill):
        d.rounded_rectangle((x, y, x + w, y + h), radius=28, fill=fill, outline=(55, 105, 55), width=5)
        d.text((x + 30, y + 24), title, font=node_b, fill=(20, 60, 30))
        yy = y + 78
        d.text((x + 30, yy), "variables:", font=small_f, fill=(60, 60, 60))
        yy += 36
        for var in variables:
            for line in split_feature_name(var):
                d.text((x + 30, yy), line, font=node_f, fill=(20, 20, 20))
                yy += 32
            yy += 4
        yy += 8
        for line in metrics:
            d.text((x + 30, yy), line, font=small_f, fill=(30, 55, 30))
            yy += 30

    nodes = [
        {
            "title": "Initial root",
            "variables": ["usd_jpy_return_lag1"],
            "metrics": ["BIC 60.872", "posterior 0.4166", "gen RMSE 0.7459"],
            "xywh": (90, 250, 760, 320),
            "fill": (220, 245, 210),
        },
        {
            "title": "G1: fertilizer enters",
            "variables": ["usd_jpy_return_lag1", "+ fertilizer_phosphate_rock_return_lag1"],
            "metrics": ["BIC 59.828", "posterior 0.2601", "gen RMSE 0.7287"],
            "xywh": (1080, 250, 800, 350),
            "fill": (205, 240, 205),
        },
        {
            "title": "G3: fresh fertilizer hypothesis",
            "variables": ["fertilizer_phosphate_rock_return_lag1"],
            "metrics": ["BIC 55.877", "posterior 0.8106", "gen RMSE 0.7274"],
            "xywh": (90, 720, 820, 340),
            "fill": (150, 235, 135),
        },
        {
            "title": "G4-G6: preserved best node",
            "variables": ["fertilizer_phosphate_rock_return_lag1"],
            "metrics": ["Final posterior 0.8358", "BIC 55.877", "train RMSE 0.1674", "gen RMSE 0.7274"],
            "xywh": (1080, 720, 840, 365),
            "fill": (115, 235, 95),
        },
    ]
    for node in nodes:
        x, y, w, h = node["xywh"]
        draw_node_card(node["title"], node["variables"], node["metrics"], x, y, w, h, node["fill"])

    # arrows are offset so they do not cover text.
    draw_arrow(d, (850, 410), (1080, 410), fill=(70, 70, 70), width=6)
    draw_arrow(d, (1380, 600), (520, 720), fill=(70, 70, 70), width=5)
    draw_arrow(d, (910, 890), (1080, 890), fill=(70, 70, 70), width=6)

    # interpretation box
    x, y, w, h = 90, 1190, 2020, 180
    d.rounded_rectangle((x, y, x + w, y + h), radius=24, fill=(245, 248, 255), outline=(80, 110, 160), width=3)
    d.text((x + 30, y + 25), "Interpretation", font=node_b, fill=(25, 70, 120))
    interp = (
        "Once fertilizer/input-cost variables entered the candidate population, posterior-like belief shifted toward fertilizer-based hypotheses. "
        "This supports the proof-of-concept claim that the agent can propose, test, preserve, and evolve interpretable economic hypotheses."
    )
    yy = y + 72
    for line in wrap_text(d, interp, node_f, w - 60):
        d.text((x + 30, yy), line, font=node_f, fill=(30, 30, 30))
        yy += 34
    img.save(path)
    return path

def set_doc_defaults(doc: Document, chinese=False):
    styles = doc.styles
    base_font = 'Microsoft YaHei' if chinese else 'Arial'
    styles['Normal'].font.name = base_font
    styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    styles['Normal'].font.size = Pt(10.5)
    for style_name, size, color in [
        ('Title', 22, '1F4E79'),
        ('Heading 1', 16, '1F4E79'),
        ('Heading 2', 13, '2F5597'),
        ('Heading 3', 11.5, '1F4E79'),
    ]:
        st = styles[style_name]
        st.font.name = base_font
        st._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)


def set_cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tcPr.append(shd)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(h)
        set_cell_shading(cell, 'D9EAF7')
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    doc.add_paragraph('')


def add_image(doc, path: Path, caption: str, width: float = 6.5):
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        r.add_picture(str(path), width=Inches(width))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            run.italic = True
            run.font.size = Pt(9)


def bullets(doc, items):
    for item in items:
        doc.add_paragraph(item, style='List Bullet')


def nums(doc, items):
    for item in items:
        doc.add_paragraph(item, style='List Number')


def title(doc, main, sub):
    p = doc.add_paragraph(style='Title')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(main)
    s = doc.add_paragraph()
    s.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.add_run(sub).italic = True
    doc.add_paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}. Main run folder: {RUN}")


# Create assets.
formula_1 = make_latex_formula_image(
    "formula_hypothesis_prior_posterior.png",
    "Bayesian comparison over hypotheses",
    r"""
Let $H$ be a candidate hypothesis / model / node.
\[
\Pi(H) = \Pr(H \text{ is correct or useful before observing } D).
\]
After the agent collects data $D$:
\[
\Pi(H\mid D)=
\frac{p(D\mid H)\,\Pi(H)}
{\sum_{H'} p(D\mid H')\,\Pi(H')}.
\]
The posterior of a good parent hypothesis becomes prior pressure for its mutated descendants.
""",
)
formula_2 = make_latex_formula_image(
    "formula_node_conditional_distribution.png",
    "Hypothesis as a conditional distribution node",
    r"""
A node $H_v$ is determined by explanatory factors $X_v$ and a conditional distribution:
\[
H_v = \bigl(X_v,\; P_v(Y\mid X_v)\bigr).
\]
Special regression form used in the proof of concept:
\[
Y = f_{\theta}(X_v) + \varepsilon,\qquad
\varepsilon \stackrel{\mathrm{i.i.d.}}{\sim} F_{\varepsilon}.
\]
The LLM proposal may change $X_v$, the function family $f_{\theta}$, and the noise assumption.
""",
)
formula_3 = make_latex_formula_image(
    "formula_bic_posterior.png",
    "BIC approximation to Bayesian model evidence",
    r"""
Full Bayesian evidence for node $v$:
\[
m_v(D)=\int p(D\mid v,\theta)\,\rho_v(d\theta).
\]
Bayesian Information Criterion:
\[
\mathrm{BIC}(v)=k_v\log n-2\log L_v(\hat{\theta}_v).
\]
Asymptotic evidence approximation and agent update:
\[
\log m_v(D)\approx -\frac{1}{2}\mathrm{BIC}(v)+C,\qquad
\Pi(v\mid D)\propto \Pi(v)\exp\!\left[-\frac{1}{2}\mathrm{BIC}(v)\right].
\]
""",
)
full_tree_overview = make_full_tree_overview_image()
key_path = make_key_path_image()




def add_regression_sentence_en(doc: Document):
    """Add a sentence with a true Word subscript for theta in f_theta."""
    doc.add_paragraph(
        "Each hypothesis H is determined by explanatory variables or influence factors X and by the conditional distribution of the target Y given X. "
        "In the current implementation, I mainly use the special regression form shown in Formula Block 2 below. "
        "More general conditional distributions P(Y | X) can be used in future versions."
    )

def add_regression_sentence_zh(doc: Document):
    """Add a Chinese sentence with a true Word subscript for theta in f_theta."""
    doc.add_paragraph(
        "每个假设 H 由自变量/影响因子 X 和给定 X 后 Y 的条件分布 P(Y | X) 决定。"
        "当前实现主要使用下方公式图 2 中展示的特殊回归形式；理论上可以推广到更一般的条件分布。"
    )

def overwrite_formula_2_with_subscript() -> Path:
    """Create formula image 2 with theta drawn as an ASCII visual subscript.

    We intentionally use ASCII 'theta' and 'epsilon' in this image because some
    Google Docs import/rendering paths and Windows bitmap fonts can turn Greek
    letters into '?' characters.
    """
    path = ASSETS / "formula_node_conditional_distribution.png"
    W, H = 1800, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title_font = font(38, bold=True)
    line_font = font(34)
    small_font = font(31)
    sub_font = font(20)
    pad = 50
    d.rounded_rectangle((12, 12, W-12, H-12), radius=28, outline=(50, 90, 140), width=4, fill=(248, 252, 255))
    d.text((pad, pad), "Hypothesis as a conditional distribution node", font=title_font, fill=(24, 64, 110))
    y = 145
    d.text((pad, y), "A node H is determined by explanatory factors X and a conditional distribution P(Y | X).", font=line_font, fill=(20, 20, 20))
    y += 82

    prefix = "Special regression form used in the proof of concept:  Y = "
    d.text((pad, y), prefix, font=line_font, fill=(20, 20, 20))
    x = pad + text_size(d, prefix, line_font)[0]
    d.text((x, y), "f", font=line_font, fill=(20, 20, 20))
    x += text_size(d, "f", line_font)[0] + 1
    d.text((x, y + 22), "theta", font=sub_font, fill=(20, 20, 20))
    x += text_size(d, "theta", sub_font)[0] + 5
    d.text((x, y), "(X) + epsilon.", font=line_font, fill=(20, 20, 20))
    y += 82

    d.text((pad, y), "Here ", font=line_font, fill=(20, 20, 20))
    x = pad + text_size(d, "Here ", line_font)[0]
    d.text((x, y), "f", font=line_font, fill=(20, 20, 20))
    x += text_size(d, "f", line_font)[0] + 1
    d.text((x, y + 22), "theta", font=sub_font, fill=(20, 20, 20))
    x += text_size(d, "theta", sub_font)[0] + 5
    rest = " is the proposed relation from X to rice price, and epsilon is an i.i.d. noise term."
    d.text((x, y), rest, font=line_font, fill=(20, 20, 20))
    y += 82
    d.text((pad, y), "The LLM proposal may change X, the function family f, and the distributional assumption for epsilon.", font=small_font, fill=(20, 20, 20))
    img.save(path)
    return path

# Formula block 2 is now rendered from LaTeX above. Do not overwrite it with
# the older PIL-only fallback.

def build_english():
    doc = Document()
    set_doc_defaults(doc, chinese=False)
    sec = doc.sections[0]
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)

    title(doc, "Final Report: Bayesian Agent Evolution for Autonomous Hypothesis Testing", "Proof of Concept on Japanese Rice Price Hypothesis Discovery")

    doc.add_heading("1. Topic and Motivation", level=1)
    doc.add_paragraph(
        "In this project, my goal is to build an AI agent that can automatically propose hypotheses for a given research topic, test those hypotheses through experiments, and then perform further hypothesis tests based on the completed results. The intended behavior is iterative knowledge improvement rather than a one-shot prediction pipeline."
    )
    doc.add_paragraph(
        "For the proof of concept, I restrict the topic to studying factors that influence the average Japanese rice price. Many hypotheses or models can be proposed. For example, one hypothesis may state that the logarithm of rice price is linearly affected by an interest-rate variable plus an independent Gaussian disturbance. Another hypothesis may state that rice price is jointly affected by interest rates, fertilizer prices, exchange rates, and other factors through a linear model."
    )
    doc.add_paragraph(
        "The key question is how to compare different hypotheses objectively. We can compare training error and generalization error, but those metrics usually do not directly decide whether a model is scientifically simple. Simplicity is one of the central standards in scientific modeling: a small, interpretable hypothesis is often more valuable than a slightly lower-error model that adds many unnecessary variables. This motivates the Bayesian hypothesis-comparison framework used here."
    )
    add_image(doc, formula_1, "Rendered formula block 1. Prior and posterior belief over hypotheses. These formulas are inserted as images so that Google Docs displays them correctly.", width=6.7)

    doc.add_heading("2. Hypotheses, Nodes, and the Evolution Tree", level=1)
    doc.add_paragraph(
        "A central design choice is to treat model, node, and hypothesis as essentially the same concept. Each node in the evolution tree is a possible model of rice price proposed by the LLM from existing knowledge, previous results, and economic intuition. The color of a node represents the posterior-like probability assigned to that hypothesis after evaluation."
    )
    add_image(doc, full_tree_overview, "Figure 1. Full evolution tree overview. This preserves the complete branching form but replaces unreadable small metrics with short node names and posterior values.", width=6.9)
    add_image(doc, key_path, "Figure 2. Enlarged local best-evolution path. This zooms in on the branch where fertilizer variables entered and then dominated the posterior mass.", width=6.9)
    add_regression_sentence_en(doc)
    add_image(doc, formula_2, "Rendered formula block 2. A hypothesis node as a conditional distribution P(Y | X), with the implemented regression special case.", width=6.7)
    doc.add_paragraph("The evolutionary workflow is:")
    nums(doc, [
        "The LLM proposes initial hypotheses about rice-price factors and model forms.",
        "Every selected parent has one self-copy child, which preserves a good model, and c_n mutated children proposed by the LLM under mutation rules.",
        "Each child is evaluated by a separate experiment: the system collects or selects the target rice-price data Y and explanatory variables X, aligns time axes, checks leakage, fits parameters, and scores the model.",
        "Besides descendants of previous parents, every generation may also include fresh LLM-proposed nodes. This imitates external-species pressure or new scientific ideas entering the population.",
        "High-posterior models survive as parents for the next generation; low-posterior models are discarded."
    ])

    doc.add_heading("3. Bayesian Model Comparison and BIC", level=1)
    doc.add_paragraph(
        "The Bayesian comparison starts by assigning a prior distribution Pi over the set of proposed hypotheses. Pi(H) is interpreted as the prior probability that hypothesis H is correct or useful. After the agent designs or executes an experiment and obtains dataset D, the prior is updated to Pi(H | D). The posterior probability of a successful hypothesis then becomes prior pressure for the next round of hypotheses derived from it."
    )
    doc.add_paragraph(
        "Theoretically, for every child node we would compute a posterior distribution over both the node v and its parameters theta, and then integrate theta out to obtain the posterior belief for v. In practice, exact marginal likelihood is expensive for a proof-of-concept agent that evaluates many LLM proposals. Therefore I use BIC, the Bayesian Information Criterion, as an asymptotic approximation to Bayesian model evidence."
    )
    add_image(doc, formula_3, "Rendered formula block 3. BIC-based posterior update. The correct update is prior times exp(-0.5 BIC), not raw BIC times prior.", width=6.7)
    doc.add_paragraph(
        "This is why BIC is more than a mathematically natural choice. It turns each fitted hypothesis into a Bayesian-style fitness value while automatically penalizing unnecessary parameters. This is important because an LLM may otherwise keep adding weak variables. BIC rejects additional variables unless their likelihood improvement is large enough to justify the added complexity."
    )

    doc.add_heading("4. Rice Price Experiment and Result", level=1)
    doc.add_paragraph(
        "The completed proof-of-concept run is stored in outputs/rice_next_log_price_fundamental_real_llm_gen6. The target is the next-month log Japanese rice price. The feature universe contains 402 objective non-rice-derived candidate features, including 86 fundamental or environmental features."
    )
    add_table(doc, ["Hypothesis", "Variables", "BIC", "Posterior-like belief", "Train RMSE", "Generalization RMSE"], [
        ["Initial root baseline", "usd_jpy_return_lag1", "60.872", "0.4166", "0.1706", "0.7459"],
        ["Best final evolved hypothesis", "fertilizer_phosphate_rock_return_lag1", "55.877", "0.8358", "0.1674", "0.7274"],
        ["Final two-variable descendant", "fertilizer_phosphate_rock_return_lag1 + usd_jpy_momentum_3m_lag1", "58.581", "0.0801", "0.1544", "0.7250"],
    ])
    doc.add_paragraph(
        "My original expectation was that the LLM would gradually increase model complexity by adding meaningful variables and thereby improve model performance, while keeping the proposed variables more interpretable than a pure black-box model such as a neural network. The result partially supports this expectation. The discovered variables, especially fertilizer-price-derived variables, are economically interpretable. However, model complexity did not grow very much."
    )
    doc.add_paragraph(
        "There are two likely reasons. First, the automatically collected or selected data quality is not always high; many proposed variables do not explain rice prices well after proper time alignment. BIC then rejects those variables because it penalizes useless added parameters. From the perspective of avoiding overfitting, this is actually a good sign. Second, I have not yet implemented a full system where the LLM proposes entirely new model families and writes validated parameter-estimation code. The current proof of concept mainly uses linear models and simple derivatives, so model mismatch is likely."
    )
    doc.add_heading("5. Relation to AI Scientist v2", level=1)
    doc.add_paragraph(
        "I also explored AI Scientist v2. Given a topic and an experimental method, AI Scientist v2 can carry out a research process containing preliminary investigation, hyperparameter fine-tuning, and experiment execution. This suggests a natural future extension: my Bayesian hypothesis-evolution agent could use an AI-Scientist-style subsystem to propose richer model families and experimental code, while the Bayesian/BIC layer continues to decide which hypotheses survive."
    )
    doc.add_paragraph(
        "In the current experiment, training and generalization error decrease only modestly. This is likely because the implemented model family is still mostly linear or linear-derived. The agent demonstrates the hypothesis-evolution loop, but richer model proposal and safer generated evaluator code are needed for stronger predictive improvements."
    )

    doc.add_heading("6. Limitations", level=1)
    bullets(doc, [
        "This is a proof of concept, not a production scientific platform.",
        "The workflow is slow because each generation may require LLM proposal, data planning, model fitting, diagnostics, and reporting.",
        "The result is predictive/hypothesis-discovery evidence, not causal identification. Fertilizer variables should not be described as proven causal factors without additional causal design.",
        "Data collection is still semi-automatic. The agent uses validated local data and deterministic collectors, but robust fully autonomous source discovery remains future work.",
        "BIC is conservative. It is useful against overfitting, but it may over-penalize useful complex models with interactions, nonlinearities, or regime changes.",
        "The current model family is limited. Future work should add richer models, but parameter estimation should remain deterministic and validated rather than directly set by the LLM.",
    ])

    doc.add_heading("7. Implementation and AI-Assisted Coding Disclosure", level=1)
    doc.add_paragraph(
        "This Part 5 project should be understood as a proof-of-concept prototype. A substantial part of the implementation code was produced through AI-assisted vibe coding based on the Bayesian-agent design document and iterative workflow specifications. The human contribution was the conceptual framing, hypothesis-as-node model, BIC/posterior idea, task selection, workflow planning, debugging, output inspection, and design constraints."
    )
    doc.add_paragraph(
        "For several major workflow functions, the author first specified the function purpose, interface, and expected behavior, sometimes leaving a pass statement or a short note. The AI assistant then filled in many implementation details. The code should be audited and refactored further before being used as a reliable scientific system."
    )

    doc.add_heading("Appendix: Full Tree Artifact", level=1)
    doc.add_paragraph(
        "The full original evolution tree is too dense to read after inline insertion into Google Docs. The recommended solution is to use the simplified key-path figure in the main report and open the full image separately from the run folder when detailed inspection is needed."
    )
    doc.add_paragraph(str(FULL_TREE))
    return doc


def build_chinese():
    doc = Document()
    set_doc_defaults(doc, chinese=True)
    sec = doc.sections[0]
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    title(doc, "最终报告参考中文版：用于自动假设检验的贝叶斯 Agent 进化", "以日本米价影响因素发现为 Proof of Concept")
    doc.add_heading("1. 课题与动机", level=1)
    doc.add_paragraph("在这个项目中，我的目标是写一个 AI agent，使其能够自动针对某个课题提出假设检验，通过实验验证这些假设，并在已经完成的检验基础上进一步提出新假设，从而自动完成知识的迭代。")
    doc.add_paragraph("作为 proof of concept，我把课题限制为研究影响日本平均米价的因素。很多假设/模型都可以被提出，例如米价对数受利率线性影响并叠加独立同分布正态扰动，或者米价同时受到利率、化肥价格、汇率等因素的线性影响。")
    doc.add_paragraph("核心问题是如何用客观标准比较不同假设。训练误差和泛化误差有用，但它们通常不能充分决定模型的简洁性，而简洁性是科学研究中很重要的标准。因此我采用基于贝叶斯后验的假设比较方法。")
    add_image(doc, formula_1, "公式图 1：假设先验和后验。这里公式以图片形式插入，避免 Google Docs 无法渲染 raw LaTeX。", width=6.7)
    doc.add_heading("2. 假设、节点与进化树", level=1)
    doc.add_paragraph("在本文中，模型、节点、假设三个词基本同义。每个 node 都是 LLM 基于现有知识、上一轮结果和经济直觉提案或保留的米价模型。节点颜色代表该模型的后验式概率大小。")
    add_image(doc, key_path, "图 1：可读的关键进化路径图。完整进化树太密，放进 Google Docs 后字会太小，因此正文使用简化版。", width=6.9)
    doc.add_paragraph("每个假设 H 由自变量/影响因子 X 和给定 X 后 Y 的条件分布 P(Y | X) 决定。当前实现主要使用特殊回归形式 Y = f_theta(X) + epsilon，但理论上可以推广到更一般的条件分布。")
    add_image(doc, formula_2, "公式图 2：假设节点作为条件分布 P(Y | X)，以及当前实现使用的回归特殊形式。", width=6.7)
    nums(doc, [
        "LLM 提出初始假设。",
        "每个被选为 parent 的模型有一个 self-copy 子代和 c_n 个 LLM 突变子代。",
        "每个子代单独进行实验：收集或选择 Y 和 X，进行时间对齐、防止未来函数、拟合参数并评分。",
        "每代还允许 fresh LLM node 加入，模仿外来物种或新研究想法的压力。",
        "后验概率高的模型被保留为下一代 parent。",
    ])
    doc.add_heading("3. 贝叶斯假设比较与 BIC", level=1)
    doc.add_paragraph("我们先对已经提出的若干假设 H 赋予先验分布 Pi。Pi(H) 表示假设 H 正确或有用的先验概率。agent 设计实验并得到数据 D 后，计算后验 Pi(H | D)。优秀父节点的后验概率会成为下一轮基于它改进出的子节点的先验压力。")
    doc.add_paragraph("理论上，我们需要计算每个子代对 (v, theta) 的后验分布，并对 theta 积分得到节点 v 的后验分布。但为了方便计算，本项目采用 BIC，也就是 Bayesian Information Criterion，作为贝叶斯模型证据的渐近近似。")
    add_image(doc, formula_3, "公式图 3：基于 BIC 的后验更新。正确形式是 prior 乘以 exp(-0.5 BIC)，而不是直接乘以 BIC。", width=6.7)
    doc.add_paragraph("BIC 的关键价值是它既考虑拟合优度，又惩罚无用参数。因此当 LLM 乱加变量时，BIC 会拒绝不能带来足够 likelihood 提升的复杂模型。")
    doc.add_heading("4. 米价实验结果", level=1)
    doc.add_paragraph("最终 proof-of-concept 运行保存在 outputs/rice_next_log_price_fundamental_real_llm_gen6。目标变量是下一期日本米价对数。候选特征包含 402 个非米价派生客观变量，其中 86 个是 fundamental/environment 变量。")
    add_table(doc, ["假设", "变量", "BIC", "后验式信念", "训练 RMSE", "泛化 RMSE"], [
        ["初始 root baseline", "usd_jpy_return_lag1", "60.872", "0.4166", "0.1706", "0.7459"],
        ["最终最佳进化假设", "fertilizer_phosphate_rock_return_lag1", "55.877", "0.8358", "0.1674", "0.7274"],
        ["最终二变量后代", "fertilizer_phosphate_rock_return_lag1 + usd_jpy_momentum_3m_lag1", "58.581", "0.0801", "0.1544", "0.7250"],
    ])
    doc.add_paragraph("实验结果部分符合预期：LLM 提出的并最终进化出的变量包括化肥价格派生变量，具有经济解释性。但模型复杂度很难提升，可能因为自动收集/选择的数据质量不高，以及 BIC 会自动惩罚无用参数。另一方面，当前还没有真正实现让 LLM 自己提出复杂模型并写出经过验证的参数估计代码，所以线性模型 mismatch 也限制了改进幅度。")
    doc.add_heading("5. 与 AI Scientist v2 的关系", level=1)
    doc.add_paragraph("我也尝试过 AI Scientist v2。给定课题和实验方法时，它可以通过 preliminary investigation、hyperparameter fine-tuning 和 execute experiment 等流程完成实验。未来可以把复杂模型提案和实验代码生成交给 AI-Scientist-style 系统，而本项目的 Bayesian/BIC 层负责决定哪些假设保留。")
    doc.add_heading("6. 不足", level=1)
    bullets(doc, [
        "这是 proof of concept，不是生产级科研平台。",
        "运行速度慢。",
        "不能直接说明因果关系。",
        "数据收集仍然半自动。",
        "BIC 对参数数量惩罚较重，可能拒绝有用但复杂的模型。",
        "当前模型族主要是线性模型，可能存在 model mismatch。",
    ])
    doc.add_heading("7. AI 辅助编码说明", level=1)
    doc.add_paragraph("Part 5 的大部分实现代码是基于我写的 Bayesian-agent 设计文档和工作流规划，通过 AI-assisted vibe coding 生成和迭代完成的。我的主要贡献是概念框架、hypothesis-as-node 建模、BIC/posterior 思路、任务选择、工作流规划、debug、检查输出和约束设计。")
    doc.add_heading("附录：完整进化树", level=1)
    doc.add_paragraph("完整进化树太密，直接放进 Google Docs 后字会看不清。因此正文使用关键路径图，完整图应从输出目录单独打开查看。")
    doc.add_paragraph(str(FULL_TREE))
    return doc


en = build_english()
zh = build_chinese()
en_path = OUT / "final_bayesian_agent_evolution_rice_price_report_en.docx"
zh_path = OUT / "final_bayesian_agent_evolution_rice_price_report_zh_reference.docx"
en.save(en_path)
zh.save(zh_path)
print(en_path)
print(zh_path)
print(full_tree_overview)
print(key_path)
print(formula_1, formula_2, formula_3)
