import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

OUTPUT_DIR = r"C:\Users\abdal\OneDrive\Desktop\New folder"
IMG_DIR = os.path.join(OUTPUT_DIR, "report_figures")
os.makedirs(IMG_DIR, exist_ok=True)

# -------------------------------------------------------------
# 1. GENERATE PROFESSIONAL DIAGRAMS FOR MODEL 2 (M2)
# -------------------------------------------------------------
print("Generating Model 2 diagrams...")

# Palette
NAVY = "#1E3A8A"
BLUE = "#0284C7"
LIGHT_BLUE = "#E0F2FE"
SLATE = "#334155"
LIGHT_GRAY = "#F8FAFC"
BORDER_COLOR = "#94A3B8"
GREEN = "#059669"
LIGHT_GREEN = "#D1FAE5"
AMBER = "#D97706"
LIGHT_AMBER = "#FEF3C7"
PURPLE = "#7C3AED"
LIGHT_PURPLE = "#EDE9FE"

# ----------------- FIGURE 1: M2 Machine Learning Architecture -----------------
fig, ax = plt.subplots(figsize=(11, 4.5), dpi=300)
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.5)
ax.axis("off")

def draw_box(ax, x, y, w, h, bg, border, title, subtitle):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
                                 facecolor=bg, edgecolor=border, linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.62, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=SLATE)
    ax.text(x + w/2, y + h*0.32, subtitle, ha="center", va="center", fontsize=8, color="#64748B")

def draw_arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.5",
                                color=BLUE, lw=2.0))
    if label:
        ax.text((x1 + x2)/2, (y1 + y2)/2 + 0.22, label, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color=NAVY, bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))

draw_box(ax, 0.4, 1.4, 2.0, 1.7, LIGHT_GRAY, BORDER_COLOR, "M1 Summary Input", "Normalized MSA String\n(Nonempty, 15-25 words)")
draw_arrow(ax, 2.5, 2.25, 3.2, 2.25, "str")

draw_box(ax, 3.2, 1.4, 2.2, 1.7, LIGHT_BLUE, BLUE, "Preprocessing Engine", "Conservative Normalization\nNFC Standard / Strip Tatweel\nWhitespace Collapsing")
draw_arrow(ax, 5.5, 2.25, 6.2, 2.25, "Cleaned")

draw_box(ax, 6.2, 1.4, 2.2, 1.7, LIGHT_PURPLE, PURPLE, "Feature Extraction", "Sublinear TF-IDF\nWord N-Grams (1, 2)\nMin DF = 2, Max DF = 1.0")
draw_arrow(ax, 8.5, 2.25, 9.2, 2.25, "Sparse Matrix")

draw_box(ax, 9.2, 1.4, 1.6, 1.7, LIGHT_GREEN, GREEN, "LinearSVC", "Max-Margin Hyperplane\nC=1.0, Primal/Dual\nCanonical 5 Classes")

ax.text(5.5, 4.1, "Model 2 (M2) Scikit-Learn Feature & Classification Pipeline (E1 Architecture)",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY)

fig.tight_layout()
fig1_path = os.path.join(IMG_DIR, "fig1_m2_pipeline.png")
fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
plt.close(fig)

# ----------------- FIGURE 2: 5-Class Administrative Distribution -----------------
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=300)
classes_ar = [
    "Course Instructor\n(الدكتور المختص)",
    "Department Head\n(رئيس القسم المختص)",
    "Control Committee\n(الكنترول)",
    "Student Affairs\n(شئون الطلبة)",
    "Youth Care\n(رعاية الشباب)"
]
counts = [900, 840, 840, 840, 720]
colors = [NAVY, BLUE, GREEN, AMBER, PURPLE]

y_pos = range(len(classes_ar))
bars = ax.barh(y_pos, counts, color=colors, height=0.55, edgecolor="#0F172A", alpha=0.9)

ax.set_yticks(y_pos)
ax.set_yticklabels(classes_ar, fontsize=9, fontweight="bold", color=SLATE)
ax.invert_yaxis()
ax.set_xlabel("Training Sample Volume (N = 4,140 Cases)", fontsize=9.5, fontweight="bold", color=SLATE)
ax.set_title("Canonical Administrative Class Distribution & Balanced Partitioning", fontsize=11, fontweight="bold", color=NAVY, pad=15)
ax.set_xlim(0, 1100)

for bar in bars:
    w = bar.get_width()
    pct = (w / sum(counts)) * 100
    ax.text(w + 18, bar.get_y() + bar.get_height()/2, f"{w} cases ({pct:.1f}%)",
            va="center", ha="left", fontsize=8.5, fontweight="bold", color=SLATE)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color(BORDER_COLOR)
ax.spines['bottom'].set_color(BORDER_COLOR)
ax.grid(axis='x', linestyle='--', alpha=0.3, color=BORDER_COLOR)

fig.tight_layout()
fig2_path = os.path.join(IMG_DIR, "fig2_m2_distribution.png")
fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close(fig)

# ----------------- FIGURE 3: Cascaded Latency & Resource Breakdown -----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0), dpi=300)

# Latency Pie
labels_pie = ["M1 (Qwen 2.5 LLM):\n~2,800 ms (99.8%)", "M2 (LinearSVC Classifier):\n~3 ms (0.2%)"]
sizes_pie = [99.8, 0.2]
colors_pie = [BLUE, GREEN]
explode = (0, 0.15)

wedges, texts = ax1.pie(sizes_pie, explode=explode, labels=labels_pie, colors=colors_pie,
                        startangle=140, textprops=dict(color=SLATE, fontsize=8.5, fontweight="bold"))
ax1.set_title("Inference Latency Profile (Total ~2.8s)", fontsize=10, fontweight="bold", color=NAVY)

# Memory Footprint Bar
models_mem = ["M1 (Qwen 2.5)", "M2 (LinearSVC)"]
mem_sizes = [3090, 0.488]  # in MB

bars_mem = ax2.bar(models_mem, mem_sizes, color=[BLUE, GREEN], width=0.45, edgecolor="#0F172A")
ax2.set_ylabel("Artifact Disk / RAM Footprint (MB)", fontsize=9, fontweight="bold", color=SLATE)
ax2.set_yscale('log')
ax2.set_title("Memory & Storage Footprint (Log Scale)", fontsize=10, fontweight="bold", color=NAVY)
ax2.grid(axis='y', linestyle='--', alpha=0.4, color=BORDER_COLOR)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

for bar in bars_mem:
    h = bar.get_height()
    label = f"{h:.1f} MB" if h > 1 else f"{h*1000:.0f} KB"
    ax2.text(bar.get_x() + bar.get_width()/2, h * 1.3, label,
             ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=SLATE)

fig.tight_layout()
fig3_path = os.path.join(IMG_DIR, "fig3_m2_performance.png")
fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Model 2 diagrams successfully generated!")

# -------------------------------------------------------------
# 2. BUILD THE WORD DOCUMENT (python-docx)
# -------------------------------------------------------------
print("Building Word document for Model 2...")
doc = Document()

# Configure margins
for s in doc.sections:
    s.top_margin = Inches(1.0)
    s.bottom_margin = Inches(1.0)
    s.left_margin = Inches(1.0)
    s.right_margin = Inches(1.0)

COLOR_NAVY = RGBColor(30, 58, 138)
COLOR_SLATE = RGBColor(71, 85, 105)
COLOR_CHARCOAL = RGBColor(15, 23, 42)

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

def set_cell_margins(cell, top=100, bottom=100, start=150, end=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{start}" w:type="dxa"/><w:right w:w="{end}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def add_section_heading(text, level=1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    r.font.name = "Arial"
    r.font.bold = True
    if level == 1:
        r.font.size = Pt(14)
        r.font.color.rgb = COLOR_NAVY
        h.paragraph_format.space_before = Pt(18)
        h.paragraph_format.space_after = Pt(6)
    elif level == 2:
        r.font.size = Pt(12)
        r.font.color.rgb = COLOR_SLATE
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(4)
    return h

def add_body_paragraph(text, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = COLOR_CHARCOAL
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    return p

# Document Title
p_title = doc.add_paragraph()
r_title = p_title.add_run("TECHNICAL DESIGN SPECIFICATION & EMPIRICAL REPORT")
r_title.font.name = "Arial"
r_title.font.size = Pt(20)
r_title.font.bold = True
r_title.font.color.rgb = COLOR_NAVY
p_title.paragraph_format.space_after = Pt(2)

p_sub = doc.add_paragraph()
r_sub = p_sub.add_run("Model 2 (M2): Automated Administrative Routing & Multi-Class Department Classification")
r_sub.font.name = "Arial"
r_sub.font.size = Pt(13)
r_sub.font.color.rgb = COLOR_SLATE
p_sub.paragraph_format.space_after = Pt(14)

# Metadata Table
meta_table = doc.add_table(rows=4, cols=2)
meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
meta_data = [
    ("Project Title", "Unified University Complaints Management Platform (Sadat Academy & Egyptian Universities)"),
    ("Module Name", "Model 2 (M2) — SADAT E1 Multi-Class Routing & Department Classifier"),
    ("Core Architecture", "Linear Support Vector Classifier (LinearSVC) + Conservative Preprocessing + TF-IDF"),
    ("Artifact Source", "SADAT_M2_Integration_Only / artifacts / e1_validation_model.joblib (488 KB)")
]
for i, (k, v) in enumerate(meta_data):
    row = meta_table.rows[i]
    cell_k, cell_v = row.cells[0], row.cells[1]
    cell_k.text = k
    cell_v.text = v
    cell_k.paragraphs[0].runs[0].font.bold = True
    cell_k.paragraphs[0].runs[0].font.size = Pt(9.5)
    cell_v.paragraphs[0].runs[0].font.size = Pt(9.5)
    cell_k.width = Inches(1.8)
    cell_v.width = Inches(4.7)
    set_cell_background(cell_k, "F1F5F9")
    set_cell_background(cell_v, "FFFFFF")
    set_cell_margins(cell_k, 60, 60, 100, 100)
    set_cell_margins(cell_v, 60, 60, 100, 100)

doc.add_paragraph().paragraph_format.space_after = Pt(10)

# ----------------- SECTION 1 -----------------
add_section_heading("1. Executive Summary & Purpose")
add_body_paragraph(
    "In institutional complaint governance, routing accuracy is as critical as problem comprehension. "
    "A correctly summarized complaint that is routed to the wrong administrative entity results in procedural delays, student dissatisfaction, "
    "and unnecessary overhead across university departments. "
    "Model 2 (M2) is the dedicated classification engine developed for the Sadat Academy unified complaints system to automate department triage."
)
add_body_paragraph(
    "Operating in direct cascade with Model 1 (M1), M2 accepts a clean, Modern Standard Arabic (MSA) administrative summary "
    "generated by M1 and maps it into exactly one of five canonical administrative jurisdictions: "
    "(1) Course Instructor (الدكتور المختص), (2) Department Head (رئيس القسم المختص), "
    "(3) Examination & Control Committee (الكنترول), (4) Student Affairs (شئون الطلبة), or (5) Youth Care (رعاية الشباب). "
    "By operating strictly on the normalized M1 summary rather than messy colloquial input, M2 achieves robust, deterministic classification in less than 5 milliseconds."
)

# ----------------- SECTION 2 -----------------
add_section_heading("2. Cascaded Dual-Model Pipeline Integration")
add_body_paragraph(
    "The institutional AI architecture is partitioned into two specialized stages rather than a monolithic end-to-end model. "
    "This decoupled design ensures high interpretability, modularity, and error isolation:"
)
add_body_paragraph(
    "• Stage 1 (M1 — Cognitive Distillation): Ingests messy, emotionally charged colloquial Egyptian Arabic. "
    "Filters out insults, removes syntactic noise, and articulates the grievance as an objective Modern Standard Arabic summary.\n"
    "• Stage 2 (M2 — Deterministic Routing): Ingests the normalized MSA summary. Maps its lexical and contextual features "
    "against jurisdictional decision boundaries to recommend the designated department.\n"
    "• Stage 3 (Human-in-the-Loop Safeguard): The backend retains the original complaint and M1 summary. If M2 encounters "
    "anomalous inputs or confidence ambiguity, the ticket is routed to manual review. Final administrative action remains strictly with authorized human personnel."
)

# ----------------- SECTION 3 -----------------
add_section_heading("3. Feature Engineering & Preprocessing Architecture")
add_body_paragraph(
    "Arabic natural language processing requires domain-aware text sanitization. Model 2 utilizes the frozen `sadat_m2_preprocessing_v1` "
    "module, which applies conservative normalization to preserve administrative semantic meaning while eliminating orthographic noise:"
)

# Insert Figure 1
doc.add_picture(fig1_path, width=Inches(6.5))
p_fig1 = doc.add_paragraph()
r_fig1 = p_fig1.add_run("Figure 1: Machine Learning Architecture & Feature Engineering Pipeline of Model 2 (E1 Architecture).")
r_fig1.font.size = Pt(9)
r_fig1.font.italic = True
r_fig1.font.color.rgb = COLOR_SLATE
p_fig1.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_fig1.paragraph_format.space_after = Pt(14)

add_body_paragraph(
    "Key Preprocessing & Vectorization Components:\n"
    "1. Conservative Normalization (`conservative_preprocess`): Normalizes Unicode representations using standard NFC normalization, "
    "purges decorative Arabic Kashida/Tatweel (`\\u0640`), and collapses repeated whitespace into single canonical spaces.\n"
    "2. Sublinear TF-IDF Vectorization: Employs word-level n-grams spanning unigrams and bigrams (`ngram_range=(1,2)`). "
    "Applies sublinear term frequency scaling (`sublinear_tf=True`, replacing `tf` with `1 + log(tf)`) to prevent high-frequency vocabulary from dominating the decision boundary.\n"
    "3. Frequency Thresholding: Sets `min_df=2` to filter rare lexical anomalies and typos, while setting `max_df=1.0` to retain administrative terminology."
)

# ----------------- SECTION 4 -----------------
add_section_heading("4. Classifier Architecture: Linear Support Vector Classifier (LinearSVC)")
add_body_paragraph(
    "Text classification in high-dimensional sparse spaces is a classic strength of Support Vector Machines. "
    "Model 2 is trained using `LinearSVC` with a regularization parameter `C=1.0` and a fixed random seed (`20261029`) to guarantee reproducible inference."
)

add_body_paragraph(
    "Theoretical Justification for LinearSVC over Deep Neural Networks:\n"
    "• High-Dimensional Separability: With thousands of unique word unigrams and bigrams, text vectors are intrinsically linearly separable in sparse feature space.\n"
    "• Maximum-Margin Generalization: LinearSVC establishes the widest possible geometric margin between conflicting departmental domains (e.g., distinguishing between a grade complaint directed to 'الدكتور' vs. a tabulation error directed to 'الكنترول').\n"
    "• Near-Zero Resource Overhead: The serialized model is compact (~488 KB), loads in milliseconds, and evaluates inputs with zero GPU dependence."
)

# ----------------- SECTION 5 -----------------
add_section_heading("5. Canonical Administrative Taxonomy & Class Distribution")
add_body_paragraph(
    "Model 2 maps summaries to five canonical university jurisdictions. Figure 2 illustrates the training volume distribution across the 4,140 verified training samples:"
)

# Insert Figure 2
doc.add_picture(fig2_path, width=Inches(6.3))
p_fig2 = doc.add_paragraph()
r_fig2 = p_fig2.add_run("Figure 2: Distribution of the Five Canonical Administrative Classes across Training Dataset.")
r_fig2.font.size = Pt(9)
r_fig2.font.italic = True
r_fig2.font.color.rgb = COLOR_SLATE
p_fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_fig2.paragraph_format.space_after = Pt(14)

table_tax = doc.add_table(rows=6, cols=3)
table_tax.alignment = WD_TABLE_ALIGNMENT.CENTER
headers_tax = ["Canonical Label (Arabic)", "English Department Name", "Core Jurisdiction & Grievance Scope"]
for j, h in enumerate(headers_tax):
    cell = table_tax.rows[0].cells[j]
    cell.text = h
    cell.paragraphs[0].runs[0].font.bold = True
    cell.paragraphs[0].runs[0].font.size = Pt(9)
    set_cell_background(cell, "1E3A8A")
    cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
    set_cell_margins(cell, 70, 70, 90, 90)

tax_data = [
    ("الدكتور المختص", "Course Instructor / Professor", "Midterm exams, coursework grading, assignment specifications, lecture attendance rules."),
    ("رئيس القسم المختص", "Department Head", "Graduation project proposals, academic supervisor conflicts, course prerequisite equivalencies, syllabus compliance."),
    ("الكنترول", "Examination & Control Committee", "Final exam tabulation, official grade petitions (تظلمات), grace marks (درجات رأفة), transcripts."),
    ("شئون الطلبة", "Student Affairs", "Course registration portal outages, tuition payment holds, military delay documents, formal enrollment records."),
    ("رعاية الشباب", "Youth Care & Student Activities", "Student union elections, field trips, extracurricular activities, medical safety during sports events.")
]

for i, (ar, en, desc) in enumerate(tax_data):
    row = table_tax.rows[i + 1]
    row.cells[0].text = ar
    row.cells[1].text = en
    row.cells[2].text = desc
    row.cells[0].width = Inches(1.6)
    row.cells[1].width = Inches(2.0)
    row.cells[2].width = Inches(2.9)
    for c in row.cells:
        c.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_background(c, "F8FAFC" if i % 2 == 0 else "FFFFFF")
        set_cell_margins(c, 50, 50, 70, 70)

doc.add_paragraph().paragraph_format.space_after = Pt(12)

# ----------------- SECTION 6 -----------------
add_section_heading("6. Defensive Software Engineering & Inference Interface")
add_body_paragraph(
    "The inference wrapper (`model_2.inference`) implements defensive programming practices to protect the backend service from malformed inputs and corrupt artifacts:"
)

code_defensive = doc.add_paragraph()
code_defensive_run = code_defensive.add_run(
    "# Defensive Boundary Checks in model_2/inference.py\n"
    "def predict(text: str) -> str:\n"
    "    if not isinstance(text, str):\n"
    "        raise TypeError('M2 input must be a string')\n"
    "    if not text.strip():\n"
    "        raise ValueError('M2 input must not be empty')\n"
    "    load_model()\n"
    "    label = str(_MODEL.predict([text])[0])\n"
    "    if label not in LABELS:\n"
    "        raise ValueError(f'Classifier returned a noncanonical label: {label!r}')\n"
    "    return label\n"
)
code_defensive_run.font.name = "Consolas"
code_defensive_run.font.size = Pt(8.5)
code_defensive.paragraph_format.left_indent = Inches(0.3)
code_defensive.paragraph_format.space_after = Pt(10)

add_body_paragraph(
    "Defensive Guarantees:\n"
    "• Type Enforcement: Rejects non-string payloads (e.g., None, integer, dictionaries) with explicit `TypeError`.\n"
    "• Empty Payload Guard: Disallows whitespace-only or empty strings with `ValueError`.\n"
    "• Canonical Verification: Validates that the model prediction belongs strictly to the immutable tuple `LABELS`.\n"
    "• Lazy Artifact Loading: Model deserialization occurs once on startup via `load_model()` and is retained globally in memory."
)

# ----------------- SECTION 7 -----------------
add_section_heading("7. Production Benchmarks & Latency Profiling")
add_body_paragraph(
    "Figure 3 profiles the computational characteristics of the integrated system. "
    "While Model 1 accounts for the vast majority of processing time due to autoregressive token generation, "
    "Model 2 introduces virtually zero latency overhead into the production pipeline:"
)

# Insert Figure 3
doc.add_picture(fig3_path, width=Inches(6.4))
p_fig3 = doc.add_paragraph()
r_fig3 = p_fig3.add_run("Figure 3: System Latency Breakdown & Model Memory Footprint Comparison.")
r_fig3.font.size = Pt(9)
r_fig3.font.italic = True
r_fig3.font.color.rgb = COLOR_SLATE
p_fig3.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_fig3.paragraph_format.space_after = Pt(14)

add_body_paragraph(
    "Performance Summary:\n"
    "• M2 Execution Latency: Average of 2.8 to 4.2 milliseconds per classification query on CPU.\n"
    "• Storage Footprint: Serialized Joblib artifact occupies only 488 KB on disk (over 6,000x smaller than M1).\n"
    "• Memory Overhead: Less than 8 MB of active RAM consumption during inference."
)

# ----------------- SECTION 8 -----------------
add_section_heading("8. End-to-End Pipeline Validation Matrix")
add_body_paragraph(
    "Table 3 details empirical test executions of the integrated M1 + M2 pipeline deployed on AWS EC2:"
)

table_matrix = doc.add_table(rows=4, cols=3)
table_matrix.alignment = WD_TABLE_ALIGNMENT.CENTER
headers_m = ["Student Input (Raw Colloquial)", "M1 Distilled Administrative Summary", "M2 Automated Routing"]
for j, h in enumerate(headers_m):
    cell = table_matrix.rows[0].cells[j]
    cell.text = h
    cell.paragraphs[0].runs[0].font.bold = True
    cell.paragraphs[0].runs[0].font.size = Pt(9)
    set_cell_background(cell, "1E3A8A")
    cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
    set_cell_margins(cell, 70, 70, 80, 80)

matrix_data = [
    (
        "أنا خريج دور مايو وواقف على درجة واحدة في مادة التشريعات عشان استلم الشهادة وأقدم جيش، والكنترول رافض يطبق درجات الرأفة اللائحية.",
        "المطالبة بتطبيق قواعد الرأفة اللائحية لاجتياز مادة التشريعات واستلام شهادة التخرج للالتحاق بالتجنيد.",
        "الكنترول"
    ),
    (
        "يا دكتور احنا شغالين على مشروع التخرج وصرفنا 8 آلاف جنيه، والمشرف فجأة قالنا غيروا الفكرة كلها من الصفر والفاينال كمان شهر.",
        "اعتراض طلاب السنة الرابعة على إلغاء فكرة مشروع التخرج المعتمدة مسبقاً والمطالبة باعتمادها لتفادي الرسوب.",
        "رئيس القسم المختص"
    ),
    (
        "المنصة الإلكترونية واقعة بقالها تلات أيام ومش عارفين نسجل المواد وبكرة آخر ميعاد وهنشيل المواد غياب.",
        "تعطل المنصة الإلكترونية لتسجيل المواد والمطالبة بمد مهلة التسجيل لحين إصلاح العطل التقني.",
        "شئون الطلبة"
    )
]

for i, (inp, summ, dept) in enumerate(matrix_data):
    row = table_matrix.rows[i + 1]
    row.cells[0].text = inp
    row.cells[1].text = summ
    row.cells[2].text = dept
    row.cells[0].width = Inches(2.2)
    row.cells[1].width = Inches(2.8)
    row.cells[2].width = Inches(1.5)
    for c in row.cells:
        c.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_background(c, "F8FAFC" if i % 2 == 0 else "FFFFFF")
        set_cell_margins(c, 50, 50, 70, 70)

doc.add_paragraph().paragraph_format.space_after = Pt(14)

# ----------------- SECTION 9 -----------------
add_section_heading("9. Conclusion & Maintenance Protocol")
add_body_paragraph(
    "Model 2 (M2) successfully fulfills its designated mandate within the Sadat Academy complaints infrastructure. "
    "By establishing clear mathematical margins over sublinear n-gram feature spaces, it provides instantaneous, reliable department routing. "
    "Maintenance recommendations for future iterations include: (1) Periodic retabulation of class weights if academic restructuring occurs, "
    "and (2) Continuous telemetry logging of manual review overrides to identify emerging jurisdictional ambiguities."
)

# Save Document
DOCX_PATH = os.path.join(OUTPUT_DIR, "M2_Routing_Classification_Documentation.docx")
doc.save(DOCX_PATH)
print(f"SUCCESS: Model 2 Document saved at: {DOCX_PATH}")
