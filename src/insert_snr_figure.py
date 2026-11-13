"""
insert_snr_figure.py
Inserts figure3_snr_noise_filter.png into the Word manuscript
in Section 4.4 (SNR Noise Filter), after the descriptive text.
"""
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
import os

DOCX     = r"C:\Users\lenovo\Downloads\PhD_Malware _Research\manuscript_submission_ready.docx"
DOCX_OUT = r"C:\Users\lenovo\Downloads\PhD_Malware _Research\manuscript_final_with_snr.docx"
FIG3 = r"C:\Users\lenovo\Downloads\PhD_Malware _Research\figures\figure3_snr_noise_filter.png"

doc = Document(DOCX)

# Find paragraph containing Section 4.4 SNR text to insert after
target = "SNR_j = 0.6"
insert_after = None
for i, p in enumerate(doc.paragraphs):
    if target in p.text or "element-wise multiplication" in p.text:
        insert_after = i
        break

if insert_after is None:
    # Fallback: find 4.4 heading
    for i, p in enumerate(doc.paragraphs):
        if "4.4" in p.text and "SNR" in p.text:
            insert_after = i + 2
            break

if insert_after is None:
    # Last fallback: append before references
    for i, p in enumerate(doc.paragraphs):
        if "References" in p.text and len(p.text) < 20:
            insert_after = i - 1
            break

print(f"[+] Inserting after paragraph {insert_after}: '{doc.paragraphs[insert_after].text[:60]}...'")

# Insert image paragraph after target
target_para = doc.paragraphs[insert_after]
from docx.oxml import OxmlElement

# Create image paragraph
img_para_elem = OxmlElement('w:p')
target_para._element.addnext(img_para_elem)

# Find newly added paragraph
img_para = None
for p in doc.paragraphs:
    if p._element is img_para_elem:
        img_para = p
        break

if img_para:
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_para.paragraph_format.space_before = Pt(10)
    img_para.paragraph_format.space_after  = Pt(4)
    run = img_para.add_run()
    run.add_picture(FIG3, width=Inches(6.2))

# Insert caption paragraph after image
cap_para_elem = OxmlElement('w:p')
img_para_elem.addnext(cap_para_elem)

cap_para = None
for p in doc.paragraphs:
    if p._element is cap_para_elem:
        cap_para = p
        break

if cap_para:
    cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_para.paragraph_format.space_before = Pt(2)
    cap_para.paragraph_format.space_after  = Pt(10)
    r = cap_para.add_run(
        "Figure 3. SNR Noise-Aware Feature Saliency Filter visualisation on UNSW-NB15 (175,341 samples). "
        "(A) Per-feature SNR attention weights: 10 high-signal features (w ≥ 0.80, green), "
        "26 medium-signal (orange), 6 attenuated (w < 0.20, red). Mean weight = 0.6044. "
        "(B) Normalised Mutual Information and (C) ANOVA F-statistic — inputs to the composite SNR metric. "
        "(D) Top-20 high-signal features show minimal standard deviation change after filtering (signal preserved). "
        "(E) Bottom-6 attenuated features show significant variance reduction, "
        "preventing the diffusion model from learning spurious noise correlations."
    )
    r.italic = True
    r.font.size = Pt(10)
    r.font.name = "Times New Roman"

doc.save(DOCX_OUT)
sz = os.path.getsize(DOCX_OUT)
print(f"[SUCCESS] Figure 3 inserted into manuscript.")
print(f"[INFO] New file: manuscript_final_with_snr.docx")
print(f"[INFO] File size: {sz:,} bytes  ({sz/1024:.1f} KB)")
