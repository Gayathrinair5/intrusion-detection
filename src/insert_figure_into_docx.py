"""
insert_figure_into_docx.py
Inserts figure1_system_architecture.png into the Word manuscript
at the correct position (after Section 4.0 architecture overview table).
"""

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

DOCX_PATH = r"C:\Users\lenovo\Downloads\PhD_Malware _Research\manuscript_submission_ready.docx"
FIG_PATH  = r"C:\Users\lenovo\Downloads\PhD_Malware _Research\figures\figure1_system_architecture.png"

doc = Document(DOCX_PATH)

# Find the paragraph containing "Figure 1." caption after the architecture table
target_text = "Figure 1. End-to-end architecture of the proposed TabDDPM-NIDS framework"
insert_after_idx = None

for i, para in enumerate(doc.paragraphs):
    if target_text in para.text:
        insert_after_idx = i
        break

if insert_after_idx is None:
    print("[!] Caption paragraph not found — appending figure at end of Methods section.")
    # Fallback: find Methods section
    for i, para in enumerate(doc.paragraphs):
        if "4.0 System Architecture" in para.text:
            insert_after_idx = i + 2
            break

if insert_after_idx is not None:
    # We need to insert BEFORE the caption paragraph (so image appears above caption)
    # Insert a new paragraph with the image before the caption
    caption_para = doc.paragraphs[insert_after_idx]

    # Add image paragraph by inserting before the caption
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    import copy

    # Create a new paragraph element for the image
    new_para_elem = OxmlElement('w:p')

    # Insert before the caption paragraph
    caption_para._element.addprevious(new_para_elem)

    # Now get a reference to the newly inserted paragraph
    new_para = None
    for i, p in enumerate(doc.paragraphs):
        if p._element is new_para_elem:
            new_para = p
            break

    if new_para:
        new_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = new_para.add_run()
        run.add_picture(FIG_PATH, width=Inches(6.0))
        new_para.paragraph_format.space_before = Pt(12)
        new_para.paragraph_format.space_after  = Pt(6)
        print(f"[SUCCESS] Figure inserted before caption at paragraph {insert_after_idx}")
    else:
        print("[!] Could not insert inline — figure will be appended at end.")
        doc.add_picture(FIG_PATH, width=Inches(6.0))
else:
    print("[!] No target found — appending figure at end of document.")
    doc.add_picture(FIG_PATH, width=Inches(6.0))

doc.save(DOCX_PATH)
import os
print(f"[SUCCESS] Updated Word document saved.")
print(f"[INFO] File size: {os.path.getsize(DOCX_PATH):,} bytes")

