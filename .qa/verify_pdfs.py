from pathlib import Path
from pypdf import PdfReader
root=Path("track_b")
report=PdfReader(root/"Track_B_IEEE_Report.pdf")
code=PdfReader(root/"Track_B_Notebook_Code.pdf")
assert len(report.pages)==4
assert len(code.pages)>=8
text="\n".join(page.extract_text() for page in report.pages)
for token in ("M11517016","M11517022","toothbrush","Augmentation and Error Analysis",
              "FN1","FN2","FN3","FP1","FP2","FP3","References","Codex"):
    assert token in text, token
assert "pending" not in text.lower()
assert "wood" not in text.lower()
code_text="\n".join(page.extract_text() for page in code.pages)
for token in ("def coreset", "def run_experiment", "def tune", "RUN_SUPERVISED"):
    assert token in code_text, token
print(f"Verified {len(report.pages)} report pages, {len(code.pages)} code pages, author IDs, and report evidence.")
