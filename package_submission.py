"""Build the report PDF, Overleaf sources and complete reproducibility archive."""

import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "CSCI467_Final_Deliverables"
REPORT_NAME = "CSCI467_Final_Report_Advay_Iyer_Rishi_Jain"
CODE_NAME = "CSCI467_Code_Data_Results_Advay_Iyer_Rishi_Jain"
REPOSITORY_URL = "https://github.com/advayiyer7/csci467-url-phishing-final"


def submission_files():
    excluded = {"__pycache__", ".DS_Store", ".venv", ".git", "qa"}
    temporary_suffixes = {".pyc", ".aux", ".blg", ".log", ".xdv"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or set(path.relative_to(ROOT).parts) & excluded:
            continue
        if path.suffix in temporary_suffixes:
            continue
        if path.name in {
            "parity_cpu.npy",
            "parity_mps.npy",
            "submission_manifest.json",
        }:
            continue
        yield path


def main():
    DEST.mkdir(exist_ok=True)
    pdf = DEST / f"{REPORT_NAME}.pdf"
    shutil.copy2(ROOT / "report/main.pdf", pdf)
    files = list(submission_files())
    validation = json.loads((ROOT / "report/validation.json").read_text())
    manifest = {
        "files": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
        "report_body_pages": validation["body_pages"],
        "report_total_pages": validation["total_pages"],
        "cloud_link_status": "public GitHub repository",
        "repository_url": REPOSITORY_URL,
    }
    manifest_path = ROOT / "submission_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    files.append(manifest_path)

    code_zip = DEST / f"{CODE_NAME}.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("phishing_final") / path.relative_to(ROOT))

    latex_zip = DEST / f"{REPORT_NAME}_LaTeX.zip"
    with zipfile.ZipFile(latex_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if not path.is_relative_to(ROOT / "report"):
                continue
            if (
                path.suffix in {".tex", ".bib", ".bst", ".sty", ".pdf"}
                and path.name != "main.pdf"
            ):
                archive.write(path, path.relative_to(ROOT / "report"))

    with zipfile.ZipFile(
        DEST / "Final_Report_PDF.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.write(pdf, pdf.name)

    # Keep earlier download links pointing to the latest version.
    aliases = {
        "CSCI467_Final_Report.pdf": pdf,
        "Final_Report_Download.pdf": pdf,
        "CSCI467_Final_Overleaf_Source.zip": latex_zip,
        "CSCI467_Final_Code_Data_Results.zip": code_zip,
    }
    for name, source in aliases.items():
        shutil.copy2(source, DEST / name)
    (DEST / "README.txt").write_text(
        "CSCI 467 final project — Advay Iyer and Rishi Jain\n\n"
        f"{pdf.name}: formatted final report with references and AI disclosure.\n"
        f"{latex_zip.name}: editable LaTeX; compile main.tex in Overleaf.\n"
        f"{code_zip.name}: code, data, models, results and reproduction commands.\n\n"
        f"Public repository: {REPOSITORY_URL}\n"
    )
    for path in [pdf, latex_zip, code_zip]:
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
