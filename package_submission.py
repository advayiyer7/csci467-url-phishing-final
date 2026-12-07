"""Build portable source and full-study archives, excluding local caches/QA."""
from pathlib import Path
import json,hashlib,shutil,zipfile
ROOT=Path(__file__).resolve().parent;DEST=ROOT.parent/'CSCI467_Final_Deliverables'
def main():
 DEST.mkdir(exist_ok=True)
 shutil.copy2(ROOT/'report/main.pdf',DEST/'CSCI467_Final_Report.pdf')
 excluded={'__pycache__','.DS_Store','.venv','.git','qa'}
 files=[p for p in ROOT.rglob('*') if p.is_file() and not (set(p.relative_to(ROOT).parts)&excluded) and p.suffix not in ['.pyc','.aux','.blg','.log','.xdv'] and p.name not in ['parity_cpu.npy','parity_mps.npy','submission_manifest.json']]
 manifest={'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},'report_body_pages':6,'report_total_pages':7,'cloud_link_status':'private GitHub repository','repository_url':'https://github.com/advayiyer7/csci467-url-phishing-final'}
 (ROOT/'submission_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(ROOT/'submission_manifest.json')
 with zipfile.ZipFile(DEST/'CSCI467_Final_Code_Data_Results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in files:z.write(p,Path('phishing_final')/p.relative_to(ROOT))
 with zipfile.ZipFile(DEST/'CSCI467_Final_Overleaf_Source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  for p in (ROOT/'report').rglob('*'):
   if p.is_file() and not (set(p.relative_to(ROOT/'report').parts)&excluded) and p.suffix in ['.tex','.bib','.bst','.sty','.pdf'] and p.name!='main.pdf':z.write(p,p.relative_to(ROOT/'report'))
 (DEST/'README.txt').write_text('CSCI467 final project — Advay Iyer and Rishi Jain\n\nCSCI467_Final_Report.pdf: six report pages plus references and AI disclosure.\nCSCI467_Final_Overleaf_Source.zip: editable LaTeX; upload to Overleaf and compile main.tex.\nCSCI467_Final_Code_Data_Results.zip: code, prepared data, checkpoints, scores, verification, and commands.\n\nCode/data repository: https://github.com/advayiyer7/csci467-url-phishing-final . The report includes this link. The repository is private; grant course staff access before submission.\n')
 for p in DEST.iterdir():print(p.name,p.stat().st_size)
if __name__=='__main__':main()
