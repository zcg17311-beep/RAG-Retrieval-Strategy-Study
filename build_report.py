"""Generate a personalized PDF in the project root without modifying tracked sources."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

def build(student,name,repo):
    if not re.fullmatch(r"[0-9A-Za-z]+",student):
        raise ValueError("请使用字母或数字学号")
    if not re.fullmatch(r"[\u3400-\u9fffA-Za-z· -]+",name):
        raise ValueError("请检查姓名")
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?",repo):
        raise ValueError("请输入完整的 GitHub 仓库链接")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for f in Path("report").glob("*.tex"):
            shutil.copy(f,root)
        (root/"identity.tex").write_text(
            "\\newcommand{\\studentname}{"+name+"}\n"+
            "\\newcommand{\\studentid}{"+student+"}\n"+
            "\\newcommand{\\repository}{\\url{"+repo+"}}\n",encoding="utf8")
        for _ in range(2):
            subprocess.run(["xelatex","-no-shell-escape","-halt-on-error",
                            "-interaction=nonstopmode","main.tex"],cwd=root,check=True)
        log=(root/"main.log").read_text(encoding="utf8",errors="ignore")
        if "(5 pages" not in log or "Overfull" in log or "Missing character" in log:
            raise RuntimeError("请检查姓名、仓库链接长度和字体配置")
        target=Path(student+"-"+name+".pdf")
        shutil.copy(root/"main.pdf",target)
        print(target)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("student")
    parser.add_argument("name")
    parser.add_argument("repo")
    args=parser.parse_args()
    build(args.student,args.name,args.repo)
