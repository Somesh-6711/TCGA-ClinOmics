from pathlib import Path

PROJECT = "TCGA-ClinOmics"

DIRS = [
    "data/raw", "data/interim", "data/processed",
    "outputs/figures", "outputs/tables", "outputs/reports",
    "src/data", "src/preprocessing", "src/features", "src/models", "src/evaluation", "src/reports",
    "configs", "scripts", "notebooks"
]

FILES = {
    "README.md": f"# {PROJECT}\n\n",
    ".gitignore": "",
    "requirements.txt": "",
    "environment.yml": "",
    "scripts/install_r_packages.R": "",
    "configs/config.yaml": "",
    "src/__init__.py": "",
    "src/data/__init__.py": "",
    "src/preprocessing/__init__.py": "",
    "src/features/__init__.py": "",
    "src/models/__init__.py": "",
    "src/evaluation/__init__.py": "",
    "src/reports/__init__.py": "",
    "src/data/download_tcga_brca.R": "",
    "src/features/make_pathway_scores.R": "",
    "src/models/train_survival.py": "",
    "src/models/train_subtype.py": "",
    "src/reports/make_figures.py": "",
}

def write_if_missing(path: Path, content: str = ""):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

def main():
    root = Path(".")
    for d in DIRS:
        (root / d).mkdir(parents=True, exist_ok=True)

    for f, content in FILES.items():
        write_if_missing(root / f, content)

    print("[OK] Project structure created.")
    print("[NEXT] Fill: .gitignore, requirements.txt, environment.yml, and R install script.")

if __name__ == "__main__":
    main()
