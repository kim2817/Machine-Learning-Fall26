"""Copy the models saved by the notebooks into artifacts/pretrained/, the folder the app loads them from.

    python main.py collect-pretrained

The originals in Classifier/, Regression/ and Clustering/ are only read, never changed. Models trained with
main.py (or the app's Train page) go to artifacts/trained/ instead, so the two never overwrite each other.
"""
import shutil

from src.config import ROOT

PRETRAINED = ROOT / "artifacts" / "pretrained"

# (source folder pattern, destination under artifacts/pretrained, file patterns)
SOURCES = [
    ("Classifier/Model/*", "classification/{name}", ["*.joblib"]),
    ("Regression/*", "regression/{name}", ["*.joblib"]),
    ("Clustering/*/model", "clustering/{parent}", ["*.joblib", "*.npy"]),
]
EXTRA_FILES = [("Classifier/Results/MLP/feature_schema.json", "classification/feature_schema.json")]


def collect(verbose=True):
    """Copy every notebook artifact into artifacts/pretrained/. Returns the number of files copied."""
    copied = 0
    for pattern, dest, file_patterns in SOURCES:
        for folder in sorted(ROOT.glob(pattern)):
            if not folder.is_dir():
                continue
            target = PRETRAINED / dest.format(name=folder.name, parent=folder.parent.name)
            for file_pattern in file_patterns:
                for src in sorted(folder.glob(file_pattern)):
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target / src.name)   # copy2 keeps the original modification time
                    copied += 1
                    if verbose:
                        print(f"{src.relative_to(ROOT).as_posix():60s} -> {(target / src.name).relative_to(ROOT).as_posix()}")
    for src, dest in EXTRA_FILES:
        if (ROOT / src).exists():
            (PRETRAINED / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / src, PRETRAINED / dest)
            copied += 1
    if verbose:
        print(f"Copied {copied} files into {PRETRAINED.relative_to(ROOT).as_posix()}/")
    return copied
