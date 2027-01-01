"""Build the isolated Pages artifact from the tracked checkpoints and validation inputs."""

from pathlib import Path
from latentlens.dashboard import export


def build():
    root = Path("build/site")
    page = root / "index.html"
    if root.exists() and any(item != page for item in root.iterdir()):
        raise ValueError("Unexpected files in build/site. Use an empty output folder.")
    export(Path("reference/models"), Path("reference/digits.npz"), page, tsne=True)
    print(f"{page} ({page.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
