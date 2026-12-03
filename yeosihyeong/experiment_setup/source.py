"""Import the author's exact source tree, independently of the evaluation copy."""
from contextlib import contextmanager
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


REVISION = "37de05a6b4ed01c90ee38b9c254a162927ca2ac2"


@contextmanager
def author_source(checkout):
    """One isolated evaluation process per invocation. No network or checkout writes."""
    if "effgen" in sys.modules:
        raise RuntimeError("Start the evaluation in a fresh process to load the pinned effGen.")
    archive = subprocess.check_output([
        "git", "-C", str(Path(checkout).resolve()), "archive", REVISION,
        "effgen", "configs", "tests/benchmarks/agentloop", "LICENSE",
    ])
    with tempfile.TemporaryDirectory(prefix="effgen-author-") as folder:
        root = Path(folder)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(root, filter="data")
        sys.path.insert(0, folder)
        try:
            import effgen
            if Path(effgen.__file__).resolve().parent != root / "effgen":
                raise RuntimeError(f"Unexpected effGen import: {effgen.__file__}")
            yield root
        finally:
            sys.path.remove(folder)
