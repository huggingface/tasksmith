"""Keep a verified copy of a learner's collected submission."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tasksmith.models import SolutionArtifact


def retain_submission(
    source: Path, store: Path, *, expected_sha256: str | None = None
) -> SolutionArtifact:
    """Copy the collected file before closing its trial and return its verified location."""
    store.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store) as staging:
        staged = Path(staging) / "submission"
        shutil.copyfile(source, staged)
        with staged.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Submission differs from the verified digest")
        suffix = ".tar.gz" if source.name.endswith(".tar.gz") else source.suffix
        destination = store / (digest + suffix)
        if destination.is_symlink():
            raise ValueError("A retained submission must be a regular file in the store")
        if not destination.exists():
            staged.replace(destination)
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Retained submission failed digest verification")
    return SolutionArtifact(ref=str(destination), sha256=digest)
