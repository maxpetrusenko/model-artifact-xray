"""Zero-execution static inspector for ML model artifacts."""

from artifact_xray.archive_audit import ArchiveAuditReport, ArchiveFinding, check_archive
from artifact_xray.pickle_audit import (
    PickleAuditReport,
    PickleFinding,
    PickleGlobalRef,
    scan_pickle,
)
from artifact_xray.safetensors import (
    MAX_HEADER_BYTES,
    HeaderTooLargeError,
    InvalidSafetensorsError,
    ManifestDiff,
    OffsetShift,
    RemoteFetchError,
    SafetensorsError,
    SafetensorsManifest,
    TensorDelta,
    TensorMeta,
    ValidationIssue,
    diff_manifests,
    inspect_safetensors,
)

__version__ = "0.1.0"

__all__ = [
    "ArchiveAuditReport",
    "ArchiveFinding",
    "HeaderTooLargeError",
    "InvalidSafetensorsError",
    "MAX_HEADER_BYTES",
    "ManifestDiff",
    "OffsetShift",
    "PickleAuditReport",
    "PickleFinding",
    "PickleGlobalRef",
    "RemoteFetchError",
    "SafetensorsError",
    "SafetensorsManifest",
    "TensorDelta",
    "TensorMeta",
    "ValidationIssue",
    "__version__",
    "check_archive",
    "diff_manifests",
    "inspect_safetensors",
    "scan_pickle",
]
