"""Native acquisition support metadata for offline MRI proxy preparation."""

import xml.etree.ElementTree as ET

import h5py


def acquired_column_bounds(handle: h5py.File) -> tuple[int, int] | None:
    """Read inclusive/exclusive acquisition bounds, excluding encoded padding.

    Follows fastMRI's metadata convention, including a nonzero minimum when
    present. Missing headers use the estimator's exact-zero boundary fallback;
    malformed existing headers fail explicitly instead of silently using zeros.
    """
    if "ismrmrd_header" not in handle:
        return None
    try:
        root = ET.fromstring(handle["ismrmrd_header"][()])
        encoding = root.find("{*}encoding")
        if encoding is None:
            raise ValueError("missing encoding")
        width = int(encoding.findtext("{*}encodedSpace/{*}matrixSize/{*}y"))
        limits = encoding.find("{*}encodingLimits/{*}kspace_encoding_step_1")
        if limits is None:
            raise ValueError("missing phase-encoding limits")
        minimum = int(limits.findtext("{*}minimum", "0"))
        maximum = int(limits.findtext("{*}maximum"))
        center = int(limits.findtext("{*}center"))
        if width != handle["kspace"].shape[-1]:
            raise ValueError("encoded width differs from stored k-space width")
        offset = width // 2 - center
        left, right = offset + minimum, offset + maximum + 1
        if not 0 <= left < right <= width:
            raise ValueError(f"invalid acquisition bounds {(left, right)}")
        return left, right
    except (ET.ParseError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid MRI acquisition metadata in {handle.filename}: {error}") from error
