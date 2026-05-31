"""
Compatibility wrapper for the algae-ratio inference workflow.

This entrypoint keeps a DEIMv2 inference script alongside the existing
`torch_inf_optim1_area1.py`, but routes execution to the union-mask ratio
implementation in `torch_inf_algae_ratio2.py`.

Behavior:
- Draw detection boxes with class + confidence
- Compute the union of segmented algae masks inside all boxes
- Display only the algae percentage relative to the whole frame

Compatibility:
- Legacy area/GSD arguments from the old area script are accepted and ignored:
  `--convert_to_m2`, `--altitude`, `--sensor_width`, `--focal_length`
"""

import runpy
import sys
from pathlib import Path


IGNORED_SWITCHES = {
    "--convert_to_m2",
}

IGNORED_OPTIONS_WITH_VALUES = {
    "--altitude",
    "--sensor_width",
    "--focal_length",
}


def normalize_argv(argv):
    """
    Remove legacy area/GSD arguments so the ratio script can be used as a
    drop-in replacement for older commands.
    """
    normalized = [argv[0]]
    ignored = []

    i = 1
    while i < len(argv):
        arg = argv[i]

        if arg in IGNORED_SWITCHES:
            ignored.append(arg)
            i += 1
            continue

        if arg in IGNORED_OPTIONS_WITH_VALUES:
            ignored.append(arg)
            if i + 1 < len(argv):
                ignored.append(argv[i + 1])
                i += 2
            else:
                i += 1
            continue

        normalized.append(arg)
        i += 1

    return normalized, ignored


def main():
    target = Path(__file__).with_name("torch_inf_algae_ratio2.py")
    normalized_argv, ignored = normalize_argv(sys.argv)

    if ignored:
        print(
            "Compatibility note: legacy area/GSD arguments were ignored "
            "because this script outputs frame percentage only."
        )
        print("Ignored args:", " ".join(ignored))

    original_argv = sys.argv
    try:
        sys.argv = normalized_argv
        runpy.run_path(str(target), run_name="__main__")
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
