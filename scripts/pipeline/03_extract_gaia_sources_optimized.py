"""Run the packaged master stage as a standalone script."""

from euclid_defocus._stages.master import main, process_single_detector

__all__ = ["main", "process_single_detector"]

if __name__ == "__main__":
    main()
