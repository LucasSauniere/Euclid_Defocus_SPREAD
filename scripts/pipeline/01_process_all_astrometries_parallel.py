"""Run the packaged astrometry stage as a standalone script."""

from euclid_defocus._stages.astrometry import main, process_single_image

__all__ = ["main", "process_single_image"]

if __name__ == "__main__":
    main()
