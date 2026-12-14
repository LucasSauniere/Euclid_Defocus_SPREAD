"""Run the packaged gaia stage as a standalone script."""

from euclid_defocus._stages.gaia import main, process_single_file

__all__ = ["main", "process_single_file"]

if __name__ == "__main__":
    main()
