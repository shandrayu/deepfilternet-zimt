import json
import os
import sys
from pathlib import Path
from typing import Set

audio_ml_home = os.getenv("audio_ml_home")
audio_ml = os.path.join(audio_ml_home, "audio_ml")
sys.path.append(audio_ml)

import library.utilities.hdf5_utilities as hdf5_utilities


def log_file_issues(issue_type: str, files: Set[str]) -> None:
    """
    Logs file mismatches between the directory and the configuration.

    Args:
        issue_type (str): Description of the type of issue (e.g., 'Missing files', 'Extra files').
        files (Set[str]): Set of mismatched files to log.

    Raises:
        FileNotFoundError: if there are mismatched files.
    """
    if files:
        print(f"{issue_type}:")
        for hdf5_file in sorted(files):  # Sorting for readability
            print(f"\n\n\t  - {hdf5_file}")
        raise FileNotFoundError(f"{issue_type}: {', '.join(sorted(files))}")


def check_hdf5_in_config_file(data_dir: str, config_file_path: str) -> None:
    """
    Compares HDF5 files present in a given directory with those listed in a configuration file.

    Args:
        data_dir (str): Path to the directory containing HDF5 files.
        config_file_path (str): Path to the JSON configuration file.

    Returns:
        None: Prints the comparison results (missing and extra files).

    Raises:
        FileNotFoundError: If the directory or configuration file does not exist.
        json.JSONDecodeError: If the configuration file is not a valid JSON.

    Example:
        >>> check_hdf5_in_config_file("path/to/data", "path/to/config.json")
        Results of the Check:
        Total HDF5 files in directory: 5
        Total HDF5 files in config: 4

        Missing files (present in config but not in directory):
          - file4.hdf5

        Extra files (present in directory but not in config):
          - file5.hdf5
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")
    if not os.path.isfile(config_file_path):
        raise FileNotFoundError(f"Configuration file '{config_file_path}' does not exist.")

    all_hdf5_files: Set[str] = {f for f in os.listdir(data_dir) if f.endswith(".hdf5")}

    with open(config_file_path, "r") as f:
        config = json.load(f)

    config_hdf5_files: Set[str] = {
        file_entry[0] for dataset_type, entries in config.items() for file_entry in entries
    }

    missing_files: Set[str] = config_hdf5_files - all_hdf5_files
    extra_files: Set[str] = all_hdf5_files - config_hdf5_files

    print("\nResults of the dataset.cfg check:")
    print(config_file_path)
    print(f"\n\tTotal HDF5 files in directory: {len(all_hdf5_files)}")
    print(f"\tTotal HDF5 files in config: {len(config_hdf5_files)}\n")

    log_file_issues("Missing files (present in config but not in directory)", missing_files)
    log_file_issues("Extra files (present in directory but not in config)", extra_files)


def validate_hdf5_directory(directory_path: Path) -> None:
    """
    Iterates over a directory of HDF5 files, validates each file using `validate_first_group_name`,
    and raises an exception if any validation failures occur.

    Args:
        directory_path (Path): Path to the directory containing HDF5 files.

    Returns:
        None: Proceeds silently if all files are validated successfully. Raises an exception if any
              file has a validation failure.

    Exceptions:
        ValueError: Raised if any HDF5 file fails validation.
    """
    directory_path = Path(directory_path)
    if not directory_path.exists():
        raise FileNotFoundError(f"Directory {directory_path} does not exist.")

    errors = []

    for file_path in directory_path.glob("**/*.hdf5"):  # Include subdirectories
        validation_result = hdf5_utilities.validate_first_group_name(file_path)
        if validation_result and "Validation Failed" in validation_result:
            errors.append(f"{file_path}: {validation_result}")

    if errors:
        error_message = "\n".join(errors)
        raise ValueError(f"Validation failed for the following HDF5 files:\n{error_message}")
    print("All HDF5 files passed validation.")
