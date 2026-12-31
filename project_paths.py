"""External configuration values for the project.

This module defines paths to important directories and files used throughout the project.
"""

import os


# Root dir for the project
base_dir = os.path.abspath(os.path.dirname(__file__))

# Config file path
conf_dir = os.path.join(base_dir, 'config')
conf_path = os.path.join(conf_dir, 'config.json') # FUTURE: conf_path = os.path.join(conf_dir, 'config.yaml')

# Data directory containing the files
data_dir = os.path.join(base_dir, 'data')

# FUTURE: Divide data into 2 subfolders: creative and lm, each containing dev and test files
creative_dev_path = os.path.join(data_dir, 'creative_dev.jsonl')
creative_test_path = os.path.join(data_dir, 'creative_test.jsonl')
lm_dev_path = os.path.join(data_dir, 'lm_dev.jsonl')
lm_test_path = os.path.join(data_dir, 'lm_test.jsonl')

# Logs and runs directories for outputs
log_dir = os.path.join(base_dir, 'logs') # FUTURE: Remove
run_dir = os.path.join(base_dir, 'runs') # FUTURE: Remove 

# Results directories for outputs
results_dir = os.path.join(base_dir, 'results')