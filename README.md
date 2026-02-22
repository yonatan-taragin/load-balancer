# VRA Analysis and Load Balancer Project

This repository contains tools for analyzing VRA (Virtual Replication Appliance) logs and training neural networks on the extracted statistics for load balancing and performance optimization.

## Project Overview

The project consists of two complementary sub-projects that form a complete pipeline for analyzing VRA performance data and building predictive models:

1. **vra_logs**: Extract and analyze statistics from VRA log files
2. **loadbalance**: Train neural networks on VRA statistics and other data sources

## Sub-Projects

### vra_logs/

A log parsing utility that processes VRA log files and extracts performance statistics to CSV format.

**Key Features:**
- Line-by-line log file processing
- Extraction of CPU usage, memory pool, network bytes, and MMI statistics
- Support for processing multiple log files
- Automated CSV generation with run summaries
- Statistics organized by IP address

**Quick Start:**
```bash
cd vra_logs
python log_parser.py
```

See [vra_logs/README.md](vra_logs/README.md) for detailed usage.

### loadbalance/

A neural network training framework built with TensorFlow/Keras for analyzing VRA statistics and building predictive models for load balancing decisions.

**Key Features:**
- Configurable feedforward neural networks
- Multi-file CSV data loading and preprocessing
- Automatic train/validation/test splitting
- Early stopping and learning rate optimization
- Training visualization and model persistence
- Support for both regression and classification tasks

**Quick Start:**
```bash
cd loadbalance
source .venv/bin/activate
uv run python main.py
```

See [loadbalance/README.md](loadbalance/README.md) for detailed configuration and usage.

## Workflow

A typical workflow for using this project:

1. **Extract VRA Statistics**: Use `vra_logs/` to parse VRA log files and generate CSV files with performance metrics
2. **Prepare Training Data**: Combine extracted statistics with other relevant data sources
3. **Train Models**: Use `loadbalance/` to train neural networks on the prepared data
4. **Deploy**: Use trained models to make load balancing decisions in production

## Data Files

Raw data files (logs, CSVs, model files) are excluded from version control via `.gitignore`. This includes:
- `*.log`, `*.csv`, `*.txt`, `*.json`, `*.gz` files
- `vra_logs/output/` directory
- Model checkpoints and training artifacts

## Requirements

- Python 3.8+
- Dependencies listed in each sub-project

## License

Internal Zerto development project.
