# Log Parser Project

Parse log files and extract statistics to CSV format.

## Structure

- `log_parser.py` - Main parser with line-by-line processing
- `requirements.txt` - Python dependencies
- `output/` - Generated CSV files (created automatically)

## Usage

1. Implement the `parse_line()` method in `LogParser` class
2. Configure log file paths in `main()`
3. Run: `python log_parser.py`

## Key Functions

- `parse_line(line)` - Parse single log line (TODO: implement)
- `process_file(filepath)` - Read file line by line
- `process_multiple_files(filepaths)` - Process multiple logs
- `write_to_csv(data, filename)` - Export to CSV
- `generate_statistics(data)` - Calculate stats (TODO: implement)
