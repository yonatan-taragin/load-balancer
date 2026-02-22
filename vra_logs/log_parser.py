#!/usr/bin/env python3
"""
Log Parser - Extract statistics from log files to CSV format
"""

import argparse
import csv
from datetime import datetime
import gzip
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Pattern


class LogParser:
    """Main log parser class for processing log files"""
    
    def __init__(self, output_dir: str = "output", run_name: str = None):
        self.output_dir = Path(output_dir)
        if run_name:
            self.output_dir = self.output_dir / run_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stats = {}
        self.patterns = self._initialize_patterns()
        self.previous_values = {}  # Track previous counter values per pattern
        # Cumulative counters across all files
        self.cumulative_files = 0
        self.cumulative_matched = 0
        self.cumulative_unmatched = 0
        self.cumulative_by_pattern = {}
    
    def _initialize_patterns(self) -> Dict[str, Dict[str, Any]]:
        """
        Initialize log patterns to match against.
        Each pattern has a regex and field names to extract.
        
        Returns:
            Dictionary of pattern definitions
        """
        return {
            'error': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+ERROR\s+\[(?P<component>[^\]]+)\]\s+(?P<message>.+)'),
                'fields': ['timestamp', 'level', 'component', 'message'],
                'counters': [],
                'outputfile': 'errors.csv'
            },
            'cpu_usage': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?CPU is (?P<cpu_usage>\d+)'),
                'fields': ['timestamp', 'cpu_usage'],
                'counters': [],
                'outputfile': 'cpu_usage.csv'
            },
            'memory_pool': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?Memory POOL:\s+m_usedMemoryGross=(?P<used_gross>\d+)\s+m_usedMemoryNet=(?P<used_net>\d+)\s+free=(?P<free>\d+)'),
                'fields': ['timestamp', 'used_gross', 'used_net', 'free'],
                'counters': [],
                'outputfile': 'memory_pool.csv'
            },
            'local_mmi': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?local:\s+limit=(?P<limit>\d+)\s+used=(?P<used>\d+)'),
                'fields': ['timestamp', 'limit', 'used'],
                'counters': [],
                'outputfile': 'local_mmi.csv'
            },
            'psrs_mmi': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?psrs:\s+limit=(?P<limit>\d+)\s+used=(?P<used>\d+)'),
                'fields': ['timestamp', 'limit', 'used'],
                'counters': [],
                'outputfile': 'psrs_mmi.csv'
            },
            'net_sent_bytes': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?\[Net sent bytes\]\s+totalCount=(?P<total_count>\d+).*?BW:\s+(?P<bandwidth>\d+)\s+units/sec'),
                'fields': ['timestamp', 'total_count', 'bandwidth'],
                'counters': ['total_count'],
                'outputfile': 'net_sent_bytes.csv'
            },
            'net_rcv_bytes': {
                'regex': re.compile(r'(?P<timestamp>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?\[Net recv bytes\]\s+totalCount=(?P<total_count>\d+).*?BW:\s+(?P<bandwidth>\d+)\s+units/sec'),
                'fields': ['timestamp', 'total_count', 'bandwidth'],
                'counters': ['total_count'],
                'outputfile': 'net_rcv_bytes.csv'
            }
        }
    
    def parse_line(self, line: str) -> Optional[Dict[str, Any]]:
        """
        Parse a single log line and extract relevant data.
        Tries to match against all defined patterns.
        
        Args:
            line: A single line from the log file
            
        Returns:
            Dictionary with parsed data or None if line should be skipped
        """
        # Try each pattern until one matches
        for pattern_name, pattern_def in self.patterns.items():
            match = pattern_def['regex'].search(line)
            if match:
                # Extract matched groups
                data = match.groupdict()
                # Add pattern name to the result
                data['pattern_name'] = pattern_name
                
                return data
        
        # No pattern matched
        return None
    
    def _calculate_deltas(self, result: Dict[str, Any], pattern_name: str) -> None:
        """
        Calculate delta values for counter fields.
        
        Args:
            result: The parsed result dictionary to add deltas to
            pattern_name: The name of the pattern being processed
        """
        pattern_def = self.patterns[pattern_name]
        for counter_field in pattern_def.get('counters', []):
            if counter_field in result:
                current_value = int(result[counter_field])
                
                # Get previous value for this pattern and counter
                prev_key = f"{pattern_name}_{counter_field}"
                if prev_key in self.previous_values:
                    delta = current_value - self.previous_values[prev_key]
                    result[f"{counter_field}_delta"] = delta
                else:
                    result[f"{counter_field}_delta"] = 0
                
                # Store current value for next iteration
                self.previous_values[prev_key] = current_value
    
    def process_file(self, filepath: str, pattern_filter: Optional[List[str]] = None, 
                     auto_write: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """
        Read log file line by line and parse each line.
        
        Args:
            filepath: Path to the log file
            pattern_filter: Optional list of pattern names to match against (matches all if None)
            auto_write: If True, automatically append data to output files after parsing
            
        Returns:
            Dictionary mapping pattern type to list of parsed data dictionaries
        """
        parsed_data = {}  # Dictionary of lists, keyed by pattern name
        unmatched_count = 0
        matched_counts = {}
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Log file not found: {filepath}")
        
        # Check if file is gzipped
        open_func = gzip.open if filepath.suffix == '.gz' else open
        mode = 'rt' if filepath.suffix == '.gz' else 'r'
        
        with open_func(filepath, mode, encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    result = self.parse_line(line)
                    
                    if result is not None:
                        # Check if we should filter by pattern
                        if pattern_filter is None or result['pattern_name'] in pattern_filter:
                            # Add to the appropriate list for this pattern
                            pattern_name = result['pattern_name']
                            
                            # Calculate deltas for counter fields (adds delta fields)
                            self._calculate_deltas(result, pattern_name)
                            
                            # Add metadata fields after deltas
                            # Strip file extensions (.txt, .gz, .txt.gz)
                            source_name = filepath.stem
                            if filepath.suffix == '.gz':
                                source_name = Path(source_name).stem
                            result['source_file'] = source_name
                            result['line_number'] = line_num
                            
                            if pattern_name not in parsed_data:
                                parsed_data[pattern_name] = []
                            parsed_data[pattern_name].append(result)
                            
                            # Track statistics
                            matched_counts[pattern_name] = matched_counts.get(pattern_name, 0) + 1
                    else:
                        unmatched_count += 1
                except Exception as e:
                    print(f"Error parsing line {line_num} in {filepath}: {e}")
        
        # Update statistics
        file_matched = sum(matched_counts.values())
        self.cumulative_files += 1
        self.cumulative_matched += file_matched
        self.cumulative_unmatched += unmatched_count
        
        # Update cumulative by pattern
        for pattern_name, count in matched_counts.items():
            self.cumulative_by_pattern[pattern_name] = self.cumulative_by_pattern.get(pattern_name, 0) + count
        
        self.stats[str(filepath)] = {
            'total_lines': line_num if 'line_num' in locals() else 0,
            'matched': file_matched,
            'unmatched': unmatched_count,
            'by_pattern': matched_counts
        }
        
        print(f"Processed {filepath.name}: {file_matched} matched, {unmatched_count} unmatched | Cumulative: {self.cumulative_files} files, {self.cumulative_matched} matched, {self.cumulative_unmatched} unmatched")
        
        # Auto-write to output files if requested
        if auto_write:
            self._append_to_output_files(parsed_data)
        
        return parsed_data
    
    def _append_to_output_files(self, parsed_data: Dict[str, List[Dict[str, Any]]]):
        """
        Append parsed data to their designated output files.
        
        Args:
            parsed_data: Dictionary mapping pattern type to list of parsed data
        """
        for pattern_name, data in parsed_data.items():
            if not data:
                continue
            
            # Get the output filename for this pattern
            outputfile = self.patterns[pattern_name]['outputfile']
            
            output_path = self.output_dir / outputfile
            
            # Check if file exists to determine if we need to write header
            file_exists = output_path.exists()
            
            # Get fieldnames from the first record
            if data:
                fieldnames = [f for f in data[0].keys() if f != 'pattern_name']
                
                with open(output_path, 'a', newline='', encoding='utf-8') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
                    
                    # Write header only if file is new
                    if not file_exists:
                        writer.writeheader()
                    
                    writer.writerows(data)
                
                print(f"  Appended {len(data)} {pattern_name} records to {output_path}")
    
    def process_multiple_files(self, filepaths: List[str], auto_write: bool = False) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        Process multiple log files.
        
        Args:
            filepaths: List of log file paths
            auto_write: If True, automatically append data to output files after parsing each file
            
        Returns:
            Dictionary mapping filename to dict of pattern type to parsed data
        """
        results = {}
        for filepath in filepaths:
            print(f"Processing {filepath}...")
            results[filepath] = self.process_file(filepath, auto_write=auto_write)
        return results
    
    def write_to_csv(self, data: List[Dict[str, Any]], output_filename: str, fieldnames: List[str] = None):
        """
        Write parsed data to CSV file.
        
        Args:
            data: List of dictionaries to write
            output_filename: Name of the output CSV file
            fieldnames: List of field names for CSV header (auto-detected if None)
        """
        if not data:
            print(f"No data to write to {output_filename}")
            return
        
        output_path = self.output_dir / output_filename
        
        if fieldnames is None:
            fieldnames = list(data[0].keys())
        
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        
        print(f"Written {len(data)} records to {output_path}")
    
    def generate_statistics(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate statistics from parsed data.
        
        Args:
            data: List of parsed data dictionaries
            
        Returns:
            Dictionary containing statistics
        """
        # TODO: Implement statistics generation
        stats = {
            'total_records': len(data),
        }
        return stats


def get_matching_files(directory: str, pattern: str) -> List[Path]:
    """
    Get list of files matching a pattern in a directory.
    
    Args:
        directory: Path to directory to search
        pattern: Glob pattern to match files (e.g., '*.txt', '*.log.gz')
        
    Returns:
        Sorted list of Path objects matching the pattern
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        return []
    
    return sorted(dir_path.glob(pattern))


def process_directory(directory: str, pattern: str, run_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Process all files matching a pattern in a directory.
    
    Args:
        directory: Path to directory to process
        pattern: Glob pattern to match files (e.g., '*.txt', '*.log.gz')
        run_name: Optional run name to prepend to output subfolder
        
    Returns:
        Dictionary with processing statistics
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        print(f"Warning: {directory} is not a valid directory, skipping...")
        return {'directory': directory, 'status': 'skipped', 'reason': 'invalid directory'}
    
    # Create parser with subfolder named after the directory
    folder_name = dir_path.name
    subfolder_run_name = f"{run_name}/{folder_name}" if run_name else folder_name
    parser = LogParser(output_dir="output", run_name=subfolder_run_name)
    
    # Find files matching the pattern in this directory
    matched_files = get_matching_files(directory, pattern)
    
    if not matched_files:
        print(f"No files matching pattern '{pattern}' found in {directory}")
        return {'directory': directory, 'status': 'skipped', 'reason': 'no matching files', 'pattern': pattern}
    
    print(f"\n{'='*60}")
    print(f"Processing directory: {directory}")
    print(f"Pattern: {pattern}")
    print(f"Found {len(matched_files)} files")
    print(f"{'='*60}\n")
    
    # Process each file
    for log_file in matched_files:
        parser.process_file(str(log_file), auto_write=True)
    
    print(f"\n{'='*60}")
    print(f"Completed directory: {directory}")
    print(f"{'='*60}\n")
    
    # Return statistics
    return {
        'directory': directory,
        'folder_name': folder_name,
        'status': 'completed',
        'pattern': pattern,
        'files_processed': parser.cumulative_files,
        'total_matched': parser.cumulative_matched,
        'total_unmatched': parser.cumulative_unmatched,
        'by_pattern': dict(parser.cumulative_by_pattern)
    }


def write_summary_file(run_name: Optional[str], dir_stats: List[Dict[str, Any]], pattern: str) -> None:
    """
    Write a summary file with run statistics.
    
    Args:
        run_name: The run name (determines output directory)
        dir_stats: List of statistics dictionaries from each processed directory
        pattern: File pattern used for processing
    """
    # Determine output directory
    output_dir = Path("output")
    if run_name:
        output_dir = output_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary_path = output_dir / "run_summary.txt"
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("LOG PARSER RUN SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Run Name: {run_name or 'default'}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"File Pattern: {pattern}\n")
        f.write(f"Directories Processed: {len(dir_stats)}\n")
        f.write("\n" + "="*70 + "\n\n")
        
        # Calculate totals
        total_files = sum(s.get('files_processed', 0) for s in dir_stats if s.get('status') == 'completed')
        total_matched = sum(s.get('total_matched', 0) for s in dir_stats if s.get('status') == 'completed')
        total_unmatched = sum(s.get('total_unmatched', 0) for s in dir_stats if s.get('status') == 'completed')
        
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Total Files Processed: {total_files}\n")
        f.write(f"Total Lines Matched: {total_matched:,}\n")
        f.write(f"Total Lines Unmatched: {total_unmatched:,}\n")
        f.write("\n" + "="*70 + "\n\n")
        
        # Per-directory stats
        f.write("DIRECTORY STATISTICS\n")
        f.write("-" * 70 + "\n\n")
        
        for i, stats in enumerate(dir_stats, 1):
            f.write(f"{i}. Directory: {stats['directory']}\n")
            
            if stats.get('status') == 'skipped':
                f.write(f"   Status: SKIPPED - {stats.get('reason', 'unknown')}\n")
            else:
                f.write(f"   Folder Name: {stats.get('folder_name', 'N/A')}\n")
                f.write(f"   Files Processed: {stats.get('files_processed', 0)}\n")
                f.write(f"   Lines Matched: {stats.get('total_matched', 0):,}\n")
                f.write(f"   Lines Unmatched: {stats.get('total_unmatched', 0):,}\n")
                
                if stats.get('by_pattern'):
                    f.write(f"   Breakdown by Pattern:\n")
                    for pattern_name, count in stats['by_pattern'].items():
                        f.write(f"      - {pattern_name}: {count:,}\n")
            
            f.write("\n")
        
        f.write("="*70 + "\n")
    
    print(f"\nRun summary written to: {summary_path}")


def main():
    """Main entry point"""
    parser_args = argparse.ArgumentParser(description="Parse log files and extract statistics to CSV")
    parser_args.add_argument('-r', '--run-name', type=str, help='Name of the run (creates subfolder under output)')
    parser_args.add_argument('-d', '--directories', nargs='+', help='Directories to process')
    parser_args.add_argument('-p', '--pattern', type=str, default='*.txt', help='File pattern to match (e.g., *.txt, *.log.gz)')
    parser_args.add_argument('files', nargs='*', help='Individual log files to process')
    args = parser_args.parse_args()
    
    # Process directories if provided
    if args.directories:
        dir_stats = []
        for directory in args.directories:
            stats = process_directory(directory, args.pattern, args.run_name)
            dir_stats.append(stats)
        
        # Write summary file
        write_summary_file(args.run_name, dir_stats, args.pattern)
    
    # Process individual files if provided
    elif args.files:
        parser = LogParser(output_dir="output", run_name=args.run_name)
        for log_file in args.files:
            parser.process_file(log_file, auto_write=True)
    else:
        print("Log parser initialized. Provide directories with -d or individual files.")
        print("Usage:")
        print("  python log_parser.py [-r RUN_NAME] -d DIR1 DIR2 ... [-p PATTERN]")
        print("  python log_parser.py [-r RUN_NAME] file1.log file2.log ...")
        print("\nExamples:")
        print("  python log_parser.py -r my_run -d /logs/server1 /logs/server2 -p '*.log.gz'")
        print("  python log_parser.py -r my_run file1.txt file2.txt")

if __name__ == "__main__":
    main()
