"""
Download real event logs for testing and benchmarking.

Downloads sample logs from PM4Py and 4TU.ResearchData (BPI Challenge).
"""

import os
import urllib.request
import gzip
import shutil
from pathlib import Path


def download_file(url: str, output_path: str, description: str = ""):
    """Download a file with progress indication."""
    print(f"Downloading {description}...")
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"  ✓ Saved to {output_path}")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def decompress_gz(gz_path: str):
    """Decompress a .gz file."""
    output_path = gz_path[:-3]  # Remove .gz extension
    print(f"  Decompressing {gz_path}...")
    try:
        with gzip.open(gz_path, 'rb') as f_in:
            with open(output_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        os.remove(gz_path)  # Remove compressed file
        print(f"  ✓ Decompressed to {output_path}")
        return True
    except Exception as e:
        print(f"  ✗ Decompression failed: {e}")
        return False


def download_pm4py_samples(data_dir: Path):
    """Download sample logs from PM4Py repository."""
    print("\n" + "="*60)
    print("Downloading PM4Py Sample Logs")
    print("="*60)
    
    samples = [
        {
            'url': 'https://raw.githubusercontent.com/pm4py/pm4py-core/release/tests/input_data/running-example.xes',
            'filename': 'running_example.xes',
            'description': 'Running Example (Small)'
        },
        {
            'url': 'https://raw.githubusercontent.com/pm4py/pm4py-core/release/tests/input_data/receipt.xes',
            'filename': 'receipt.xes',
            'description': 'Receipt Process'
        }
    ]
    
    for sample in samples:
        output_path = data_dir / sample['filename']
        download_file(sample['url'], str(output_path), sample['description'])


def download_bpi_logs(data_dir: Path):
    """Download BPI Challenge logs (requires manual download due to terms)."""
    print("\n" + "="*60)
    print("BPI Challenge Logs")
    print("="*60)
    print("\nNote: BPI Challenge logs require accepting terms of use.")
    print("Please download manually from:")
    print("  - BPI 2012: https://data.4tu.nl/articles/dataset/BPI_Challenge_2012/12689204")
    print("  - BPI 2013: https://data.4tu.nl/articles/dataset/BPI_Challenge_2013_incidents/12693914")
    print("  - BPI 2020: https://data.4tu.nl/articles/dataset/BPI_Challenge_2020/12715853")
    print("\nSave downloaded files to: data/real/")


def create_sample_csv_logs(data_dir: Path):
    """Create sample CSV event logs for testing."""
    print("\n" + "="*60)
    print("Creating Sample CSV Logs")
    print("="*60)
    
    # Simple sequential process
    simple_csv = """case_id,activity,timestamp,resource
case_1,Start,2024-01-01 08:00:00,System
case_1,A,2024-01-01 08:05:00,Alice
case_1,B,2024-01-01 08:10:00,Bob
case_1,End,2024-01-01 08:15:00,System
case_2,Start,2024-01-01 09:00:00,System
case_2,A,2024-01-01 09:05:00,Alice
case_2,B,2024-01-01 09:10:00,Bob
case_2,End,2024-01-01 09:15:00,System
case_3,Start,2024-01-01 10:00:00,System
case_3,A,2024-01-01 10:05:00,Alice
case_3,B,2024-01-01 10:10:00,Bob
case_3,End,2024-01-01 10:15:00,System"""
    
    output_path = data_dir / 'simple_sequence.csv'
    with open(output_path, 'w') as f:
        f.write(simple_csv)
    print(f"  ✓ Created {output_path}")
    
    # Process with choice
    choice_csv = """case_id,activity,timestamp,resource
case_1,Start,2024-01-01 08:00:00,System
case_1,A,2024-01-01 08:05:00,Alice
case_1,B,2024-01-01 08:10:00,Bob
case_1,End,2024-01-01 08:15:00,System
case_2,Start,2024-01-01 09:00:00,System
case_2,A,2024-01-01 09:05:00,Alice
case_2,C,2024-01-01 09:10:00,Charlie
case_2,End,2024-01-01 09:15:00,System
case_3,Start,2024-01-01 10:00:00,System
case_3,A,2024-01-01 10:05:00,Alice
case_3,B,2024-01-01 10:10:00,Bob
case_3,End,2024-01-01 10:15:00,System
case_4,Start,2024-01-01 11:00:00,System
case_4,A,2024-01-01 11:05:00,Alice
case_4,C,2024-01-01 11:10:00,Charlie
case_4,End,2024-01-01 11:15:00,System"""
    
    output_path = data_dir / 'choice_process.csv'
    with open(output_path, 'w') as f:
        f.write(choice_csv)
    print(f"  ✓ Created {output_path}")


def main():
    print("\n" + "="*60)
    print("ParetoGFlow Data Download Script")
    print("="*60)
    
    # Create directories
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'data' / 'real'
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nData directory: {data_dir}")
    
    # Download PM4Py samples
    download_pm4py_samples(data_dir)
    
    # Create sample CSV logs
    create_sample_csv_logs(data_dir)
    
    # Instructions for BPI logs
    download_bpi_logs(data_dir)
    
    # Summary
    print("\n" + "="*60)
    print("Download Complete!")
    print("="*60)
    
    files = list(data_dir.glob('*.xes')) + list(data_dir.glob('*.csv'))
    print(f"\nDownloaded {len(files)} files:")
    for f in sorted(files):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name} ({size_mb:.2f} MB)")
    
    print("\nYou can now run:")
    print("  python examples/simple_example.py")
    print("  python src/train.py --log_path data/real/running_example.xes")


if __name__ == '__main__':
    main()

