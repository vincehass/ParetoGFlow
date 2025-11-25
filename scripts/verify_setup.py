"""
Verify that ParetoGFlow is properly set up.

Checks:
- Python version
- Dependencies
- CUDA availability
- Data files
- Environment configuration
"""

import sys
import os
from pathlib import Path


def check_python_version():
    """Check Python version."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 9:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ✗ Python {version.major}.{version.minor}.{version.micro} (requires >= 3.9)")
        return False


def check_dependencies():
    """Check if required packages are installed."""
    print("\nChecking dependencies...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('matplotlib', 'Matplotlib'),
        ('scipy', 'SciPy'),
        ('pm4py', 'PM4Py'),
        ('pymoo', 'Pymoo'),
        ('tqdm', 'tqdm'),
        ('sklearn', 'scikit-learn'),
        ('networkx', 'NetworkX')
    ]
    
    all_ok = True
    for package, name in required_packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'unknown')
            print(f"  ✓ {name}: {version}")
        except ImportError:
            print(f"  ✗ {name}: NOT INSTALLED")
            all_ok = False
    
    return all_ok


def check_cuda():
    """Check CUDA availability."""
    print("\nChecking CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available")
            print(f"    Device: {torch.cuda.get_device_name(0)}")
            print(f"    CUDA version: {torch.version.cuda}")
            print(f"    GPUs: {torch.cuda.device_count()}")
        else:
            print(f"  ⚠ CUDA not available (will use CPU)")
        return True
    except:
        print(f"  ✗ Cannot check CUDA")
        return False


def check_data_files():
    """Check if data files exist."""
    print("\nChecking data files...")
    
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'data'
    
    if not data_dir.exists():
        print(f"  ⚠ Data directory not found: {data_dir}")
        print(f"    Run: python scripts/download_data.py")
        return False
    
    # Check for real logs
    real_dir = data_dir / 'real'
    if real_dir.exists():
        xes_files = list(real_dir.glob('*.xes'))
        csv_files = list(real_dir.glob('*.csv'))
        
        if xes_files or csv_files:
            print(f"  ✓ Found {len(xes_files)} XES and {len(csv_files)} CSV files in data/real/")
            for f in (xes_files + csv_files)[:5]:  # Show first 5
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"    - {f.name} ({size_mb:.2f} MB)")
            if len(xes_files) + len(csv_files) > 5:
                print(f"    ... and {len(xes_files) + len(csv_files) - 5} more")
        else:
            print(f"  ⚠ No log files in data/real/")
            print(f"    Run: python scripts/download_data.py")
            return False
    else:
        print(f"  ⚠ data/real/ directory not found")
        return False
    
    # Check for synthetic logs
    synthetic_dir = data_dir / 'synthetic'
    if synthetic_dir.exists():
        synthetic_files = list(synthetic_dir.glob('*.xes'))
        if synthetic_files:
            print(f"  ✓ Found {len(synthetic_files)} synthetic logs")
        else:
            print(f"  ⚠ No synthetic logs (optional)")
            print(f"    Generate with: python scripts/generate_synthetic_logs.py")
    
    return True


def check_environment():
    """Check environment configuration."""
    print("\nChecking environment...")
    
    base_dir = Path(__file__).parent.parent
    
    # Check if in correct directory
    if not (base_dir / 'src').exists():
        print(f"  ✗ src/ directory not found")
        print(f"    Make sure you're in the ParetoGFlow root directory")
        return False
    
    print(f"  ✓ Working directory: {base_dir}")
    
    # Check PYTHONPATH
    sys_path_has_base = str(base_dir) in sys.path or str(base_dir.resolve()) in sys.path
    if sys_path_has_base or (base_dir / 'src' / '__init__.py').exists():
        print(f"  ✓ Package structure correct")
    else:
        print(f"  ⚠ Package may not be importable")
        print(f"    Run: pip install -e .")
        print(f"    Or: export PYTHONPATH=$PYTHONPATH:$(pwd)")
    
    return True


def check_imports():
    """Check if main modules can be imported."""
    print("\nChecking module imports...")
    
    base_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(base_dir))
    
    modules_to_check = [
        ('src.env.process_tree', 'Process Tree Environment'),
        ('src.models.policy', 'Policy Networks'),
        ('src.models.energy', 'Energy Predictor'),
        ('src.gflownet.agent', 'GFlowNet Agent'),
        ('src.pareto_gflow', 'ParetoGFlow'),
        ('baselines.inductive_miner', 'Inductive Miner'),
    ]
    
    all_ok = True
    for module_name, description in modules_to_check:
        try:
            __import__(module_name)
            print(f"  ✓ {description}")
        except ImportError as e:
            print(f"  ✗ {description}: {e}")
            all_ok = False
    
    return all_ok


def main():
    print("="*60)
    print("ParetoGFlow Setup Verification")
    print("="*60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("CUDA", check_cuda),
        ("Data Files", check_data_files),
        ("Environment", check_environment),
        ("Module Imports", check_imports)
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"  ✗ Error during {name} check: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    print(f"\nPassed {passed}/{total} checks")
    
    if passed == total:
        print("\n🎉 All checks passed! Setup is complete.")
        print("\nNext steps:")
        print("  1. Run example: python examples/simple_example.py")
        print("  2. Train model: python src/train.py --log_path data/real/running_example.xes")
        print("  3. See QUICKSTART.md for more information")
        return 0
    else:
        print("\n⚠ Some checks failed. Please review the output above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Download data: python scripts/download_data.py")
        print("  - Install package: pip install -e .")
        return 1


if __name__ == '__main__':
    sys.exit(main())

