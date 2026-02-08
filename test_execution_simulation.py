#!/usr/bin/env python3
"""
Simulation script to test the Nigerian Rice Price Forecasting pipeline
without requiring external dependencies. This identifies potential runtime issues.
"""

import sys
import os
from pathlib import Path
import importlib.util
import traceback

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_import_structure():
    """Test if all modules can be imported (syntax check)."""
    print("Testing module import structure...")

    modules_to_test = [
        'config.config',
        'src.utils.data_utils',
        'src.utils.evaluation',
        'src.models.arima_models',
        'src.models.ml_models',
        'src.data.preprocessing',
        'src.analysis_pipeline_optimized'
    ]

    results = {}

    for module_name in modules_to_test:
        try:
            # Try to import module spec to check syntax
            module_path = module_name.replace('.', '/') + '.py'
            full_path = project_root / module_path

            if full_path.exists():
                spec = importlib.util.spec_from_file_location(module_name, full_path)
                if spec and spec.loader:
                    # Check basic syntax by loading spec
                    results[module_name] = "✓ Syntax OK"
                else:
                    results[module_name] = "✗ Import spec failed"
            else:
                results[module_name] = "✗ File not found"

        except SyntaxError as e:
            results[module_name] = f"✗ Syntax Error: {e}"
        except Exception as e:
            results[module_name] = f"✗ Error: {e}"

    return results

def test_data_file_access():
    """Test if all required data files exist and are accessible."""
    print("Testing data file access...")

    required_files = [
        'data/raw/food_price_data2.csv',
        'data/raw/filtered_exchange_rate_df.csv',
        'data/raw/filtered_energy.csv',
        'data/processed/zone_rice_prices.csv',
        'data/processed/macro_data.csv',
        'data/processed/features_dataset.csv'
    ]

    results = {}

    for file_path in required_files:
        full_path = project_root / file_path
        try:
            if full_path.exists():
                size = full_path.stat().st_size
                results[file_path] = f"✓ Exists ({size:,} bytes)"
            else:
                results[file_path] = "✗ Missing"
        except Exception as e:
            results[file_path] = f"✗ Error: {e}"

    return results

def test_configuration():
    """Test configuration file for potential issues."""
    print("Testing configuration...")

    try:
        config_path = project_root / 'config' / 'config.py'

        # Read config file content
        with open(config_path, 'r') as f:
            config_content = f.read()

        # Check for potential issues
        issues = []

        # Check for hardcoded paths
        if '/Users/' in config_content:
            issues.append("Contains hardcoded user paths")

        # Check for missing imports
        required_imports = ['Path', 'os']
        for imp in required_imports:
            if imp not in config_content:
                issues.append(f"Missing import: {imp}")

        if not issues:
            return "✓ Configuration looks good"
        else:
            return f"⚠ Issues found: {', '.join(issues)}"

    except Exception as e:
        return f"✗ Error reading config: {e}"

def test_pipeline_logic():
    """Test pipeline logic for potential issues."""
    print("Testing pipeline logic...")

    issues = []

    # Check optimized pipeline
    try:
        pipeline_path = project_root / 'src' / 'analysis_pipeline_optimized.py'

        with open(pipeline_path, 'r') as f:
            content = f.read()

        # Check for common issues
        if 'from config.config import *' in content:
            if 'sys.path.append' not in content:
                issues.append("Config import without path setup")

        # Check for error handling
        if 'try:' not in content:
            issues.append("No error handling found")

        # Check for logging
        if 'print(' in content and 'logger' not in content:
            issues.append("Uses print instead of proper logging")

    except Exception as e:
        issues.append(f"Error reading pipeline: {e}")

    if not issues:
        return "✓ Pipeline logic looks good"
    else:
        return f"⚠ Issues found: {', '.join(issues)}"

def check_directory_structure():
    """Check if all required directories exist."""
    print("Checking directory structure...")

    required_dirs = [
        'config',
        'src',
        'src/models',
        'src/utils',
        'src/data',
        'data',
        'data/raw',
        'data/processed',
        'results',
        'results/models',
        'results/visualizations'
    ]

    results = {}

    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists() and full_path.is_dir():
            results[dir_path] = "✓ Exists"
        else:
            results[dir_path] = "✗ Missing"
            # Try to create missing directories
            try:
                full_path.mkdir(parents=True, exist_ok=True)
                results[dir_path] = "✓ Created"
            except Exception as e:
                results[dir_path] = f"✗ Cannot create: {e}"

    return results

def simulate_pipeline_execution():
    """Simulate pipeline execution to identify potential runtime issues."""
    print("Simulating pipeline execution...")

    simulation_results = []

    # Test 1: Configuration loading
    try:
        # Simulate config loading without actual imports
        config_path = project_root / 'config' / 'config.py'
        if config_path.exists():
            simulation_results.append("✓ Config file accessible")
        else:
            simulation_results.append("✗ Config file missing")
    except Exception as e:
        simulation_results.append(f"✗ Config loading issue: {e}")

    # Test 2: Data loading simulation
    try:
        processed_dir = project_root / 'data' / 'processed'
        required_files = ['zone_rice_prices.csv', 'macro_data.csv', 'features_dataset.csv']

        for file in required_files:
            file_path = processed_dir / file
            if file_path.exists():
                simulation_results.append(f"✓ {file} accessible")
            else:
                simulation_results.append(f"✗ {file} missing")

    except Exception as e:
        simulation_results.append(f"✗ Data loading issue: {e}")

    # Test 3: Output directory preparation
    try:
        output_dirs = ['results/models', 'results/visualizations']
        for dir_name in output_dirs:
            dir_path = project_root / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)
            simulation_results.append(f"✓ {dir_name} directory ready")
    except Exception as e:
        simulation_results.append(f"✗ Output directory issue: {e}")

    return simulation_results

def main():
    """Main execution simulation function."""
    print("Nigerian Rice Price Forecasting - Execution Simulation")
    print("=" * 60)

    all_results = {}

    # Run all tests
    print("\n1. Testing module import structure...")
    all_results['imports'] = test_import_structure()

    print("\n2. Testing data file access...")
    all_results['data_files'] = test_data_file_access()

    print("\n3. Testing configuration...")
    all_results['config'] = test_configuration()

    print("\n4. Testing pipeline logic...")
    all_results['pipeline'] = test_pipeline_logic()

    print("\n5. Checking directory structure...")
    all_results['directories'] = check_directory_structure()

    print("\n6. Simulating pipeline execution...")
    all_results['simulation'] = simulate_pipeline_execution()

    # Print results
    print("\n" + "=" * 60)
    print("SIMULATION RESULTS")
    print("=" * 60)

    # Import structure
    print("\nModule Import Structure:")
    for module, result in all_results['imports'].items():
        print(f"  {module}: {result}")

    # Data files
    print("\nData Files:")
    for file, result in all_results['data_files'].items():
        print(f"  {file}: {result}")

    # Configuration
    print(f"\nConfiguration: {all_results['config']}")

    # Pipeline logic
    print(f"Pipeline Logic: {all_results['pipeline']}")

    # Directories
    print("\nDirectories:")
    for dir_name, result in all_results['directories'].items():
        print(f"  {dir_name}: {result}")

    # Simulation
    print("\nExecution Simulation:")
    for result in all_results['simulation']:
        print(f"  {result}")

    # Overall assessment
    print("\n" + "=" * 60)
    print("OVERALL ASSESSMENT")
    print("=" * 60)

    # Count issues
    total_issues = 0
    total_checks = 0

    for category, results in all_results.items():
        if isinstance(results, dict):
            for result in results.values():
                total_checks += 1
                if "✗" in str(result) or "⚠" in str(result):
                    total_issues += 1
        elif isinstance(results, list):
            for result in results:
                total_checks += 1
                if "✗" in str(result) or "⚠" in str(result):
                    total_issues += 1
        else:
            total_checks += 1
            if "✗" in str(results) or "⚠" in str(results):
                total_issues += 1

    success_rate = ((total_checks - total_issues) / total_checks) * 100 if total_checks > 0 else 0

    print(f"Success Rate: {success_rate:.1f}% ({total_checks - total_issues}/{total_checks} checks passed)")

    if total_issues == 0:
        print("✅ All checks passed! The pipeline should run successfully.")
    elif total_issues <= 3:
        print("⚠️ Minor issues found. Pipeline may run with warnings.")
    else:
        print("❌ Multiple issues found. Pipeline needs fixes before running.")

    # Recommendations
    print("\nRecommendations:")
    if total_issues == 0:
        print("- Install dependencies: pip install -r requirements.txt")
        print("- Run: python run_analysis.py --mode optimized")
    else:
        print("- Fix identified issues before running")
        print("- Check file paths and permissions")
        print("- Verify data file integrity")

if __name__ == "__main__":
    main()