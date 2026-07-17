# Copyright IBM Corporation 2026
# SPDX-License-Identifier: MIT

import os
import re
import subprocess
import yaml
import shutil
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.resolve()
CONFIG_DIR = BASE_DIR / "temp_configs"
RESULTS_DIR = BASE_DIR / "results"

# Ensure directories exist
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Benchmark Matrix
DIMENSIONS = [3, 5]
TEST_FUNCTIONS = ["sphere", "rosenbrock"]
OPTIMIZERS = {
    "bayesopt": {
        "search_alg": {
            "name": "bayesopt",
            "params": {}
        },
        "max_concurrent_trials": 2
    },
    "cma": {
        "search_alg": {
            "name": "nevergrad",
            "params": {
                "optimizer": "CMA"
            }
        },
        "max_concurrent_trials": 4
    },
    "random": {
        "search_alg": {
            "name": "nevergrad",
            "params": {
                "optimizer": "RandomSearch"
            }
        },
        "max_concurrent_trials": 4
    }
}

def run_cmd(cmd: list[str], check: bool = True) -> str:
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    if result.returncode != 0:
        print(f"Error executing command: {' '.join(cmd)}")
        print(f"Combined Output:\n{combined}")
        if check:
            raise RuntimeError(f"Command failed with exit code {result.returncode}")
    return combined


def get_samples_count(dim: int) -> int:
    # 20 evaluations for quick runs
    return 20

def generate_space_config(dim: int, func_name: str) -> Path:
    # Generate entity space dimensions x0, ..., x{dim-1}
    entity_space = []
    for i in range(dim):
        entity_space.append({
            "identifier": f"x{i}",
            "propertyDomain": {
                "domainRange": [-10, 10],
                "variableType": "CONTINUOUS_VARIABLE_TYPE"
            }
        })
    
    experiment_id = f"nevergrad_opt_{dim}d_test_func"
    experiment_entry = {
        "actuatorIdentifier": "custom_experiments",
        "experimentIdentifier": experiment_id,
        "experimentVersion": "1.0.0",
    }
    
    # ADO fails validation if custom parameterization matches the default value ('rosenbrock')
    if func_name != "rosenbrock":
        experiment_entry["parameterization"] = [
            {
                "value": func_name,
                "property": {
                    "identifier": "name"
                }
            }
        ]
        
    config = {
        "entitySpace": entity_space,
        "experiments": [experiment_entry],
        "metadata": {
            "name": f"bench_{func_name}_{dim}d"
        }
    }
    
    file_path = CONFIG_DIR / f"space_{func_name}_{dim}d.yaml"
    with open(file_path, "w") as f:
        yaml.dump(config, f)
    return file_path


def generate_operation_config(space_id: str, opt_name: str, opt_info: dict, num_samples: int) -> Path:
    config = {
        "spaces": [space_id],
        "operation": {
            "module": {
                "operatorName": "ray_tune",
                "operationType": "explore"
            },
            "parameters": {
                "tuneConfig": {
                    "metric": "function_value",
                    "mode": "min",
                    "num_samples": num_samples,
                    "max_concurrent_trials": opt_info["max_concurrent_trials"],
                    "search_alg": opt_info["search_alg"]
                }
            }
        }
    }
    
    file_path = CONFIG_DIR / f"operation_{opt_name}.yaml"
    with open(file_path, "w") as f:
        yaml.dump(config, f)
    return file_path

def extract_space_id(stdout: str) -> str:
    # Success! Created space with identifier: space-3d6891-default
    match = re.search(r"space-[a-f0-9]+-[a-zA-Z0-9_\-]+", stdout)
    if not match:
        match = re.search(r"space-[a-f0-9]+", stdout)
    if not match:
        raise ValueError(f"Could not parse space ID from output: {stdout}")
    return match.group(0)

def extract_operation_id(stdout: str) -> str:
    # Look for the identifier line in the YAML output:
    # identifier: ray_tune@2.0.0-bayesopt-bbfbc5
    match = re.search(r"identifier:\s*(\S+)", stdout)
    if not match:
        raise ValueError(f"Could not parse operation ID from output: {stdout}")
    return match.group(1)

def main():
    print("Starting optimization benchmarks...")
    
    # We will use symlinked python wrapper to bypass spaces in path bug in Ray
    ado_cmd = ["/Users/prasadnitinpansare/ado_venv/bin/python", "/Users/prasadnitinpansare/ado_venv/bin/ado"]
    
    for dim in DIMENSIONS:
        num_samples = get_samples_count(dim)
        for func_name in TEST_FUNCTIONS:
            # 1. Create discovery space
            space_yaml = generate_space_config(dim, func_name)
            create_space_stdout = run_cmd(ado_cmd + ["create", "space", "-f", str(space_yaml), "--use-default-sample-store"])
            space_id = extract_space_id(create_space_stdout)
            print(f"--> Created Discovery Space: {space_id} for {func_name} ({dim}D)")
            
            for opt_name, opt_info in OPTIMIZERS.items():
                print(f"\n--- Running {opt_name} on {func_name} ({dim}D) with {num_samples} samples ---")
                
                # 2. Create operation configuration
                op_yaml = generate_operation_config(space_id, opt_name, opt_info, num_samples)
                
                # 3. Start the operation (Ray Tune optimization)
                create_op_stdout = run_cmd(ado_cmd + ["create", "operation", "-f", str(op_yaml)])
                op_id = extract_operation_id(create_op_stdout)
                print(f"--> Completed Operation: {op_id}")
                
                # 4. Fetch the measurements and save to CSV
                csv_filename = RESULTS_DIR / f"{func_name}_{dim}d_{opt_name}.csv"
                run_cmd(ado_cmd + [
                    "show", "measurements", "operation", op_id,
                    "-o", "csv",
                    "--output-file", str(csv_filename)
                ])
                print(f"--> Exported measurements to: {csv_filename}")
                
    # Clean up temp configs
    if CONFIG_DIR.exists():
        shutil.rmtree(CONFIG_DIR)
    print("\nBenchmarks run completed successfully! Results stored in 'benchmarks/results/'.")

if __name__ == "__main__":
    main()
