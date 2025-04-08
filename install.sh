#!/bin/bash

# Check if the correct number of arguments is provided
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 {24043...|local|force} <path>"
    exit 1
fi

# Check if Conda is installed
if ! command -v conda &> /dev/null; then
    echo "Conda is not installed or not available in PATH. Please install Conda and try again."
    exit 1
fi

# Check if the 'megatron' environment already exists
if conda env list | grep -q "megatron"; then
    echo "The Conda environment 'megatron' already exists. Please remove it or use a different name."
    exit 1
fi

# Create and activate the Conda environment with Python 3.10
echo "Creating and activating Conda environment 'megatron' with Python 3.10..."
conda create --name megatron python=3.10 -y || { echo "Failed to create Conda environment"; exit 1; }
conda activate megatron || { echo "Failed to activate Conda environment"; exit 1; }

# Install dependencies from requirements.txt if it exists
if [ -f "env/requirements.txt" ]; then
    echo "Installing dependencies from env/requirements.txt..."
    pip install -r env/requirements.txt || { echo "Failed to install dependencies"; exit 1; }
else
    echo "File env/requirements.txt not found!"
    exit 1
fi

# Handle local .whl installation
if [ "$1" == "local" ]; then
    whl_path="$2"
    if [ -d "$whl_path" ]; then
        echo "Installing all .whl files in $whl_path..."
        shopt -s nullglob # Ensure globbing works correctly
        whl_files=("$whl_path"/*.whl)
        if [ ${#whl_files[@]} -eq 0 ]; then
            echo "No .whl files found in $whl_path"
            exit 1
        fi
        for whl_file in "${whl_files[@]}"; do
            echo "Installing $whl_file..."
            pip install "$whl_file" || { echo "Failed to install $whl_file"; exit 1; }
        done
    else
        echo "Directory $whl_path does not exist!"
        exit 1
    fi
elif [ "$1" == "force" ]; then
    # Install dependencies from nv_req.txt if it exists
    if [ -f "env/nv_req.txt" ]; then
        echo "Installing dependencies from env/nv_req.txt..."
        pip install -r env/nv_req.txt || { echo "Failed to install dependencies"; exit 1; }
    else
        echo "File env/nv_req.txt not found!"
        exit 1
    fi
else
    # Handle downloading and installing .whl files from URLs
    env_path="$2"
    url_file="env/$1.txt"

    if [ ! -f "$url_file" ]; then
        echo "URL file $url_file not found!"
        exit 1
    fi

    echo "Downloading and installing .whl files from $url_file to $env_path..."
    mkdir -p "$env_path" || { echo "Failed to create directory $env_path"; exit 1; }

    while IFS= read -r whl_url; do
        # Skip empty lines
        if [[ -z "$whl_url" ]]; then
            continue
        fi

        whl_filename=$(basename "$whl_url")

        if [ -f "$env_path/$whl_filename" ]; then
            echo "File $whl_filename already exists in $env_path, skipping download."
        else
            echo "Downloading $whl_url to $env_path..."
            wget "$whl_url" -P "$env_path" || { echo "Failed to download $whl_url"; continue; }
        fi

        echo "Installing $whl_filename..."
        pip install "$env_path/$whl_filename" || { echo "Failed to install $whl_filename"; continue; }
    done < "$url_file"
fi

echo "Installation completed successfully!"