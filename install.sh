#!/bin/bash

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 {24043...|local} <path>"
    exit 1
fi

echo "only can be used at DCU"
echo "Creating and activating Conda environment 'megatron' with Python 3.10..."
conda create --name megatron python=3.10 -y || { echo "Failed to create Conda environment"; exit 1; }
conda activate megatron || { echo "Failed to activate Conda environment"; exit 1; }

if [ -f "env/requirements.txt" ]; then
    echo "Installing dependencies from env/requirements.txt..."
    pip install -r env/requirements.txt || { echo "Failed to install dependencies"; exit 1; }
else
    echo "File env/requirements.txt not found!"
    exit 1
fi

if [ "$1" == "local" ]; then
    whl_path="$2"
    if [ -d "$whl_path" ]; then
        echo "Installing all .whl files in $whl_path..."
        for whl_file in "$whl_path"/*.whl; do
            if [ -f "$whl_file" ]; then
                echo "Installing $whl_file..."
                pip install "$whl_file" || { echo "Failed to install $whl_file"; exit 1; }
            else
                echo "No .whl files found in $whl_path"
                exit 1
            fi
        done
    else
        echo "Directory $whl_path does not exist!"
        exit 1
    fi
else

    env_path="$2"
    url_file="env/$1.txt"

    if [ ! -f "$url_file" ]; then
        echo "URL file $url_file not found!"
        exit 1
    fi

    echo "Downloading and installing .whl files from $url_file to $env_path..."
    while IFS= read -r whl_url; do
        whl_filename=$(basename "$whl_url")

        if [ -f "$env_path/$whl_filename" ]; then
            echo "File $whl_filename already exists in $env_path, skipping download."
        else
            wget "$whl_url" -P "$env_path" || { echo "Failed to download $whl_url"; continue; }
        fi

        pip install "$env_path/$whl_filename" || { echo "Failed to install $whl_filename"; continue; }
    done < "$url_file"

fi

echo "Installation completed successfully!"