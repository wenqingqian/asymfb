#!/bin/bash

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <log_path>"
    exit 1
fi

path="$1"

python3 <<EOF
import re

times = []
error = ""

with open("$path", 'r') as file:
    lines = file.readlines()
    for line in lines:
        if "out of memory" in line:
            error = "oom"
        match = re.search(r'elapsed time per iteration \(ms\):\s*(\d+\.\d+)\s*\|', line)
        if match:
            time_ms = float(match.group(1))
            times.append(time_ms)

if error == "":
    if len(times) < 3 and len(times) > 0: 
        error = "only one/two iteration"
        time_per_iteration = "none"
    elif len(times) == 0:
        error = "not found iteration"
        time_per_iteration = "none"
    else:
        error = ""
        time_number = len(times)
        for _ in range(time_number // 3):
            max_time = max(times)
            times.remove(max_time)
        for _ in range(time_number // 3):
            min_time = min(times)
            times.remove(min_time)
        time_per_iteration = sum(times) / len(times)
else:
    if len(times) >= 30:
        error = ""
        for _ in range(10):
            max_time = max(times)
            times.remove(max_time)
        for _ in range(10):
            min_time = min(times)
            times.remove(min_time)
        time_per_iteration = sum(times) / len(times)
    else:
        time_per_iteration = "none"

print(f"avg time / iteration : {time_per_iteration:.2f}, error: {error}")
EOF