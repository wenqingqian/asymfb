base=$(pwd)
mkdir -p $base"/data/output/hipprof_log"
hipprof \
    --hip-trace \
    --stats \
    --group-stream \
    --output-type 1 \
    --buffer-size 200000 \
    --devices 0,1,2,3,4,5,6,7 \
    -o "$base/data/output/hipprof_log/demo-trace.csv" \
    ./run_split.sh pp2 opt6 2
