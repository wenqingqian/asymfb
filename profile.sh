base=$(pwd)
mkdir -p $base"/data/output/hipprof_log"
hipprof \
    --hip-trace \
    --output-type 0 \
    --buffer-size 20000000 \
    --devices 0,1,2,3,4,5,6,7 \
    ./run_split.sh split8 opt6 2