set -e
cd "$(dirname "$0")/.."

INPUT_WINDOW=3
YEAR=2021

DATA_DIR="./results/dataset"
OUTPUT_DIR="./results/reporting"

python -m src.descriptive_stats \
        --window $INPUT_WINDOW --year $YEAR \
        --data-dir $DATA_DIR --output-dir $OUTPUT_DIR
