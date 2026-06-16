set -e
cd "$(dirname "$0")/.."

SEED=1
INPUT_WINDOW=3
YEAR=2021

DATA_DIR="./results/dataset"
PREDS_DIR="./results/preds"
OUTPUT_DIR="./results/reporting"

python -m src.estimate \
        --seed $SEED \
        --window $INPUT_WINDOW --year $YEAR \
        --data-dir $DATA_DIR --preds-dir $PREDS_DIR --output-dir $OUTPUT_DIR \
        --appendix
