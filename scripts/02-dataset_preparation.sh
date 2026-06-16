set -e
cd "$(dirname "$0")/.."

YEAR=2021
DATA_DIR="./results/data_prepared"
OUTPUT_DIR="./results/dataset"

# Check data exists
DATA_FILE="${DATA_DIR}/affiliations.parquet"
if [ ! -f "$DATA_FILE" ]; then
    echo "ERROR: Data file not found: $DATA_FILE"
    echo "Run data preparation first!"
    exit 1
fi

echo "=============================================="
echo " Dataset preparation; started: $(date)"
echo " Year: $YEAR"
echo "=============================================="

INPUT_WINDOW=3
echo "--- Input Window $INPUT_WINDOW ---"
python -m src.data.dataset \
    --year-target $YEAR \
    --data-dir $DATA_DIR --output-dir $OUTPUT_DIR \
    --input-window $INPUT_WINDOW

# --- Appendix / robustness inputs (uncomment to reproduce Appendix tables) ---
# The main analysis uses input window 3 only (above). The blocks below build the
# extra datasets consumed by 06-train_model-appendix.sh / 07-estimate-appendix.sh:
# input windows 1-5, the broader-AI field definition, and earlier target years.

# for INPUT_WINDOW in 1 2 3 4 5; do
#     echo "--- Input Window $INPUT_WINDOW ---"
#     python -m src.data.dataset \
#         --year-target $YEAR \
#         --data-dir $DATA_DIR --output-dir $OUTPUT_DIR \
#         --input-window $INPUT_WINDOW
#     echo "Input window $INPUT_WINDOW complete: $(date)"
# done

# INPUT_WINDOW=3
# python -m src.data.dataset \
#     --year-target $YEAR \
#     --data-dir $DATA_DIR --output-dir $OUTPUT_DIR \
#     --input-window $INPUT_WINDOW \
#     --broader-ai-fields

# INPUT_WINDOW=3
# for YEAR in 2020 2019 2018 2017 2016 2015 2014 2013 2012 2011; do
#     echo "--- Year $YEAR ---"
#     python -m src.data.dataset \
#         --year-target $YEAR \
#         --data-dir $DATA_DIR --output-dir $OUTPUT_DIR \
#         --input-window $INPUT_WINDOW
#     echo "Input window $INPUT_WINDOW complete: $(date)"
# done


echo ""
echo "=============================================="
echo " Dataset preparation complete"
echo " Finished: $(date)"
echo "=============================================="
