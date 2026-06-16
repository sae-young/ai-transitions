set -e
cd "$(dirname "$0")/.."

YEAR_START=2016
YEAR_END=2021
# YEAR_START=2008
# YEAR_END=2015
DATA_DIR="./results/data_raw"
GRID_DATA_DIR="./results/data_raw/GRID"
OUTPUT_DIR="./results/data_prepared"

# Check data exists
DATA_FILE="${DATA_DIR}/SciSciNet_PaperDetails.tsv"
if [ ! -f "$DATA_FILE" ]; then
    echo "ERROR: Data file not found: $DATA_FILE"
    echo "Check that you have the raw data from SciSciNet in the expected location: $DATA_DIR"
    echo "Run data download first!"
    exit 1
fi

echo "=============================================="
echo " Data preparation; started: $(date)"
echo " Year: $YEAR_START to $YEAR_END"
echo "=============================================="

python -m src.data.data \
    --year-start $YEAR_START --year-end $YEAR_END \
    --data-dir $DATA_DIR --grid-data-dir $GRID_DATA_DIR \
    --output-dir $OUTPUT_DIR

echo ""
echo "=============================================="
echo " Data preparation complete"
echo " Finished: $(date)"
echo "=============================================="
