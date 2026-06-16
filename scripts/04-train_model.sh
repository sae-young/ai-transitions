set -e
cd "$(dirname "$0")/.."

GPU=0
SEED=1
YEAR_TARGET=2021
TIME_WINDOW=3
FOLD_K=5

HIDDEN_DIM=768
N_LAYERS=1
MAX_LEN=64
BATCH_SIZE=128
LR_BASE=1e-5
MAX_EPOCHS=25
NUM_NEIGHBORS=16

DATA_DIR="./results/dataset"
OUTPUT_DIR="./results"

echo "=============================================="
echo " Model training; started: $(date)"
echo " GPU: $GPU | Seed: $SEED | Year: $YEAR_TARGET | Window: $TIME_WINDOW"
echo "=============================================="

MODEL=TransformerGNN
for FOLD in 1 2 3 4 5; do
    echo ""
    echo "--- $MODEL fold $FOLD ---"
    python -m src.train_dl \
        --model $MODEL \
        --fold $FOLD \
        --gpu $GPU \
        --seed $SEED \
        --year-target $YEAR_TARGET \
        --time-window $TIME_WINDOW \
        --hidden-dim $HIDDEN_DIM \
        --n-layers $N_LAYERS \
        --max-len $MAX_LEN \
        --batch-size $BATCH_SIZE \
        --lr-base $LR_BASE \
        --max-epochs $MAX_EPOCHS \
        --num-neighbors $NUM_NEIGHBORS \
        --data-dir $DATA_DIR \
        --output-dir $OUTPUT_DIR \
        --postfix "TFGNN_window${TIME_WINDOW}"
    echo "$MODEL fold $FOLD complete: $(date)"
done

echo "=============================================="
echo " Different models; started: $(date)"
echo "=============================================="

for MODEL in LSTMonly TFonly GNNonly LSTMGNN; do
    for FOLD in 1 2 3 4 5; do
        echo ""
        echo "--- $MODEL fold $FOLD ---"
        python -m src.train_dl \
            --model $MODEL \
            --fold $FOLD \
            --gpu $GPU \
            --seed $SEED \
            --year-target $YEAR_TARGET \
            --time-window $TIME_WINDOW \
            --hidden-dim $HIDDEN_DIM \
            --n-layers $N_LAYERS \
            --max-len $MAX_LEN \
            --batch-size $BATCH_SIZE \
            --lr-base $LR_BASE \
            --max-epochs $MAX_EPOCHS \
            --num-neighbors $NUM_NEIGHBORS \
            --data-dir $DATA_DIR \
            --output-dir $OUTPUT_DIR \
            --postfix $MODEL
        echo "$MODEL fold $FOLD complete: $(date)"
    done
done

echo ""
echo "=============================================="
echo " Training complete"
echo " Finished: $(date)"
echo "=============================================="
