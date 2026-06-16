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
echo " GPU: $GPU | Seed: $SEED"
echo "=============================================="
echo " AI definition; started: $(date)"
echo "=============================================="

MODEL=TransformerGNN
TIME_WINDOW=3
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
        --postfix "TFGNN_broaderAI" \
        --broader-ai-fields
    echo "$MODEL fold $FOLD complete: $(date)"
done

echo "=============================================="
echo " Time window; started: $(date)"
echo "=============================================="

MODEL=TransformerGNN
for TIME_WINDOW in 1 2 4 5; do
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
done

echo "=============================================="
echo " Dimensionality & Layers; started: $(date)"
echo "=============================================="
MODEL=TransformerGNN
TIME_WINDOW=3
for HIDDEN_DIM in 48 64 96 192 384; do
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
            --postfix "TFGNN_dim${HIDDEN_DIM}"
        echo "$MODEL fold $FOLD complete: $(date)"
    done
done

MODEL=TransformerGNN
TIME_WINDOW=3
HIDDEN_DIM=768
N_LAYERS=2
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
        --postfix "TFGNN_layer${N_LAYERS}_window${TIME_WINDOW}"
    echo "$MODEL fold $FOLD complete: $(date)"
done

echo "=============================================="
echo " Country-balanced training; started: $(date)"
echo "=============================================="

MODEL=TransformerGNN
TIME_WINDOW=3
HIDDEN_DIM=768
N_LAYERS=1
for FOLD in 1 2 3 4 5; do
    echo ""
    echo "--- $MODEL fold $FOLD ---"
    python -m src.train_dl-nat_bal \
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
        --postfix "TFGNN"
    echo "$MODEL fold $FOLD complete: $(date)"
done

# echo "=============================================="
# echo " Different target years; started: $(date)"
# echo "=============================================="

# MODEL=TransformerGNN
# TIME_WINDOW=3
# for YEAR_TARGET in 2020 2019 2018 2017 2016 2015 2014 2013 2012 2011; do
#     for FOLD in 1 2 3 4 5; do
#         echo ""
#         echo "--- $MODEL fold $FOLD ---"
#         python -m src.train_dl \
#             --model $MODEL \
#             --fold $FOLD \
#             --gpu $GPU \
#             --seed $SEED \
#             --year-target $YEAR_TARGET \
#             --time-window $TIME_WINDOW \
#             --hidden-dim $HIDDEN_DIM \
#             --n-layers $N_LAYERS \
#             --max-len $MAX_LEN \
#             --batch-size $BATCH_SIZE \
#             --lr-base $LR_BASE \
#             --max-epochs $MAX_EPOCHS \
#             --num-neighbors $NUM_NEIGHBORS \
#             --data-dir $DATA_DIR \
#             --output-dir $OUTPUT_DIR \
#             --postfix "TFGNN_year${YEAR_TARGET}"
#         echo "$MODEL fold $FOLD complete: $(date)"
#     done
# done

echo ""
echo "=============================================="
echo " Training complete"
echo " Finished: $(date)"
echo "=============================================="
