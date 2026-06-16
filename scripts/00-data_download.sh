set -e
cd "$(dirname "$0")/.."

DATA_DIR="./results/data_raw"
mkdir -p $DATA_DIR

echo "=============================================="
echo " Downloading SciSciNet data from https://doi.org/10.6084/m9.figshare.c.6076908"
echo " Started: $(date)"
echo "=============================================="

curl -L https://ndownloader.figshare.com/files/36139245 -o $DATA_DIR/SciSciNet_Affiliations.tsv  # 3.3 MB
curl -L https://ndownloader.figshare.com/files/36222114 -o $DATA_DIR/SciSciNet_Fields.tsv # 9.3 KB

curl -L https://ndownloader.figshare.com/files/36139278 -o $DATA_DIR/SciSciNet_PaperAuthorAffiliations.tsv # 11.7 GB
curl -L https://ndownloader.figshare.com/files/36139311 -o $DATA_DIR/SciSciNet_PaperFields.tsv # 11.6 GB
curl -L https://ndownloader.figshare.com/files/36139233 -o $DATA_DIR/SciSciNet_PaperDetails.tsv.zip # 12.7 GB
unzip $DATA_DIR/SciSciNet_PaperDetails.tsv.zip -d $DATA_DIR

echo "=============================================="
echo " Downloading GRID Identifier data from https://doi.org/10.6084/m9.figshare.16685428"
echo " Started: $(date)"
echo "=============================================="

curl -L https://ndownloader.figshare.com/files/30895309 -o $DATA_DIR/GRID.zip # 37.3 MB

unzip $DATA_DIR/GRID.zip -d $DATA_DIR/GRID # grid.csv, types.csv

echo ""
echo "=============================================="
echo " Data download completed."
echo " Finished: $(date)"
echo "=============================================="