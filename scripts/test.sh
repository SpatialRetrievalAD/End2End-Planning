export CUDA_VISIBLE_DEVICES=0

python tools/test.py projects/configs/VAD_Geo/VAD_Geo.py /path/to/ckpt.pth --launcher none --eval bbox --tmpdir tmp
