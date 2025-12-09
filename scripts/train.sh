export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

bash ./tools/dist_train.sh \
   projects/configs/VAD_Geo/VAD_Geo.py \
   8