export OUTPUT_DIR=checkpoints/DIOR_32
export NAME=DIOR_32
export LOAD_EP=latest
export NET_G=dior
export NET_E=adgan
export NGF=32
export ROOT=...
export DATAROOT=...


# generate images
python generate_all.py --model dior --dataroot $DATAROOT \
--name $NAME --epoch $LOAD_EP --eval_output_dir $OUTPUT_DIR  \
--netE $NET_E --netG $NET_G --ngf $NGF \
--n_cpus 4 --gpu_ids 0  --batch_size 8

#测试时确认数据集配对的源和目标文件(在deepfashion_datasets.py的get_paths)，确认要改变哪个特征(在dior_model.py的forward)，确认采用的模型以及ngf，确认保存路径
#测试DIOR_32,直接输入在终端的运行测试程序，保存直接在程序文件中定义，./results/_latest，运行前确认保存路径
python generate_all.py --model dior --dataroot '/new_data/rjx/Pose_VTO/data/DIOR_Dataset' \
--name 'DIOR_32' --epoch 'latest'   \
--netE 'adgan' --netG 'dior' --ngf 32 \
--n_cpus 4 --gpu_ids 0  --batch_size 8
#测试DIOR——64
python generate_all.py --model dior --dataroot '/new_data/rjx/Pose_VTO/data/DIOR_Dataset' --name 'DIOR_64' --epoch 'latest'   --netE 'adgan' --netG 'dior' --ngf 64 --n_cpus 4 --gpu_ids 0  --batch_size 8


# ssim
python tools/compute_ssim.py --output_dir $OUTPUT_DIR'_'$LOAD_EP
#直接输入在终端的运行程序，计算指标注意load_generated_images分的对不对
python tools/compute_ssim.py --output_dir '/new_data/rjx/Pose_VTO/dressing-in-order-main/results/DIOR_64/_latest'

# fid and lpips
export REAL_DIR=$DATA_DIR/ttrain
export GT_DIR=$DATA_DIR/test
export RESULT_DIR=$OUTPUT_DIR'_'$LOAD_EP 

python3 -m  tools.metrics \
--output_path=$RESULT_DIR \
--fid_real_path=$REAL_DIR \
--gt_path=$GT_DIR \
--name=./fashion

python3 -m  tools.metrics \
--output_path='/new_data1/rjx/Pose_VTO/dressing-in-order-main/results/DIOR_32/_latest' \
--fid_real_path='/new_data1/rjx/Pose_VTO/data/DIOR_Dataset/test' \
--gt_path='/new_data1/rjx/Pose_VTO/data/DIOR_Dataset/test' \
--name=./fashion
