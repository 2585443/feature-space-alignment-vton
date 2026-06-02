# import cv2
# import numpy as np
#
# from options.train_options import TrainOptions
# from datasets import create_dataset
#
# opt = TrainOptions().parse()
# if not opt.square:  # opt.crop_size >= 250:
#     opt.crop_size = (opt.crop_size, max(1, int(opt.crop_size * 1.0 / 256 * 176)))
# else:
#     opt.crop_size = (opt.crop_size, opt.crop_size)
# opt.square = False
# dataset = create_dataset(opt)
# for data in dataset:
#     from_img, from_kpt, from_parse, from_cord, to_img, to_kpt, to_parse, to_cord, attr_label = data
#
#     mask = (from_parse == 4).float().unsqueeze(1)
#     img=from_img*mask
#     img=(img[0].permute(1,2,0).detach().cpu().numpy()+1)/2
#     rgb = (img * 255).astype(np.uint8)
#     bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
#
#     mask = mask[0].permute(1,2,0).detach().cpu().numpy()
#     mask = (mask * 255).astype(np.uint8)
#     cv2.imwrite('dataset_test/'  + str(1) + '.jpg', bgr)
#     cv2.imwrite('dataset_test/' + str(2) + '.jpg', mask)
#
#     mask = (to_parse == 4).float().unsqueeze(1)
#     img = to_img * mask
#     img = (img[0].permute(1, 2, 0).detach().cpu().numpy() + 1) / 2
#     rgb = (img * 255).astype(np.uint8)
#     bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
#
#     mask = mask[0].permute(1, 2, 0).detach().cpu().numpy()
#     mask = (mask * 255).astype(np.uint8)
#     cv2.imwrite('dataset_test/' + str(3) + '.jpg', bgr)
#     cv2.imwrite('dataset_test/' + str(4) + '.jpg', mask)
#
#
#     break
import os
import shutil

# train_path = '/new_data1/rjx/Pose_VTO/data/DIOR_Dataset/train'
# train_label_path = '/new_data1/rjx/Pose_VTO/data/DIOR_Dataset/trainM_lip'
# new_train_label_path='/new_data1/rjx/Pose_VTO/data/DIOR_Dataset/train_label'
# files = os.listdir(train_path)
# count=0
# print('文件夹中有几个文件')
# print(len(files))
# for file in files:
#     label_name=file[:-4]+".png"
#     label_path = os.path.join(train_label_path,label_name)
#     if os.path.exists(label_path):
#         count=count+1
#         shutil.copy(label_path, new_train_label_path)
#     else:
#         print('不存在')
#         print(file)

train_label_path = '/new_data1/rjx/Pose_VTO/data/DIOR_Dataset/train_label'
files = os.listdir(train_label_path)
print(len(files))







