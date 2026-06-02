'''从生成的连接结果抽出真实结果和生成结果分别保存'''
import os

import cv2
from skimage.io import imread, imsave
import numpy as np
from tqdm import tqdm
import lpips

'''以下代码是从生成的连接图中分割输入、目标图、生成图'''
def load_generated_images(images_folder, shrink_rate=1, sharp_rate=1, w=176):
    input_images = []
    target_images = []
    generated_images = []

    names = []
    print("image width: %d" % w)
    for img_name in os.listdir(images_folder):
        # import pdb; pdb.set_trace()
        if not (img_name.endswith("jpg") or img_name.endswith("png")):
            continue
        img = imread(os.path.join(images_folder, img_name))

        # input_images.append(img[:, :w])
        # target_images.append(img[:, w:2*w])
        # generated_images.append(img[:, 2*w:])
        input_images.append(img[:, :w])
        target_images.append(img[:, 2*w+80:3*w+80])
        generated_images.append(img[:, 3*w+80:])
    return input_images, target_images, generated_images

def seg():
    generated_images_dir ='/new_data1/rjx/Pose_VTO/dressing-in-order-main/results/DIOR_64/_latest'
    input_images, target_images, generated_images = load_generated_images(generated_images_dir,
        shrink_rate=1, sharp_rate=1, w=176)
    input_path = '/new_data1/rjx/Pose_VTO/dressing-in-order-main/metric_imgs/DIOR_64/_latest/input_images/'
    target_path = '/new_data1/rjx/Pose_VTO/dressing-in-order-main/metric_imgs/DIOR_64/_latest/target_images/'
    generate_path = '/new_data1/rjx/Pose_VTO/dressing-in-order-main/metric_imgs/DIOR_64/_latest/generated_images/'
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(target_path, exist_ok=True)
    os.makedirs(generate_path, exist_ok=True)
    for i in tqdm(range(len(input_images))):
        cv2.imwrite(input_path+str(i)+'.jpg',cv2.cvtColor(input_images[i], cv2.COLOR_RGB2BGR))
        cv2.imwrite(target_path+str(i)+'.jpg', cv2.cvtColor(target_images[i], cv2.COLOR_RGB2BGR))
        cv2.imwrite(generate_path+str(i)+'.jpg', cv2.cvtColor(generated_images[i], cv2.COLOR_RGB2BGR))

'''计算lpips'''
class util_of_lpips():
    def __init__(self, net, use_gpu=False):
        '''
        Parameters
        ----------
        net: str
            抽取特征的网络，['alex', 'vgg']
        use_gpu: bool
            是否使用GPU，默认不使用
        Returns
        -------
        References
        -------
        https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips_2imgs.py

        '''
        ## Initializing the model
        self.loss_fn = lpips.LPIPS(net=net)
        self.use_gpu = use_gpu
        if use_gpu:
            self.loss_fn.cuda()

    def calc_lpips(self, img1_path, img2_path):
        '''
        Parameters
        ----------
        img1_path : str
            图像1的路径.
        img2_path : str
            图像2的路径.
        Returns
        -------
        dist01 : torch.Tensor
            学习的感知图像块相似度(Learned Perceptual Image Patch Similarity, LPIPS).

        References
        -------
        https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips_2imgs.py

        '''
        # Load images
        img1_list = os.listdir(img1_path)
        img2_list = os.listdir(img2_path)
        score_total = 0
        for i in range(len(img1_list)):
            img0 = lpips.im2tensor(lpips.load_image(os.path.join(img1_path,img1_list[i])))  # RGB image from [-1,1]
            img1 = lpips.im2tensor(lpips.load_image(os.path.join(img2_path,img2_list[i])))
            if self.use_gpu:
                img0 = img0.cuda()
                img1 = img1.cuda()
            dist01 = self.loss_fn.forward(img0, img1)
            score_total = score_total+dist01
        return score_total/len(img1_list)


if __name__ == "__main__":
    # seg()   #从生成的连接图中分割输入、目标图、生成图
    Lpips = util_of_lpips('alex')
    target_path = '/new_data1/rjx/Pose_VTO/dressing-in-order-main/metric_imgs/DIOR_64/_latest/target_images'
    generate_path = '/new_data1/rjx/Pose_VTO/dressing-in-order-main/metric_imgs/DIOR_64/_latest/generated_images'
    print(f'lpips:{Lpips.calc_lpips(target_path,generate_path)}')