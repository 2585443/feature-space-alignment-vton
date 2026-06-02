from options.train_options import TrainOptions
from datasets import create_dataset, create_visual_ds

opt = TrainOptions().parse()
if not opt.square:  # opt.crop_size >= 250:
    opt.crop_size = (opt.crop_size, max(1, int(opt.crop_size * 1.0 / 256 * 176)))
else:
    opt.crop_size = (opt.crop_size, opt.crop_size)
opt.square = False
dataset = create_dataset(opt)  # create a dataset given opt.dataset_mode and other options
dataset_size = len(dataset)  # get the number of images in the dataset.
print('The number of training images = %d' % dataset_size)