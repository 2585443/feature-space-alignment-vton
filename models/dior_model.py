import torch

from .dior_base_model import *
import utils.util as functions
from utils.mask import Masks
from models import external_functions
from visdom import Visdom
vis = Visdom()

PID = [0,4,6,7] # bg, face, arm, leg (the first has to be bg and the second has to be face.)
GID = [2,5,1,3] # hair, top, bottom, jacket
        
class DIORModel(DIORBaseModel):
    def __init__(self, opt):
        DIORBaseModel.__init__(self, opt)
        self.netE_opt = opt.netE
        self.frozen_flownet = opt.frozen_flownet
        self.random_rate = opt.random_rate
        self.perturb = opt.perturb
       
        if opt.frozen_enc: 
            self.frozen_models += ['E_attr']
            
        if opt.netG in ['adseq2']:
            self.netE_attr.module.reduced = True
       
        self.warmup = opt.warmup
            
    def modify_commandline_options(parser, is_train):
        DIORBaseModel.modify_commandline_options(parser, is_train)
        parser.add_argument('--flownet_path', type=str, default='', help='')
        parser.add_argument('--loss_coe_seg', type=float, default=0.1, help='coefficient of cls loss')
        parser.add_argument('--loss_coe_flow_reg', type=float, default=0.001, help='coefficient of cls loss')
        parser.add_argument('--loss_coe_flow_cor', type=float, default=2, help='coefficient of cls loss')
        parser.add_argument('--frozen_flownet', action="store_true", help='coefficient of cls loss')
        parser.add_argument('--frozen_pixcelflownet', action="store_true", help='coefficient of cls loss')
        parser.add_argument('--frozen_enc', action="store_true", help='coefficient of cls loss')
        parser.add_argument('--perturb', action="store_true", help='coefficient of cls loss')
        parser.add_argument('--warmup', action="store_true", help='coefficient of cls loss')
        parser.set_defaults(n_style_blocks=4)
        parser.set_defaults(random_rate=1)
        return parser

    def _init_loss(self, opt):
        super()._init_loss(opt)
        if self.isTrain:
            self.criterionVGG = external_functions.VGGLoss().to(self.device)
            
            self.loss_coe['seg'] = opt.loss_coe_seg
            self.loss_coe['flow_reg'] = 0
            self.loss_coe['flow_cor'] = 0

            if opt.loss_coe_seg > 0:
                self.loss_names += ['seg']
                self.criterionCE = nn.BCELoss()

            if not opt.frozen_flownet:
                self.loss_coe['flow_reg'] = opt.loss_coe_flow_reg
                self.loss_coe['flow_cor'] = opt.loss_coe_flow_cor
                self.loss_names += ['flow_reg', 'flow_cor']
                self.Correctness = external_functions.PerceptualCorrectness().to(self.device)
                self.Regularization = external_functions.MultiAffineRegularizationLoss(kz_dic={2:5,3:3}).to(self.device)


    def _init_models(self, opt):
        super()._init_models(opt)
        self.model_names += ["Flow"]
        if opt.frozen_flownet:
            self.frozen_models += ["Flow"]
        if opt.frozen_enc:
            self.frozen_models += ["E_attr"]
        self.netFlow = networks.define_tool_networks(tool='flownet', load_ckpt_path=opt.flownet_path, gpu_ids=opt.gpu_ids)
        self.netE_attr = networks.define_E(input_nc=3, output_nc=opt.style_nc, netE=opt.netE, ngf=opt.ngf, n_downsample=2,
                                           norm_type=opt.norm_type, relu_type=opt.relu_type, frozen_flownet=opt.frozen_flownet,
                                           init_type=opt.init_type, init_gain=opt.init_gain, gpu_ids=self.gpu_ids)
        
        if self.isTrain:
            self.netD_content = networks.define_D(3+self.n_human_parts, 32, netD='gfla',
                                            n_layers_D=3, norm=opt.norm_type, use_dropout=True, 
                                            init_type=opt.init_type, init_gain=opt.init_gain, gpu_ids=self.gpu_ids
                                               )

  

    def encode_single_attr(self, img, parse, from_pose, to_pose, i=0, full=False):
        flow, attn = self.netFlow(img, from_pose, to_pose)
        mask = (parse == i).float().unsqueeze(1)
        crop = img * mask
        return self.netE_attr.module.enc_seg(crop, flow[-1], self.netVGG)

    def encode_single_attr_retain_pose(self, img, parse, from_pose, to_pose, i=0, full=False):
        flow, attn = self.netFlow(img, from_pose, to_pose)
        mask = (parse == i).float().unsqueeze(1)
        crop = img * mask
        return self.netE_attr.module.enc_seg(crop, torch.zeros_like(flow[-1]), self.netVGG)



    def encode_attr(self, img, parse, from_pose, to_pose, sid=[]):
        # encode
        self.flow_fields, attn = self.netFlow(img, from_pose, to_pose)    #计算源与目标姿势变换的流场
        ret = []
        if not sid:
            sid = range(self.n_human_parts)
        for i in sid:
            mask =  (parse == i).float().unsqueeze(1)
            crop = img * mask
            fmap, fmask = self.netE_attr.module.enc_seg(crop, self.flow_fields[-1], self.netVGG)        #将使用人体解析的各个部分编码，并用流场扭曲
            ret.append((fmap, fmask))
        return ret

    def pixcel_attr(self, img, parse, from_pose, to_pose, sid=[]):
        # encode
        self.flow_fields, attn = self.netFlow(img, from_pose, to_pose)    #计算源与目标姿势变换的流场
        # print(len(self.flow_fields))   #2
        # print(self.flow_fields[0].shape)  #B*2*32*22
        # print(self.flow_fields[1].shape)   #B*2*64*44
        ret = []
        if not sid:
            sid = range(self.n_human_parts)
        for i in sid:
            mask =  (parse == i).float().unsqueeze(1)
            crop = img * mask
            fmap, fmask = self.netE_attr.module.add_pixcel(crop, self.flow_fields[-1])        #将使用人体解析的各个部分编码，并用流场扭曲
            ret.append((fmap, fmask))
        return ret




    def perturb_images(self, img):
        _,_,H,W = img.size()
        imgs = []
        for im in img:
            mask = Masks.get_ff_mask(H,W)
            mask = torch.from_numpy(mask).unsqueeze(0).to(img.device).float()
            imgs += [(im * (1 - mask)).unsqueeze(0)]
        img = torch.cat(imgs)
        return img


    def forward(self):
        self.reduce = random.random() > self.random_rate
        if  not self.reduce:
            psegs = self.encode_attr(self.from_img, self.from_parse, self.from_kpt, self.to_kpt, PID)   #PID = [0,4,6,7] # bg, face, arm, leg
            gsegs = self.encode_attr(self.from_img, self.from_parse, self.from_kpt, self.to_kpt, GID)   #GID = [2,5,1,3] # hair, top, bottom, jacket
            #更换某一个衣服0:backgroung 1:pants 2:hair 3:skirt 4:face 5:upper-clothes 6:arm 7:leg
            # #改下装
            bottom = self.encode_single_attr_retain_pose(self.to_img, self.to_parse, self.from_kpt, self.to_kpt, i=1, full=False)
            gsegs[2]=bottom
            # #改上装
            top = self.encode_single_attr_retain_pose(self.to_img, self.to_parse, self.from_kpt, self.to_kpt, i=5, full=False)
            jacket = self.encode_single_attr_retain_pose(self.to_img, self.to_parse, self.from_kpt, self.to_kpt, i=3, full=False)
            gsegs[1] = top
            gsegs[3] = jacket

            self.attn = [b for a,b in gsegs] + [b for a,b in psegs]

            self.fake_B = self.netG(self.to_kpt, psegs, gsegs)
            # 可视化目标骨架
            bone_image_list = []
            for i in range(self.to_cord.shape[0]):
                colors, mask = pose_utils.draw_pose_from_cords(self.to_cord[i].cpu(),
                                                               (256, 256))  # colors  256*176*3
                bone_image_list.append(colors)
            bone_images = np.stack(bone_image_list, axis=0)
            bone_images = torch.tensor(bone_images)  # B*256*176*3
            bone_images = bone_images.permute(0, 3, 1, 2)  # B*3*256*176
            bone_images = (bone_images / 255.0) * 2 - 1
            # 可视化源骨架
            bone_image_list1 = []
            for i in range(self.from_cord.shape[0]):
                colors1, mask1 = pose_utils.draw_pose_from_cords(self.from_cord[i].cpu(),
                                                                 (256, 256))  # colors  256*176*3
                bone_image_list1.append(colors1)
            bone_images1 = np.stack(bone_image_list1, axis=0)
            bone_images1 = torch.tensor(bone_images1)  # B*256*176*3
            bone_images1 = bone_images1.permute(0, 3, 1, 2)  # B*3*256*176
            bone_images1 = (bone_images1 / 255.0) * 2 - 1

            combine = torch.cat([self.from_img[0], bone_images[0].to(self.device), bone_images1[0].to(self.device),self.fake_B[0]], 2).squeeze()
            vis.image((combine.data + 1) / 2.0, win='源到目标', opts={'title': '源到目标', 'update': 'replace'})

        else:
            img = self.to_img
            if self.perturb:
                img = self.perturb_images(img)    #随机mask目标图像

            if self.warmup:
                z = self.netE_attr(img, self.netVGG)
                self.fake_B = self.netG.module.to_rgb(z)

                combine = torch.cat([img[0], self.fake_B[0]], 2).squeeze()
                vis.image((combine.data + 1) / 2.0, win='first_step', opts={'title': 'first_step', 'update': 'replace'})


                return
            else:
                psegs = self.encode_attr(img, self.to_parse, self.to_kpt, self.to_kpt, PID)
                gsegs = self.encode_attr(img, self.to_parse, self.to_kpt, self.to_kpt, GID)
                self.attn = [b for a,b in gsegs] + [b for a,b in psegs]
                self.fake_B = self.netG(self.to_kpt, psegs, gsegs)

                # 可视化目标骨架
                bone_image_list = []
                for i in range(self.to_cord.shape[0]):
                    colors, mask = pose_utils.draw_pose_from_cords(self.to_cord[i].cpu(),
                                                                   (256, 256))  # colors  256*176*3
                    bone_image_list.append(colors)
                bone_images = np.stack(bone_image_list, axis=0)
                bone_images = torch.tensor(bone_images)  # B*256*176*3
                bone_images = bone_images.permute(0, 3, 1, 2)  # B*3*256*176
                bone_images = (bone_images / 255.0) * 2 - 1
                # 可视化源骨架
                bone_image_list1 = []
                for i in range(self.from_cord.shape[0]):
                    colors1, mask1 = pose_utils.draw_pose_from_cords(self.from_cord[i].cpu(),
                                                                     (256, 256))  # colors  256*176*3
                    bone_image_list1.append(colors1)
                bone_images1 = np.stack(bone_image_list1, axis=0)
                bone_images1 = torch.tensor(bone_images1)  # B*256*176*3
                bone_images1 = bone_images1.permute(0, 3, 1, 2)  # B*3*256*176
                bone_images1 = (bone_images1 / 255.0) * 2 - 1

                combine = torch.cat([img[0], bone_images[0].to(self.device),self.fake_B[0]], 2).squeeze()
                vis.image((combine.data + 1) / 2.0, win='目标mask恢复', opts={'title': '目标mask恢复', 'update': 'replace'})

        self.attn = [functions.upsampling(attn, self.to_kpt.size(2), self.to_kpt.size(3)) for attn in self.attn]

    def decode(self, pose, psegs, gsegs):
        return self.netG(pose, psegs, gsegs)

    
    def compute_visuals(self, step, loss_only=False):
        if 'seg' in self.visual_names:
            self.seg = torch.argmax(self.attn, 1).detach()
            self.seg = functions.assign_color(self.seg, self.n_human_parts)
        super().compute_visuals(step, loss_only)
    
    def backward_D(self,total_iters):
        """Calculate GAN loss for the discriminator"""
        # pose 
        self.loss_D = self.compute_D_pose_loss()
        self.loss_D = self.loss_D + self.compute_D_content_loss()

        loss_D_pose_cpu = self.compute_D_pose_loss().cpu().detach().numpy().item()
        vis.line(Y=[loss_D_pose_cpu], X=[total_iters], win='loss_D_pose', update='append',
                 opts={'title': 'loss_D_pose'})
        loss_D_content_cpu = self.compute_D_content_loss().cpu().detach().numpy().item()
        vis.line(Y=[loss_D_content_cpu], X=[total_iters], win='loss_D_content', update='append',
                 opts={'title': 'loss_D_content'})
        loss_D_cpu = self.loss_D.cpu().detach().numpy().item()
        vis.line(Y=[loss_D_cpu], X=[total_iters], win='loss_D', update='append', opts={'title': 'loss_D'})
            

    def backward_G(self,total_iters):
        """Calculate GAN and L1 loss for the generator"""
        # GAN loss 
        fake_AB = torch.cat((self.to_kpt, self.fake_B), 1) 
        pred_fake = self.netD_pose(fake_AB)
        self.loss_G_GAN_pose = self.criterionGAN(pred_fake, True) *  self.loss_coe['GAN']
        self.loss_G = self.loss_G_GAN_pose

        fake_AB = torch.cat((self.to_parse2, self.fake_B), 1)
        pred_fake = self.netD_content(fake_AB)
        self.loss_G_GAN_content = self.criterionGAN(pred_fake, True) * self.loss_coe['GAN']
        self.loss_G = self.loss_G + self.loss_G_GAN_content
        
        fake_B = self.fake_B
        real_B = self.to_img
        # rec, per, style loss
        self.loss_G = self.loss_G + self.compute_rec_loss(fake_B, real_B)
        self.loss_per, self.loss_sty = self.criterionVGG(real_B, fake_B)
        self.loss_per = self.loss_per * self.loss_coe['per']
        self.loss_sty = self.loss_sty * self.loss_coe['sty']
        self.loss_G = self.loss_G + self.loss_per + self.loss_sty

        # additional loss
        self.loss_G = self.loss_G + self.compute_seg_loss()
        self.loss_G = self.loss_G + self.compute_flow_field_loss()

        loss_G_GAN_pose_cpu = self.loss_G_GAN_pose.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_GAN_pose_cpu], X=[total_iters], win='loss_G_GAN_pose', update='append',
                 opts={'title': 'loss_G_GAN_pose'})
        loss_G_GAN_content_cpu = self.loss_G_GAN_content.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_GAN_content_cpu], X=[total_iters], win='loss_G_GAN_content', update='append',
                 opts={'title': 'loss_G_content_pose'})
        loss_G_rec_cpu=self.compute_rec_loss(fake_B, real_B).cpu().detach().numpy().item()
        vis.line(Y=[loss_G_rec_cpu], X=[total_iters], win='loss_G_rec', update='append',
                 opts={'title': 'loss_G_rec'})
        loss_G_per_cpu=self.loss_per.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_per_cpu], X=[total_iters], win='loss_G_per', update='append',
                 opts={'title': 'loss_G_per'})
        loss_G_sty_cpu = self.loss_sty.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_sty_cpu], X=[total_iters], win='loss_G_sty', update='append',
                 opts={'title': 'loss_G_sty'})
        loss_G_seg_cpu=self.compute_seg_loss().cpu().detach().item()
        vis.line(Y=[loss_G_seg_cpu], X=[total_iters], win='loss_G_seg', update='append',
                 opts={'title': 'loss_G_seg'})
        loss_G_flow_field_cpu=self.compute_flow_field_loss()
        vis.line(Y=[loss_G_flow_field_cpu], X=[total_iters], win='loss_G_flow_field', update='append',
                 opts={'title': 'loss_G_flow_field'})


        loss_G_cpu = self.loss_G.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_cpu], X=[total_iters], win='loss_G', update='append', opts={'title': 'loss_G'})

    def compute_seg_loss(self, GARMENTS=GID):
        
        if not self.loss_coe['seg']:
            return 0.0
        
        self.loss_seg = 0.0
        if len(self.attn) == 4:        
            for i in range(len(GARMENTS)):
                target =  (self.to_parse == GARMENTS[i]).unsqueeze(1).float()
                self.loss_seg = self.loss_seg + self.criterionCE(self.attn[i], target) * self.loss_coe['seg']
        else:
            mylist = GID + PID
            for i in range(8):
                target =  (self.to_parse == mylist[i]).unsqueeze(1).float()
                self.loss_seg = self.loss_seg + self.criterionCE(self.attn[i], target) * self.loss_coe['seg']
        return self.loss_seg
    
    def compute_flow_field_loss(self):
        loss = 0.0
        if not self.frozen_flownet:
            self.loss_flow_cor = 0.0
            if self.loss_coe['flow_cor'] > 0:
                self.loss_flow_cor = self.Correctness(self.to_img, self.from_img, self.flow_fields, [2,3])  * self.loss_coe['flow_cor']
                loss = loss + self.loss_flow_cor

            self.loss_flow_reg = 0.0
            if self.loss_coe['flow_reg'] > 0:
                self.loss_flow_reg = self.Regularization(self.flow_fields) * self.loss_coe['flow_reg']
                loss = loss + self.loss_flow_reg
        return loss

    
            
      
        
    