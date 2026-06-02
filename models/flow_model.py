from .dior_model import *
from utils.util import StoreList, StoreDictKeyPair
from models.networks.block_extractor.block_extractor import BlockExtractor
from visdom import Visdom
vis = Visdom(env='train_flownet_addbone')

class FlowModel(DIORModel):
    def __init__(self, opt):
        opt.frozen_flownet = False
        DIORModel.__init__(self, opt)
        self.netE_opt = opt.netE
        self.visual_names = ['from_img', 'to_img', 'fake_B']

    def _init_models(self, opt):
        self.model_names += ["Flow"]
        self.netFlow = networks.define_tool_networks(tool='flownet', load_ckpt_path=opt.flownet_path, gpu_ids=opt.gpu_ids)
        self.extractor = BlockExtractor(kernel_size=1)
         

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        self.flow_fields, _ = self.netFlow(self.from_img, torch.cat((self.from_kpt,self.from_bone),1), torch.cat((self.to_kpt,self.to_bone),1))       #
        _, _, H, W = self.flow_fields[-1].size()
        from_img = F.interpolate(self.from_img, (H,W))
        self.fake_B = self.extractor(from_img, self.flow_fields[-1])
        _, _, H, W = self.to_img.size()
        self.fake_B = F.interpolate(self.fake_B, (H,W))

        self.fake_B1 = self.visi(self.flow_fields[-1])
        _, _, H, W = self.to_img.size()
        self.fake_B1 = F.interpolate(self.fake_B1, (H, W))


        #可视化
        #可视化目标骨架
        bone_image_list = []
        for i in range(self.to_cord.shape[0]):
            colors, mask = pose_utils.draw_pose_from_cords(self.to_cord[i].cpu(), (256, 256))  # colors  256*176*3
            bone_image_list.append(colors)
        bone_images = np.stack(bone_image_list, axis=0)
        bone_images = torch.tensor(bone_images)  # B*256*176*3
        bone_images = bone_images.permute(0, 3, 1, 2)  # B*3*256*176
        bone_images = (bone_images / 255.0) * 2 - 1
        # 可视化源骨架
        bone_image_list1 = []
        for i in range(self.from_cord.shape[0]):
            colors1, mask1 = pose_utils.draw_pose_from_cords(self.from_cord[i].cpu(), (256, 256))  # colors  256*176*3
            bone_image_list1.append(colors1)
        bone_images1 = np.stack(bone_image_list1, axis=0)
        bone_images1 = torch.tensor(bone_images1)  # B*256*176*3
        bone_images1 = bone_images1.permute(0, 3, 1, 2)  # B*3*256*176
        bone_images1 = (bone_images1 / 255.0) * 2 - 1
        combine = torch.cat([self.from_img[0], bone_images1[0].to(self.device),bone_images[0].to(self.device),self.fake_B[0],self.fake_B1[0]], 2)
        vis.image((combine.data + 1) / 2.0, win='combine', opts={'title': 'combine', 'update': 'replace'})



    def visi(self, flow_field):
        [b, _, h, w] = flow_field.size()

        source_copy = torch.nn.functional.interpolate(self.from_img, (h, w))

        x = torch.arange(w).view(1, -1).expand(h, -1).float()
        y = torch.arange(h).view(-1, 1).expand(-1, w).float()
        x = 2 * x / (w - 1) - 1
        y = 2 * y / (h - 1) - 1
        grid = torch.stack([x, y], dim=0).float().cuda()
        grid = grid.unsqueeze(0).expand(b, -1, -1, -1)
        flow_x = (2 * flow_field[:, 0, :, :] / (w - 1)).view(b, 1, h, w)
        flow_y = (2 * flow_field[:, 1, :, :] / (h - 1)).view(b, 1, h, w)
        flow = torch.cat((flow_x, flow_y), 1)

        grid = (grid + flow).permute(0, 2, 3, 1)
        warp = torch.nn.functional.grid_sample(source_copy, grid)
        return warp



        
    def backward_G(self,total_iters):
        self.loss_G = 0
        flow_feilds = self.flow_fields
        self.loss_flow_cor = 0.0
        if self.loss_coe['flow_cor'] > 0:
            self.loss_flow_cor = self.Correctness(self.to_img, self.from_img, flow_feilds, [2,3])  * self.loss_coe['flow_cor']
            self.loss_G = self.loss_G + self.loss_flow_cor

        loss_flow_cor_cpu = self.loss_flow_cor.cpu().detach().numpy().item()
        vis.line(Y=[loss_flow_cor_cpu], X=[total_iters], win='loss_flow_cor_cpu', update='append', opts={'title': 'loss_flow_cor_cpu'})

        self.loss_flow_reg = 0.0
        if self.loss_coe['flow_reg'] > 0:
            # import pdb; pdb.set_trace()
            self.loss_flow_reg = self.Regularization(flow_feilds) * self.loss_coe['flow_reg']
            self.loss_G = self.loss_G + self.loss_flow_reg

        loss_flow_reg_cpu = self.loss_flow_reg.cpu().detach().numpy().item()
        vis.line(Y=[loss_flow_reg_cpu], X=[total_iters], win='loss_flow_reg_cpu', update='append',opts={'title': 'loss_flow_reg_cpu'})

        loss_G_cpu = self.loss_G.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_cpu], X=[total_iters], win='loss_G_cpu', update='append',opts={'title': 'loss_G_cpu'})

    def optimize_parameters(self,total_iters):
        self.forward()                   # compute fake images: G(A)
        # update G
        self.optimizer_G.zero_grad()        # set G's gradients to zero
        self.backward_G(total_iters)                   # calculate graidents for G
        self.loss_G.backward()
        self.optimizer_G.step()             # udpate G's weights
        self.log_loss_update()
    