from .dior_model import *
from models.networks.afwm import TVLoss,VGGLoss
# from visdom import Visdom
# vis = Visdom()

class PixcelFlowModel(DIORModel):
    def __init__(self, opt):
        opt.frozen_pixcelflownet = False
        DIORModel.__init__(self, opt)

    def _init_models(self, opt):
        self.model_names += ["PixcelFlow"]
        self.netPixcelFlow = networks.define_tool_networks(tool='pixcelflownet', load_ckpt_path=None,
                                                     gpu_ids=opt.gpu_ids)   #AFWM

    def forward(self):
        self.flow_out=self.netPixcelFlow(self.from_img, self.from_kpt,self.to_img, self.to_kpt)
        self.warped, self.last_flow, _1, _2, self.delta_list, self.x_all, self.delta_x_all, self.delta_y_all = self.flow_out

    def backward_G(self,iters):
        criterionL1 = nn.L1Loss()
        criterionVGG = VGGLoss()
        epsilon = 0.001
        loss_smooth = sum([TVLoss(x) for x in self.delta_list])
        loss_all = 0
        for num in range(4):

            cur_person = F.interpolate(self.from_img, scale_factor=0.5**(3-num), mode='bilinear')
            loss_l1 = criterionL1(self.x_all[num], cur_person.cuda())
            loss_vgg = criterionVGG(self.x_all[num], cur_person.cuda())
            b,c,h,w = self.delta_x_all[num].shape
            loss_flow_x = (self.delta_x_all[num].pow(2)+ epsilon*epsilon).pow(0.45)
            loss_flow_x = torch.sum(loss_flow_x)/(b*c*h*w)
            loss_flow_y = (self.delta_y_all[num].pow(2)+ epsilon*epsilon).pow(0.45)
            loss_flow_y = torch.sum(loss_flow_y)/(b*c*h*w)
            loss_second_smooth = loss_flow_x + loss_flow_y
            loss_all = loss_all + (num+1) * loss_l1 + (num + 1) * 0.2 * loss_vgg + (num + 1) * 6 * loss_second_smooth

        self.loss_G = 0.01 * loss_smooth + loss_all

        loss_l1_cpu = loss_l1.cpu().detach().numpy().item()
        vis.line(Y=[loss_l1_cpu], X=[iters], win='loss_l1', update='append', opts={'title': 'loss_l1'})
        loss_vgg_cpu = loss_vgg.cpu().detach().numpy().item()
        vis.line(Y=[loss_vgg_cpu], X=[iters], win='loss_vgg', update='append', opts={'title': 'loss_vgg'})
        loss_second_smooth_cpu = loss_second_smooth.cpu().detach().numpy().item()
        vis.line(Y=[loss_second_smooth_cpu], X=[iters], win='loss_second_smooth', update='append', opts={'title': 'loss_second_smooth'})
        loss_G_cpu = self.loss_G.cpu().detach().numpy().item()
        vis.line(Y=[loss_G_cpu], X=[iters], win='loss_G', update='append', opts={'title': 'loss_G'})

    # def optimize_parameters(self):
    #     self.forward()                   # compute fake images: G(A)
    #     # update G
    #     self.optimizer_G.zero_grad()        # set G's gradients to zero
    #     self.backward_G()                   # calculate graidents for G
    #     self.loss_G.backward()
    #     self.optimizer_G.step()             # udpate G's weights
    #     self.log_loss_update()

    def optimize_parameters(self,iters):
        self.forward()                   # compute fake images: G(A)
        # update G
        self.optimizer_G.zero_grad()        # set G's gradients to zero
        self.backward_G(iters)                   # calculate graidents for G
        self.loss_G.backward()
        self.optimizer_G.step()             # udpate G's weights
        self.log_loss_update()

