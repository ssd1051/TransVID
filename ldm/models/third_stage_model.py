import torch
import pytorch_lightning as pl
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
from functools import partial
from packaging import version
from ldm.modules.ema import LitEma
from contextlib import contextmanager
from ldm.modules.diffusionmodules.model import *

from ldm.util import instantiate_from_config

from ldm.modules.losses.vqperceptual import TestAutoencoder
from ldm.models.diffusion.dpm_solver_for_train.sampler import DPMSolverSampler
from ldm.modules.diffusionmodules.util import make_beta_schedule, extract_into_tensor, noise_like



class FrequencyEnhanceModel(pl.LightningModule):
    def __init__(self,
                 ldmconfig,
                 feconfig,
                 ffconfig,
                 ldm_ckpt_dir, # this is ckpt for ldm model
                 lossconfig,
                 ckpt_path=None, # this is ckpt for frequency enhance model!!
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 batch_resize_range=None,
                 scheduler_config=None,
                 lr_g_factor=1.0,
                 use_ema=False,
                 dpm_steps=25 # its ONLY for dpm sampler
                 ):
        super().__init__()
        self.image_key = image_key # 'image'

        ######## here to initialize ldm model ######
        self.ldm_model = instantiate_from_config(ldmconfig)
        self.ldm_model.load_state_dict(torch.load(ldm_ckpt_dir)['state_dict'])
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.ldm_model = self.ldm_model.to(device)
        self.ldm_model= self.ldm_model.eval()
        for p in self.ldm_model.parameters():
            p.requires_grad = False # frozen all params from diffusion model
        ############## end initialize ##############

        ######## here to initialize loss calculator ######
        self.loss = instantiate_from_config(lossconfig)
        ############## end initialize ##############

        ######## here to initialize frequency enhance model ######
        self.freq_encoder = instantiate_from_config(feconfig)
        ############## end initialize ##############

        ######## here to initialize frequency fusion model ######
        self.freq_fusion = instantiate_from_config(ffconfig)
        ############## end initialize ##############

        ######## here to initialize dpm sampler ######
        sampler = DPMSolverSampler(self.ldm_model)
        self.sample_func = partial(sampler.sample, S=dpm_steps, eta=1.0, verbose=False)
        ############## end initialize ##############

        self.test_print = TestAutoencoder()
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor
        self.batch_resize_range = batch_resize_range
        if self.batch_resize_range is not None:
            print(f"{self.__class__.__name__}: Using per-batch resizing in range {batch_resize_range}.")

        self.use_ema = use_ema
        if self.use_ema:
            self.model_ema = LitEma(self)
            print(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.scheduler_config = scheduler_config
        self.lr_g_factor = lr_g_factor
        self.h0 = None
        self.w0 = None
        self.h_padded = None
        self.w_padded = None
        self.pad_h = 0
        self.pad_w = 0
    
    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.parameters())
            self.model_ema.copy_to(self)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self)

    def frequency_encode(self, x):
        return self.freq_encoder(x)
    
    def ldm_inference(self, prev_prev_frame, prev_frame, next_frame, next_next_frame):
        # form condition tensor and define shape of latent rep
        xc = {'prev_frame': prev_frame, 'next_frame': next_frame}
        xc_ = {'prev_prev_frame': prev_prev_frame, 'prev_frame': prev_frame, 'next_frame': next_frame, 'next_next_frame': next_next_frame}
        c, phi_prev_list, phi_next_list = self.ldm_model.get_learned_conditioning(xc_)

        shape = (self.ldm_model.channels, c.shape[2], c.shape[3], c.shape[4])
        # run sampling and get denoised latent rep
        out = self.sample_func(conditioning=c, batch_size=c.shape[0], shape=shape, x_T=None)
        if isinstance(out, tuple): # using ddim
            out = out[0]
        # reconstruct interpolated frame from latent
        out = self.ldm_model.decode_first_stage(out, xc, phi_prev_list, phi_next_list)
        return out

    def forward(self, prev_prev_frame, prev_frame, next_frame, next_next_frame):
        freq_code_prev = self.frequency_encode(prev_frame) # for shortcut frequency enhancing
        freq_code_next = self.frequency_encode(next_frame) # for shortcut frequency enhancing
        freq_code = torch.cat([freq_code_prev, freq_code_next], dim=1)
        mea_pred = self.ldm_inference(prev_prev_frame, prev_frame, next_frame, next_next_frame)
        dec = self.freq_fusion(mea_pred, freq_code) # fusion the features in frequency domain
        return dec, mea_pred

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        # x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
        x = x.to(memory_format=torch.contiguous_format).float()
        if self.batch_resize_range is not None:
            lower_size = self.batch_resize_range[0]
            upper_size = self.batch_resize_range[1]
            if self.global_step <= 4:
                # do the first few batches with max size to avoid later oom
                new_resize = upper_size
            else:
                new_resize = np.random.choice(np.arange(lower_size, upper_size+16, 16))
            if new_resize != x.shape[2]:
                x = F.interpolate(x, size=new_resize, mode="bicubic")
            x = x.detach()
        return x

    def training_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        x_prev = self.get_input(batch, 'prev_frame')
        x_next = self.get_input(batch, 'next_frame')
        x_prev_prev = self.get_input(batch, 'prev_prev_frame')
        x_next_next = self.get_input(batch, 'next_next_frame')
        x_img_gt = self.get_input(batch, 'FI_img_gt')
        x_dep_gt = self.get_input(batch, 'FI_dep_gt')
        xrec, mea_pred = self(x_prev_prev, x_prev, x_next, x_next_next) 

        # if optimizer_idx == 0:
            # autoencode
        aeloss, log_dict_ae = self.loss(x, xrec, mea_pred, 0, self.global_step,
                                         img_gt=x_img_gt, dep_gt=x_dep_gt, split="train")
        

        self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        return aeloss

    def validation_step(self, batch, batch_idx):
        log_dict = self._validation_step(batch, batch_idx)
        with self.ema_scope():
            log_dict_ema = self._validation_step(batch, batch_idx, suffix="_ema")
        return log_dict

    def _validation_step(self, batch, batch_idx, suffix=""):
        x = self.get_input(batch, self.image_key)
        x_prev = self.get_input(batch, 'prev_frame')
        x_next = self.get_input(batch, 'next_frame')
        x_prev_prev = self.get_input(batch, 'prev_prev_frame')
        x_next_next = self.get_input(batch, 'next_next_frame')
        x_img_gt = self.get_input(batch, 'FI_img_gt')
        x_dep_gt = self.get_input(batch, 'FI_dep_gt')
        xrec, mea_pred = self(x_prev_prev, x_prev, x_next, x_next_next) 
        aeloss, log_dict_ae = self.loss(x, xrec, mea_pred, 0,
                                        self.global_step,
                                        img_gt=x_img_gt, dep_gt=x_dep_gt,
                                        split="val"+suffix,
                                        )

        # discloss, log_dict_disc = self.loss(qloss, x, xrec, 1,
        #                                     self.global_step,
        #                                     last_layer=self.get_last_layer(),
        #                                     split="val"+suffix,
        #                                     )
        rec_loss = log_dict_ae[f"val{suffix}/rec_loss"]
        self.log(f"val{suffix}/rec_loss", rec_loss,
                   prog_bar=True, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log(f"val{suffix}/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        if version.parse(pl.__version__) >= version.parse('1.4.0'):
            del log_dict_ae[f"val{suffix}/rec_loss"]
        self.log_dict(log_dict_ae)
        # self.log_dict(log_dict_disc)
        return self.log_dict

    
    def test_step(self, batch, batch_idx):
        log_dict = self._test_step(batch, batch_idx)
        # with self.ema_scope():
        #     log_dict_ema = self._test_step(batch, batch_idx, suffix="_self")
        return 0

    def _test_step(self, batch, batch_idx, suffix=""):
        x = self.get_input(batch, self.image_key)
        x_prev = self.get_input(batch, 'prev_frame')
        x_next = self.get_input(batch, 'next_frame')
        x_prev_prev = self.get_input(batch, 'prev_prev_frame')
        x_next_next = self.get_input(batch, 'next_next_frame')
        x_img_gt = self.get_input(batch, 'FI_img_gt')
        x_dep_gt = self.get_input(batch, 'FI_dep_gt')
        # x_dep_gt = self.get_input(batch, 'FI_dep_gt')
        xrec, _ = self(x_prev_prev, x_prev, x_next, x_next_next) 
        aeloss = self.test_print(x, xrec, x_prev, x_next, x_img_gt)

        # discloss, log_dict_disc = self.loss(qloss, x, xrec, 1,
        #                                     self.global_step,
        #                                     last_layer=self.get_last_layer(),
        #                                     split="val"+suffix,
        #                                     )
        # self.log_dict(log_dict_disc)
        return 0

    def configure_optimizers(self):
        # lr_d = self.learning_rate
        lr_g = self.lr_g_factor*self.learning_rate
        # print("lr_d", lr_d)
        print("lr_g", lr_g)
        opt_ae = torch.optim.Adam(list(self.freq_encoder.parameters())+
                                  list(self.freq_fusion.parameters()),
                                  lr=lr_g, betas=(0.5, 0.9))
        # opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
        #                             lr=lr_d, betas=(0.5, 0.9))

        if self.scheduler_config is not None:
            scheduler = instantiate_from_config(self.scheduler_config)

            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    'scheduler': LambdaLR(opt_ae, lr_lambda=scheduler.schedule),
                    'interval': 'epoch',
                    'frequency': 1
                },
                # {
                #     'scheduler': LambdaLR(opt_disc, lr_lambda=scheduler.schedule),
                #     'interval': 'step',
                #     'frequency': 1
                # },
            ]
            return [opt_ae], scheduler
        return [opt_ae], []


    def log_images(self, batch, only_inputs=False, plot_ema=False, **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x_prev = self.get_input(batch, 'prev_frame')
        x_next = self.get_input(batch, 'next_frame')
        x = x.to(self.device)
        if only_inputs:
            log["inputs"] = x
            return log
        xrec, _ = self(x, x_prev, x_next)
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        log["inputs"] = x
        log["reconstructions"] = xrec
        if plot_ema:
            with self.ema_scope():
                xrec_ema, _ = self(x, x_prev, x_next)
                if x.shape[1] > 3: xrec_ema = self.to_rgb(xrec_ema)
                log["reconstructions_ema"] = xrec_ema
        return log

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x