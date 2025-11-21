import argparse
import os
import torch
from functools import partial
from omegaconf import OmegaConf
from main import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler, DDIMSamplerUnetV1
# from ldm.models.diffusion.dpm_solver_pytorch import DPM_Solver, NoiseScheduleVP, model_wrapper
from ldm.models.diffusion.dpm_solver.sampler import DPMSolverSampler
from ldm.modules.diffusionmodules.util import make_beta_schedule, extract_into_tensor, noise_like

from ldm.data import testsets
import random
import numpy as np


parser = argparse.ArgumentParser(description='Frame Interpolation Evaluation')

parser.add_argument('--config', type=str, default=None)
parser.add_argument('--ckpt', type=str, default=None)
parser.add_argument('--dataset', type=str, default='Middlebury_others')
parser.add_argument('--metrics', nargs='+', type=str, default=['PSNR', 'SSIM', 'LPIPS'])
parser.add_argument('--data_dir', type=str, default='D:\\')
parser.add_argument('--out_dir', type=str, default='eval_results')
parser.add_argument('--resume', dest='resume', default=False, action='store_true')

# sampler args
parser.add_argument('--use_ddim', dest='use_ddim', default=False, action='store_true')
parser.add_argument('--use_ddim_unet_v1', dest='use_ddim_unet_v1', default=False, action='store_true')
parser.add_argument('--use_dpm', dest='use_dpm', default=False, action='store_true')
parser.add_argument('--ddim_eta', type=float, default=1.0)
parser.add_argument('--ddim_steps', type=int, default=200)
parser.add_argument('--seed', type=int, default=3407, help='Random seed for reproducibility')

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] Global seed set to {seed}")

def main():

    args = parser.parse_args()
    seed_everything(args.seed)
    
    # initialise model
    config = OmegaConf.load(args.config)
    model = instantiate_from_config(config.model)
    model.load_state_dict(torch.load(args.ckpt)['state_dict'], strict=False)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    model = model.eval()
    print('Model loaded successfully')

    # set up sampler
    if args.use_ddim:
        ddim = DDIMSampler(model)
        sample_func = partial(ddim.sample, S=args.ddim_steps, eta=args.ddim_eta, verbose=False)
    elif args.use_dpm:
        ## using beta scheduler in training process under the ddpm sampler
        # betas = make_beta_schedule(beta_schedule="linear", timesteps=1000, linear_start=0.0015, linear_end=0.0195, cosine_s=8e-3)

        sampler = DPMSolverSampler(model)
        sample_func = partial(sampler.sample, S=args.ddim_steps, eta=args.ddim_eta, verbose=False)
    elif args.use_ddim_unet_v1:
        ddim = DDIMSamplerUnetV1(model)
        sample_func = partial(ddim.sample, S=args.ddim_steps, eta=args.ddim_eta, verbose=False)
    else:
        sample_func = partial(model.sample_ddpm, return_intermediates=False, verbose=False)

    # setup output dirs
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    # initialise test set
    print('Testing on dataset: ', args.dataset)
    test_dir = os.path.join(args.out_dir, args.dataset)
    if args.dataset.split('_')[0] in ['VFITex', 'Ucf101', 'Davis90']:
        db_folder = args.dataset.split('_')[0].lower()
    else:
        db_folder = args.dataset.lower()
    test_db = getattr(testsets, args.dataset)(os.path.join(args.data_dir))
    if not os.path.exists(test_dir):
        os.mkdir(test_dir)
    test_db.eval(model, sample_func, metrics=args.metrics, output_dir=test_dir, resume=args.resume)



if __name__ == '__main__':
    main()