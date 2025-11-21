import os
import re
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import glob
import cv2
import scipy.io as sio
import numpy as np
import torch.nn.functional as F

class NLOSPoissonNoise:

    def __init__(self, background=0.1529):
        self.rate = background

    def __call__(self, x):
        if self.rate == 0:
            return x
        else:
            rate = self.rate
            poisson = torch.distributions.Poisson(rate)
            # raw + background noise
            x += poisson.sample(x.shape)
            return x

    def __repr__(self):
        return 'Introduce shot noise and background noise to raw histograms'

class NLOSDataset(Dataset):
    def __init__(self, 
                data_root, 
                mode="train", 
                interFrames=3, 
                n_inputs=4, 
                ds=1,  # temporal down-sampling factor
                clip=512,  # time range of histograms
                size=256,  # measurement size (unit: px)
                scale=1,  # scaling factor (float or float tuple)
                background=0,  # background noise rate (float or float tuple)
                target_size=256,  # target image size (unit: px)
                target_noise=0,  # standard deviation of target image noise
                color='gray',  # color channel(s) of target image
                sp_ds=0,  # spatial resolution downsample,
                mask=False,
                is_16x16=False):
        super().__init__()

        self.interFrames = interFrames
        self.n_inputs = n_inputs
        self.setLength = (n_inputs - 1) * (interFrames + 1) + 1 
        self.data_root = os.path.join(data_root, mode)
        self.target_size = target_size
        self.ds = ds
        self.clip = clip
        self.size = size  # actually never used
        self.sp_ds = sp_ds
        self.mask = mask
        self.color = color
        self.is_16x16 = is_16x16

        video_dirs = glob.glob(os.path.join(data_root, "*"))
        video_dirs = sorted(video_dirs)

        if mode == "train":
            self.video_dirs = video_dirs[:500]
        else:
            self.video_dirs = video_dirs[500:]

        self.file_list = []

        for video_dir in self.video_dirs:
            frame_dirs = sorted(glob.glob(os.path.join(video_dir, "frames_*")))
            frames = []
            for frame_dir in frame_dirs:
                confocal_path = os.path.join(frame_dir, 'confocal-0.png')
                video_path = os.path.join(frame_dir, 'video-confocalspadN-gray-full.mp4')
                depth_path = os.path.join(frame_dir, 'depth-0.png')
                
                frame_dict = {
                    'intensity': confocal_path,
                    'measurement': video_path,
                    'depth': depth_path
                }
                frames.append(frame_dict)
            n_sets = (len(frames) - self.setLength) // (interFrames + 1) + 1
            video_inputs = [
                frames[(interFrames + 1) * i:(interFrames + 1) * i + self.setLength] for i in range(n_sets)
            ]
            self.file_list.extend(video_inputs)

        self.transforms = transforms.Compose([
            transforms.ToTensor()
        ])

    def _load_meas(self, path):
        ext = path.split('.')[-1]
        assert ext in ('mat', 'hdr', 'mp4')
        try:
            if ext == 'mat':
                x = sio.loadmat(path, verify_compressed_data_integrity=False)['data']
            elif ext == 'hdr':
                x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
                x = x.reshape(-1, x.shape[1], x.shape[1], 1)
                raw = x.transpose(3, 0, 1, 2)
            else:
                cap = cv2.VideoCapture(path)
                assert cap.isOpened()
                ims = []
                while cap.isOpened():
                    ret, frame = cap.read()
                    if ret:
                        ims.append(frame)
                    else:
                        break
                cap.release()
                raw = np.array(ims, dtype=np.float32) / 255.0
                raw = raw.transpose(3, 0, 1, 2)

                raw = (raw[:,:,::2,:] + raw[:,:,1::2,:])    
                raw = (raw[:,:,:,::2] + raw[:,:,:,1::2])
                # raw = (raw[:,:,::2,:] + raw[:,:,1::2,:])
                # raw = (raw[:,:,:,::2] + raw[:,:,:,1::2])

            if raw.ndim == 3:
                raw = raw[None]

            # temporal down-sampling
            if self.ds > 1:
                c, t, h, w = raw.shape
                assert t % self.ds == 0
                raw = raw.reshape(c, t // self.ds, self.ds, h, w)
                raw = raw.sum(axis=2)

            # clip temporal range
            raw = raw[:, :self.clip]
            if raw.shape[0] == 3:
                if self.color == 'gray':
                    raw = 0.299 * raw[0:1] + 0.587 * raw[1:2] + 0.114 * raw[2:3]
                elif self.color == 'r':
                    raw = raw[0:1]
                elif self.color == 'g':
                    raw = raw[1:2]
                elif self.color == 'b':
                    raw = raw[2:3]
            else:
                if self.color == 'rgb':
                    raw = np.tile(raw, [3, 1, 1, 1])

            if self.sp_ds >= 1: 
                # print('yes')
                raw = torch.from_numpy(raw.astype(np.float32))

                if self.is_16x16:
                    raw = raw[:, :, self.sp_ds//2::self.sp_ds, self.sp_ds//2::self.sp_ds]
                    x = raw.detach().clone()
                    raw_interp = raw.detach().clone()

                else:
                    mask = torch.zeros_like(raw)

                    mask[:, :, self.sp_ds//2::self.sp_ds, self.sp_ds//2::self.sp_ds] = 1

                    x = raw * mask
                    
                    c, t, h, w = raw.shape

                    raw_interp = raw
            else:
                raw = torch.from_numpy(raw.astype(np.float32))
                raw_interp = raw.clone().detach()
                x = raw.clone().detach()
        except Exception as e:
            raise ValueError(f"Measurement loading failed: {path}, {e}")

        # x: low resolution measurement | raw: full resolution measurement | raw_interp: low resolution with interpolation
        return x, raw, raw_interp

    def _load_image(self, path):
        ext = path.split('.')[-1]
        assert ext in ('mat', 'hdr', 'png', 'jpg', 'jpeg')
        try:
            if ext == 'mat':
                x = sio.loadmat(
                    path, verify_compressed_data_integrity=False
                )['data']
            else:
                x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                # x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
                if ext == 'hdr':
                    x = x.reshape( x.shape[1], x.shape[1], 1)   #  256 256 1 1 
                    x = x.reshape( x.shape[1], x.shape[1], 1, 1)   #  128 128 1 1 
                    x = x / np.max(x)
                else:
                    x = x / 255
                x = cv2.resize(x,(self.target_size,self.target_size))
        except:
            raise ValueError('image loading failed: {:s}'.format(path))

        x = x.reshape(x.shape[0], x.shape[1], 1, 1)
        x = torch.from_numpy(x.astype(np.float32))              # (h, w, v, 1/3)       #  256 256 1 1
        x = x.permute(2, 3, 0, 1)                               # (v, 1/3, h, w)       #  1  1  256 256 
        # if self.target_noise > 0:
        #     x += torch.randn_like(x) * self.target_noise
        #     x = torch.clamp(x, min=0)
        return x

    def _load_depth(self, path):
        ext = path.split('.')[-1]
        assert ext in ('mat', 'hdr', 'png')
        try:
            if ext == 'mat':
                x = sio.loadmat(path, verify_compressed_data_integrity=False)['data']
            else:
                x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                # x = x[..., 0]
                
                x = x.clip(0, 1)
            x = cv2.resize(x, (self.target_size, self.target_size))
        except Exception as e:
            raise ValueError(f"Depth loading failed: {path}, {e}")
        x = x.reshape(x.shape[0], x.shape[1], 1, 1)
        x = x.transpose(2, 3, 0, 1)
        x = torch.from_numpy(x.astype(np.float32))

        return x[0]

    def __getitem__(self, idx):
        frame_dicts = self.file_list[idx]

        pick_idxs = list(range(0, self.setLength, self.interFrames + 1))
        rem = self.interFrames % 2
        gt_idx = list(range(self.setLength // 2 - self.interFrames // 2, 
                            self.setLength // 2 + self.interFrames // 2 + rem)) 

        input_dicts = [frame_dicts[i] for i in pick_idxs]
        gt_dicts = [frame_dicts[i] for i in gt_idx]

        gt_images = [self._load_image(d['intensity']) for d in gt_dicts]
        gt_input_images = [self._load_image(d['intensity']) for d in input_dicts]

        input_meas_ = [self._load_meas(d['measurement']) for d in input_dicts]
        input_meas = [d[0] for d in input_meas_]

        input_meas_raw = [d[1] for d in input_meas_]
        gt_meas_raw = [self._load_meas(d['measurement'])[1] for d in gt_dicts]
        gt_meas_padding = [self._load_meas(d['measurement'])[0] for d in gt_dicts]

        input_meas_raw_interp = [d[2] for d in input_meas_]

        gt_depth = [self._load_depth(d['depth']).unsqueeze(0) for d in gt_dicts]

        # input_images = torch.stack(input_images, dim=1).squeeze(0)
        gt_images = torch.stack(gt_images, dim=1).squeeze(0)
        # input_depth = torch.stack(input_depth, dim=1).squeeze(0)
        gt_depth = torch.stack(gt_depth, dim=1).squeeze(0)
        input_meas = torch.stack(input_meas, dim=0)
        gt_meas_raw = torch.stack(gt_meas_raw, dim=0)
        gt_meas_padding = torch.stack(gt_meas_padding, dim=0)
        gt_input_images = torch.stack(gt_input_images, dim=0)
        input_meas_raw = torch.stack(input_meas_raw, dim=0)
        input_meas_raw_interp = torch.stack(input_meas_raw_interp, dim=0)

        if self.n_inputs == 4:
            return {'image': gt_meas_raw.squeeze(0), 'image_padding': gt_meas_padding.squeeze(0), 'prev_frame': input_meas_raw[1:2].squeeze(0), 'next_frame': input_meas_raw[2:3].squeeze(0),'prev_prev_frame': input_meas_raw[0:1].squeeze(0), 'next_next_frame': input_meas_raw[3:].squeeze(0),  'prev_prev_frame_padding': input_meas[0:1].squeeze(0), 'prev_frame_padding': input_meas[1:2].squeeze(0), 
                'next_frame_padding': input_meas[2:3].squeeze(0), 'next_next_frame_padding': input_meas[3:].squeeze(0), 'FI_img_gt': gt_images.squeeze(0), 'FI_dep_gt': gt_depth.squeeze(0), 'input_img_gt_prev': gt_input_images[1:2].squeeze(0), 'input_img_gt_next': gt_input_images[2:3].squeeze(0), 'input_interp': input_meas_raw_interp.squeeze(0)}
        else:
            return {'image': gt_meas_raw.squeeze(0), 'prev_frame': input_meas_raw[0:1].squeeze(0), 'next_frame': input_meas_raw[1:2].squeeze(0), 'prev_frame_padding': input_meas[0:1].squeeze(0), 
                'next_frame_padding': input_meas[1:2].squeeze(0), 'FI_img_gt': gt_images.squeeze(0), 'FI_dep_gt': gt_depth.squeeze(0), 'input_interp': input_meas_raw_interp.squeeze(0)}

    def __len__(self):
        return len(self.file_list)

def get_loader(data_root, batch_size, shuffle, num_workers, for_train=True, interFrames=1, n_inputs=4, ds=1, clip=512, 
                size=256, scale=1, background=[0.05, 2], target_size=256, target_noise=0.00, color='gray', sp_ds=1, mask=False):
    if for_train:
        mode = "train"
    else:
        mode = "test"

    dataset = NLOSDataset(data_root, mode, interFrames=interFrames, n_inputs=n_inputs, ds=ds, clip=clip, size=size, scale=scale, background=background,
                            target_size=target_size, target_noise=target_noise, color=color, sp_ds=sp_ds, mask=mask)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)

if __name__ == "__main__":
    dataset = NLOSDataset("/data1/sdsun/dataset/NLOS/Complicate/0", mode="train", interFrames=1, n_inputs=4)

    print(f"Dataset size: {len(dataset)}")

    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)
    for images, gt_images, input_meas, gt_meas, input_depth, gt_depth in dataloader:
        print(f"Input image batch shape: {len(images)}, GT image batch shape: {len(gt_images)}")
        print(f"Input meas batch shape: {len(input_meas)}, GT meas batch shape: {len(gt_meas)}")
        print(f"Input depth batch shape: {len(input_depth)}, GT depth batch shape: {len(gt_depth)}")
        break
