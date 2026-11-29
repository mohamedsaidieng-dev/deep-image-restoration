import numpy as np
import torch
from torch import nn
from scipy.ndimage import gaussian_filter, median_filter, sobel
from scipy.signal import wiener
from skimage.restoration import denoise_nl_means
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def make_data(n, seed, sigma=None):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:64,:64]
    clean, noisy = [], []
    for _ in range(n):
        x = np.full((64,64), rng.uniform(.1,.3))
        for j in range(rng.integers(4,12)):
            a,b = rng.uniform(0,64,2)
            r,s = rng.uniform(3,15,2)
            mask = ((xx-a)/r)**2+((yy-b)/s)**2 < 1
            x[mask] = rng.uniform(.2,.85)
        x += .05*np.sin(xx*rng.uniform(.1,.8)+yy*rng.uniform(.1,.8))
        x = np.clip(x,0,1).astype(np.float32)
        level = rng.choice([15,25,50]) if sigma is None else sigma
        y = np.clip(x+rng.normal(0,level/255,x.shape),0,1).astype(np.float32)
        clean.append(x); noisy.append(y)
    return torch.tensor(np.stack(noisy))[:,None], torch.tensor(np.stack(clean))[:,None]

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())

class DnCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[nn.Conv2d(1,32,3,padding=1),nn.ReLU()]
        for _ in range(5):
            layers += [nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU()]
        self.net=nn.Sequential(*layers,nn.Conv2d(32,1,3,padding=1))
    def forward(self,x):
        return x-self.net(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(1,16); self.b=block(16,32); self.c=block(32,64)
        self.pool=nn.MaxPool2d(2)
        self.u=nn.ConvTranspose2d(64,32,2,2); self.v=nn.ConvTranspose2d(32,16,2,2)
        self.d=block(64,32); self.e=block(32,16); self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.a(x); b=self.b(self.pool(a)); c=self.c(self.pool(b))
        d=self.d(torch.cat([self.u(c),b],1))
        return self.out(self.e(torch.cat([self.v(d),a],1)))

def baselines(x, sigma):
    x=np.asarray(x)
    with np.errstate(divide='ignore',invalid='ignore'):
        w=wiener(x,(3,3),noise=(sigma/255)**2)
    return {'Noisy':x,'Gaussian':gaussian_filter(x,1),'Median':median_filter(x,3),
            'Wiener':np.clip(np.nan_to_num(w),0,1),
            'NLM':denoise_nl_means(x,h=.8*sigma/255,sigma=sigma/255,fast_mode=True,patch_size=5,patch_distance=6,channel_axis=None)}

def metrics(x,y):
    y=np.clip(y,0,1)
    grad=lambda a: np.hypot(sobel(a,axis=0),sobel(a,axis=1))
    return dict(psnr=peak_signal_noise_ratio(x,y,data_range=1),ssim=structural_similarity(x,y,data_range=1),
                rmse=np.sqrt(np.mean((x-y)**2)),gradient_mae=np.mean(np.abs(grad(x)-grad(y))))
