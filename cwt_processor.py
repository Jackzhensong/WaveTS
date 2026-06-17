import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


class CWT_Processor(nn.Module):
    def __init__(self, band: np.ndarray, tr: float, wavelet: str):
        super().__init__()
        self.wavelet = wavelet
        self.tr = tr
        fs = 1.0 / tr
        freq = np.asarray(band, dtype=np.float32) / fs
        scales = pywt.frequency2scale(wavelet, freq).astype(np.float32)
        self.register_buffer("scales", torch.from_numpy(scales), persistent=False)
        self._kernel_cache = {}

    def _wavelet_fn(self, t):
        if self.wavelet == "morl":
            return torch.exp(-0.5 * t.square()) * torch.cos(5.0 * t)
        if self.wavelet == "mexh":
            coef = 2.0 / (np.sqrt(3.0) * np.pi ** 0.25)
            return coef * (1.0 - t.square()) * torch.exp(-0.5 * t.square())
        if self.wavelet == "gaus1":
            return -t * torch.exp(-0.5 * t**2)
        if self.wavelet == "shan0.1-0.05":
            sinc = torch.sinc(t / np.pi)  # sinc(x) = sin(pi*x) / (pi*x)

            # Applying a Hamming window to limit the infinite support of the sinc function
            window = torch.hamming_window(t.size(-1), periodic=False, dtype=t.dtype, device=t.device)
            # Shannon wavelet is the product of the sinc function and the window
            return sinc * window
        raise ValueError(f"Unsupported wavelet for torch CWT: {self.wavelet}")

    def _build_kernels(self, signal_length, device, dtype):
        cache_key = (signal_length, device.type, device.index, dtype)
        if cache_key in self._kernel_cache:
            return self._kernel_cache[cache_key]

        max_scale = float(self.scales.max().item())
        radius = max(1, min(signal_length // 2, int(np.ceil(8.0 * max_scale))))
        time = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        kernels = []
        for scale in self.scales.to(device=device, dtype=dtype):
            scaled_time = time / scale.clamp_min(torch.finfo(dtype).eps)
            kernel = self._wavelet_fn(scaled_time) / torch.sqrt(scale.clamp_min(torch.finfo(dtype).eps))
            kernel = kernel - kernel.mean()
            kernel = kernel / kernel.norm(p=2).clamp_min(torch.finfo(dtype).eps)
            kernels.append(kernel)

        kernels = torch.stack(kernels, dim=0).unsqueeze(1)
        self._kernel_cache[cache_key] = kernels
        return kernels

    def forward(self, ts):  # [bz, N, T]
        batch_size, roi_count, signal_length = ts.shape
        kernels = self._build_kernels(signal_length, ts.device, ts.dtype)

        ts = ts.reshape(batch_size * roi_count, 1, signal_length)
        cwt_data = F.conv1d(ts, kernels, padding=kernels.shape[-1] // 2)
        cwt_data = cwt_data.view(batch_size, roi_count, kernels.shape[0], signal_length)
        return cwt_data.permute(2, 0, 1, 3).contiguous()
