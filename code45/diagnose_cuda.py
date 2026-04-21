from __future__ import annotations

import json
import os
import time

import torch


def main() -> None:
    info: dict[str, object] = {
        'torch_version': torch.__version__,
        'torch_cuda_version': torch.version.cuda,
        'cuda_available': bool(torch.cuda.is_available()),
        'cuda_device_count': int(torch.cuda.device_count()),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    }

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        prop = torch.cuda.get_device_properties(idx)
        info.update({
            'selected_device': f'cuda:{idx}',
            'device_name': torch.cuda.get_device_name(idx),
            'compute_capability': f'{prop.major}.{prop.minor}',
            'total_memory_gb': round(prop.total_memory / (1024 ** 3), 2),
            'bf16_supported': bool(getattr(torch.cuda, 'is_bf16_supported', lambda: False)()),
        })

        x = torch.randn((4096, 4096), device='cuda')
        y = torch.randn((4096, 4096), device='cuda')
        torch.cuda.synchronize()
        t0 = time.time()
        z = x @ y
        torch.cuda.synchronize()
        info['matmul_elapsed_sec'] = round(time.time() - t0, 4)
        info['matmul_checksum'] = float(z[0, 0].item())
    else:
        info['selected_device'] = 'cpu'

    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
