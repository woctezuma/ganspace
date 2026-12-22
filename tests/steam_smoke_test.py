# Copyright 2020 Erik Härkönen. All rights reserved.
# This file is licensed to you under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy
# of the License at http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR REPRESENTATIONS
# OF ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.

# Smoke test for the custom StyleGAN2 'steam' checkpoint (256x256, config-e).
# Uses a randomly initialized checkpoint, so it runs without network access
# and does not validate the trained weights themselves.

import os
import tempfile
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.stylegan2 import Generator

B = 2
SEED = 1234

# Build a temporary checkpoint with the architecture the wrapper must select:
# 256x256 resolution and channel_multiplier=1 (config-e).
checkpoint_root = tempfile.mkdtemp()
checkpoint_dir = Path(checkpoint_root) / 'stylegan2'
checkpoint_dir.mkdir(parents=True)

reference = Generator(256, 512, 8, channel_multiplier=1)
torch.save({
    'g_ema': reference.state_dict(),
    'latent_avg': torch.zeros(512),
}, checkpoint_dir / 'stylegan2_steam_256.pt')

os.environ['GANCONTROL_CHECKPOINT_DIR'] = checkpoint_root

from models import get_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = get_model('StyleGAN2', 'steam', device).to(device)
model.eval()

assert model.resolution == 256, f'Expected resolution 256, got {model.resolution}'

# The wrapper must build the generator with channel_multiplier=1 (config-e),
# otherwise the state dict shapes would not match the reference.
reference_state = reference.state_dict()
model_state = model.model.state_dict()
assert set(model_state.keys()) == set(reference_state.keys()), 'State dict keys differ from config-e reference'
for key, value in reference_state.items():
    assert model_state[key].shape == value.shape, f'Shape mismatch for {key}: {model_state[key].shape} vs {value.shape}'
print('Architecture (256x256, config-e): OK')

with torch.no_grad():
    z = model.sample_latent(B, seed=SEED)
    assert z.shape == (B, 512), f'Unexpected latent shape {z.shape}'

    out = model.forward(z)
    assert out.shape == (B, 3, 256, 256), f'Unexpected output shape {out.shape}'
    assert bool(torch.isfinite(out).all()), 'Output contains non-finite values'
    print('Forward pass: OK')

    # Layerwise and single latent inputs must give the same result
    n_latents = model.get_max_latents()
    assert n_latents > 1, 'Model reports max_latents=1'

    torch.manual_seed(0)
    out_single = model.forward(z)
    torch.manual_seed(0)
    out_layerwise = model.forward(n_latents * [z])
    dist_rel = (torch.abs(out_single - out_layerwise).sum() / out_single.sum()).item()
    assert dist_rel < 1e-3, f'Layerwise latent mode incorrect: difference = {dist_rel * 100}%'
    print('Layerwise latents: OK')

    # Partial forward must support layerwise latent inputs
    layer_name, _ = list(model.named_modules())[-1]
    model.partial_forward(n_latents * [z], layer_name)
    print('Partial forward: OK')

print('All steam smoke tests passed!')
