# ==== Layer tests for Track B: A1 (12 real-layer test cases), A2 (integer vs fake-quant on all 113 layers), layer_shapes.json
# Needs only the setup, model, hooks and sampler cells. Calibration is loaded from calib_export.json (the one the FID run used).
import torch.nn.functional as F
TEST_LAYERS = ['down_blocks.0.resnets.0.conv1', 'up_blocks.3.resnets.0.conv1', 'down_blocks.1.attentions.1.to_v']
TEST_BUCKETS, TEST_BITS, TEST_SEED = [0, 8], [8, 4], 0
MODS = dict(QLAYERS)

_ce = json.load(open(f'{OUT}/calib_export.json'))
CLIP = {(n, b, int(bits)): v[b] for n, d in _ce['clip'].items() for bits, v in d.items() for b in range(NB)}
set_eq({n: 2.0 ** torch.tensor(sh, dtype=torch.float32) for n, sh in _ce['eq_shift_log2'].items()})
quantize_weights(8); STATE['clip'] = CLIP; STATE['mode'] = 'run'
_tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False   # exact float32 reference outputs

@torch.no_grad()
def latents_at(steps, seed):
    """W8A8 trajectory for one image; returns the latent at the start of each requested step."""
    STATE['policy'] = lambda s, n: 8
    x = torch.randn(1, 3, 32, 32, generator=torch.Generator(device='cpu').manual_seed(seed)).to(device)
    keep = {}
    for k, t in enumerate(sched.timesteps):
        if k in steps: keep[k] = x.clone()
        if k >= max(steps): break
        STATE['step'] = k
        x = sched.step(unet(x, t).sample, t, x, eta=0.0).prev_sample
    return keep

@torch.no_grad()
def capture(k, bits, x_k):
    """One UNet call at step k with every layer's activations at the given bits. Returns {layer: (fake-quant input, output)}."""
    got = {}
    hs = [m.register_forward_hook(lambda mod, inp, out, n=n: got.__setitem__(n, (inp[0].detach(), out.detach()))) for n, m in QLAYERS]
    STATE['policy'] = lambda s, n: bits; STATE['step'] = k
    unet(x_k, sched.timesteps[k])
    for h in hs: h.remove()
    return got

def int_weights(name):
    w = FP_W[name]
    s = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) / 127 + 1e-12
    return torch.clamp(torch.round(w / s), -128, 127).reshape(w.shape[0], -1).t().contiguous().double(), s.flatten().double()   # (K, N), (N,)

def as_matrices(name, xq_f, y, b, bits):
    """Integer activations X (M,K), integer weights W (K,N), reference output Y (M,N), scales and bias."""
    m = MODS[name]; qmax = 2 ** (bits - 1) - 1
    s_x = CLIP[(name, b, bits)] / qmax + 1e-12
    q = torch.round(xq_f.double() / s_x)
    assert q.min() >= -qmax - 1 and q.max() <= qmax, name
    assert (q * s_x - xq_f.double()).abs().max() <= 1e-3 * s_x, name      # the hook output really is integer * scale
    if isinstance(m, nn.Conv2d):
        assert m.groups == 1 and m.padding_mode == 'zeros', name
        X = F.unfold(q, m.kernel_size, dilation=m.dilation, padding=m.padding, stride=m.stride)[0].t()   # (L, C_in*kh*kw)
        Y = y[0].reshape(y.shape[1], -1).t()
    else:
        X = q.reshape(-1, q.shape[-1]); Y = y.reshape(-1, y.shape[-1])
    W, s_w = int_weights(name)
    return X.contiguous(), W, Y.double().contiguous(), s_x, s_w, (m.bias.detach().double() if m.bias is not None else None)

def rel_err(X, W, Y, s_x, s_w, bias):
    y_int = (X @ W) * s_x * s_w[None, :]
    if bias is not None: y_int = y_int + bias[None, :]
    return ((y_int - Y).abs().max() / Y.abs().max().clamp_min(1e-30)).item()

TDIR = f'{OUT}/layer_tests'; shutil.rmtree(TDIR, ignore_errors=True); os.makedirs(TDIR)
STEP_OF = {b: b * BUCKET + BUCKET // 2 for b in TEST_BUCKETS}      # middle step of the bucket
lat = latents_at(set(STEP_OF.values()), TEST_SEED)
errs = {n: {} for n in LAYER_NAMES}; shapes = {}; a1_rows = []
for b in TEST_BUCKETS:
    for bits in TEST_BITS:
        got = capture(STEP_OF[b], bits, lat[STEP_OF[b]])
        for n in LAYER_NAMES:
            X, W, Y, s_x, s_w, bias = as_matrices(n, *got[n], b, bits)
            errs[n][f'b{b}_a{bits}'] = rel_err(X, W, Y, s_x, s_w, bias)
            m = MODS[n]; M, K, N = X.shape[0], X.shape[1], W.shape[1]
            shapes[n] = {'type': 'conv' if isinstance(m, nn.Conv2d) else 'linear', 'M': M, 'K': K, 'N': N,
                         'kernel': list(m.kernel_size) if isinstance(m, nn.Conv2d) else None,
                         'stride': list(m.stride) if isinstance(m, nn.Conv2d) else None,
                         'padding': list(m.padding) if isinstance(m, nn.Conv2d) else None,
                         'has_bias': bias is not None, 'equalized': n in EQ}
            if n in TEST_LAYERS:
                d = f'{TDIR}/{n}__b{b}__a{bits}'; os.makedirs(d)
                X.cpu().numpy().astype(np.int8).tofile(f'{d}/x_q.bin')
                W.cpu().numpy().astype(np.int8).tofile(f'{d}/w_q.bin')
                Y.cpu().numpy().astype(np.float32).tofile(f'{d}/y_ref.bin')
                json.dump({'layer': n, 'bucket': b, 'bits': bits, 'step': STEP_OF[b], 'seed': TEST_SEED, 'M': M, 'K': K, 'N': N,
                           's_x': s_x, 's_w': s_w.tolist(), 'bias': bias.tolist() if bias is not None else None}, open(f'{d}/meta.json', 'w'))
                # sanity check on the files exactly as written (what Track B will read)
                mt = json.load(open(f'{d}/meta.json'))
                xq = np.fromfile(f'{d}/x_q.bin', dtype=np.int8).reshape(M, K).astype(np.float64)
                wq = np.fromfile(f'{d}/w_q.bin', dtype=np.int8).reshape(K, N).astype(np.float64)
                yr = np.fromfile(f'{d}/y_ref.bin', dtype=np.float32).reshape(M, N).astype(np.float64)
                yi = (xq @ wq) * mt['s_x'] * np.array(mt['s_w'])[None, :] + (np.array(mt['bias'])[None, :] if mt['bias'] is not None else 0.0)
                a1_rows.append((os.path.basename(d), M, K, N, float(np.abs(yi - yr).max() / np.abs(yr).max()), int(xq.min()), int(xq.max())))
torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = _tf32

print('A1: %d test cases in %s' % (len(a1_rows), TDIR))
print('%-52s %5s %5s %5s %10s  %s' % ('case', 'M', 'K', 'N', 'rel err', 'x_q range'))
for r in a1_rows: print('%-52s %5d %5d %5d %10.2e  [%d, %d]  %s' % (*r[:5], r[5], r[6], 'OK' if r[4] < 1e-4 else 'MISMATCH'))
shutil.make_archive(f'{OUT}/layer_tests', 'zip', OUT, 'layer_tests')

table = {n: {**e, 'max': max(e.values())} for n, e in errs.items()}
json.dump({'what': 'max |integer result - fake-quant output| / max |fake-quant output|, one image, all layers at the given bit-width',
           'cases': 'b<bucket>_a<bits>, middle step of the bucket', 'layers': table}, open(f'{OUT}/layer_int_check.json', 'w'), indent=1)
json.dump(shapes, open(f'{OUT}/layer_shapes.json', 'w'), indent=1)
worst = sorted(table, key=lambda n: -table[n]['max'])
print('\nA2: %d layers x %d cases. Largest relative error anywhere: %.2e   layers above 1e-4: %d' % (
    len(table), len(TEST_BUCKETS) * len(TEST_BITS), table[worst[0]]['max'], sum(table[n]['max'] >= 1e-4 for n in table)))
print('%-46s %10s %10s %10s %10s' % ('worst layers', *[f'b{b}_a{bits}' for b in TEST_BUCKETS for bits in TEST_BITS]))
for n in worst[:8]: print('%-46s %10.2e %10.2e %10.2e %10.2e' % (n, *[table[n][f'b{b}_a{bits}'] for b in TEST_BUCKETS for bits in TEST_BITS]))
print('wrote layer_tests.zip, layer_int_check.json, layer_shapes.json to', OUT)
