"""Single RGB frame. Freeze #19580 and allow only inward corrections at a large waterline."""
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]
OUT = HERE/'outputs/segman_shore_guard_261222'
ROOT = HERE/'data/LaRS_20261119'
BASE = HERE/'outputs/segman_native_detail_261129'
WEIGHTS = OUT/'guard_ema_261222.pth'
K3 = np.ones((3,3), np.uint8)
POLICIES = {'guard_strict': (.83, .12, 3), 'guard_mid': (.72, .18, 4),
            'guard_wide': (.63, .22, 5)}
RULE = 'rule_only'
REFERENCE = 'reference'
SIDE = 128
CROPS = 8
SEED = 261222


def is_large(stats):
    large = (stats[:,4] >= 4096) & (np.hypot(stats[:,2], stats[:,3]) >= 128)
    large[0] = False
    return large


def region(ev):
    """No labels. E[1] exact confirmed60. E[5] is tile instance evidence."""
    if ev.dtype != np.uint8 or ev.ndim != 3 or ev.shape[0] != 11 or ev[1].max() > 2:
        raise ValueError('Invalid #19580 evidence')
    ref = ev[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref == 0).astype(np.uint8), connectivity=8)
    big = is_large(stats)
    base, dyn, anchor, coarse, fine, water, base_water = ev[4:]
    # Protect small / disconnected targets, all new zoom detections, the sky
    # interface, and a 3px halo around instance evidence. No motion input.
    protect = (dyn >= 42) | ((ev[0] == 1) & (ref == 0)) | (ref == 2)
    protect = cv2.dilate(protect.astype(np.uint8),K3,iterations=3).astype(bool)
    rim = cv2.dilate((ref == 1).astype(np.uint8),K3,iterations=5).astype(bool)
    uncertain = (base < 194) & (base_water >= 54) & ((fine < 125) | (water > 138) |
                                                      (anchor < 121) | (coarse < 121))
    allowed = big[labels] & rim & ~protect & uncertain
    return allowed, labels, stats


def apply_cut(ref, proposed, reg, depth):
    """Trim only from open water. Roll back a whole parent on split, loss or excessive change."""
    allowed, labels, stats = reg
    proposed = proposed & allowed
    if not proposed.any():
        return ref.copy()
    reach = (ref == 1).astype(np.uint8)
    cut = np.zeros_like(reach, bool)
    for _ in range(depth):
        layer = (cv2.dilate(reach,K3) != 0) & proposed & ~cut
        if not layer.any():
            break
        cut |= layer
        reach[layer] = 1
    if not cut.any():
        return ref.copy()
    areas = stats[:,4]
    cap = np.minimum(np.maximum(32, areas // 30), max(32,ref.size//400))
    removed = np.bincount(labels[cut], minlength=len(stats))
    count, child = cv2.connectedComponents(
        ((ref == 0) & ~cut).astype(np.uint8),connectivity=8)
    # Every original parent must survive as one piece. Deletions cannot merge parents.
    reject = (removed > cap) | (removed >= areas)
    if count != len(stats) or reject[1:].any():
        ids, positions = np.unique(child,return_index=True)
        parents = labels.ravel()[positions[ids != 0]]
        reject |= np.bincount(parents,minlength=len(stats)) != 1
        cut &= ~reject[labels]
    out = ref.copy()
    out[cut] = 1
    return out


def refine(ev, reg, method, scores=None):
    if method == REFERENCE:
        return ev[1].copy()
    if method == RULE:
        # Fixed, untrained diagnostic. Never selected as a deployment default.
        proposed = (ev[4] < 148) & (ev[8] < 108) & (ev[9] >= 146)
        return apply_cut(ev[1],proposed,reg,2)
    t, r, d = POLICIES[method]
    if scores is None or scores.shape != (3,*ev.shape[1:]) or not np.isfinite(scores).all():
        raise ValueError('invalid shore guard scores')
    water, threat, deep = scores
    # Deep-water errors can get extra support, but an instance veto always wins.
    proposed = (water >= t) & (threat <= r) & ((deep >= .20) | (water >= min(.97,t+.10)))
    return apply_cut(ev[1],proposed,reg,d)


def features(bgr, ev):
    if bgr.shape[:2] != ev.shape[1:] or bgr.dtype != np.uint8:
        raise ValueError('unaligned RGB and reference prediction')
    return np.concatenate((bgr[:,:,::-1].transpose(2,0,1), ev[4:11],
                           (ev[1:2] == 0).astype(np.uint8)*255))


def targets(sem,pan,ev,reg):
    if sem.shape != ev.shape[1:] or pan.shape != (*sem.shape,3):
        raise ValueError('annotation size mismatch')
    water = (sem == 1).astype(np.uint8)
    valid = ((sem==1) | (sem==0)) & (ev[1]==0)
    # Match LaRS water-interior support for hard examples only, never at inference.
    deep = cv2.erode(water,np.ones((21,21),np.uint8))
    inst = (np.isin(pan[:,:,0],[11,12,13,14,15,16,17,19]) & (sem==0)).astype(np.uint8)
    danger = cv2.dilate(inst,K3,iterations=3)
    rim = cv2.dilate((ev[1]==1).astype(np.uint8),K3,iterations=7).astype(bool)
    return np.stack([water, danger, deep, valid & rim, reg[0] & valid]).astype(np.uint8)


def crops(bgr,ev,sem,pan,seed):
    """Train from full-resolution predictions. Compute erosion/halos BEFORE cropping."""
    rng = np.random.default_rng(seed)
    reg = region(ev)
    tg = targets(sem,pan,ev,reg)
    water, danger, deep, valid, eligible = tg.astype(bool)
    frame = np.concatenate([features(bgr,ev),tg])
    h,w = sem.shape
    if h < SIDE or w < SIDE:
        frame = np.pad(frame,((0,0),(0,max(0,SIDE-h)),(0,max(0,SIDE-w))))
    pools = [eligible & deep, eligible & water, eligible & ~water, valid & danger,
             valid & water, valid & ~water, eligible, valid]
    fallback = np.flatnonzero(valid)
    samples=[]
    for pool in pools:
        indices = np.flatnonzero(pool)
        if not len(indices):
            indices = fallback
        pos = rng.choice(indices) if len(indices) else rng.integers(h*w)
        y,x = divmod(pos,w)
        top = int(np.clip(y-rng.integers(32,96),0,max(0,h-SIDE)))
        left = int(np.clip(x-rng.integers(32,96),0,max(0,w-SIDE)))
        samples.append(frame[:,top:top+SIDE,left:left+SIDE])
    assert len(samples) == CROPS
    return np.stack(samples)


def block(ci,co,d=1):
    return nn.Sequential(nn.Conv2d(ci,co,3,padding=d,dilation=d,bias=False),
                         nn.BatchNorm2d(co),nn.SiLU())


class ShoreGuard(nn.Module):
    """Local RGB contrast + branch disagreement, with a wider low-resolution context path."""
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(block(16,24),block(24,24))
        self.wide = nn.Sequential(nn.AvgPool2d(2),block(24,32),block(32,32,2),block(32,32,3))
        self.fuse = nn.Sequential(block(56,24),nn.Conv2d(24,3,1))

    def forward(self,raw):
        x = raw.float()/255.
        color = x[:,:3]
        high = 3*(color-F.avg_pool2d(color,5,1,2,count_include_pad=False))
        spread = torch.cat(((x[:,5:6]-x[:,6:7]).abs(),(x[:,6:7]-x[:,7:8]).abs()),1)
        local = self.local(torch.cat([x-.5,high,spread],1))
        wide = F.interpolate(self.wide(local),size=x.shape[-2:],mode='bilinear',align_corners=False)
        return self.fuse(torch.cat((local,wide),1)).float()


def loss_for(logits, batch):
    """Protect instances and hard true obstacles as well as learning false waterline pixels."""
    water,danger,deep,valid,eligible = batch[:,11:].float().unbind(1)
    per = F.binary_cross_entropy_with_logits(logits,batch[:,11:14].float(),reduction='none')
    w = valid*(1+2*eligible+4*deep+5*danger)
    soft = (per[:,0]+.55*per[:,1]*(1+3*danger)+.45*per[:,2])*w
    mean = soft.sum()/w.sum().clamp_min(1)
    # Class-wise OHEM, so abundant shoreline background cannot hide false removals.
    hard = []
    for mask in (water>0,water==0):
        values = soft[(valid>0) & mask]
        k = max(1,values.numel()//4)
        if values.numel():
            hard.append(values.topk(k,sorted=False).values.mean())
    # A single FP can be split into multiple counted regions by jagged corrections.
    # Penalise disagreement only for adjacent eligible errors inside labelled deep
    # water. Never smooth across a genuine object edge or the halo of an instance.
    core = deep*eligible*(1-danger)
    p = logits[:,0].sigmoid()
    differences = []
    for axis in (1,2):
        left = core.narrow(axis,0,core.size(axis)-1)
        right = core.narrow(axis,1,core.size(axis)-1)
        pairs = left*right
        differences.append((torch.diff(p,dim=axis).abs()*pairs).sum()/pairs.sum().clamp_min(1))
    return mean + .12*sum(hard) + .08*sum(differences)


@torch.inference_mode()
def predict_scores(net, img, ev, reg):
    """Evaluate only tiles hitting the modifiable band. Halo covers receptive field."""
    h,w = ev.shape[1:]
    out = np.zeros((3,h,w),np.float32)
    if not reg[0].any():
        return out
    raw = features(img,ev)
    # Mirror only a possible odd final row/column, keeping pooling aligned.
    raw = np.pad(raw,((0,0),(0,h%2),(0,w%2)),mode='edge')
    device = next(net.parameters()).device
    side,halo = 384,24
    for y in range(0,h,side):
        for x in range(0,w,side):
            band = reg[0][y:y+side,x:x+side]
            if not band.any():
                continue
            y0,x0 = max(0,y-halo),max(0,x-halo)
            patch = np.ascontiguousarray(raw[:,y0:y+side+halo,x0:x+side+halo])
            t = torch.from_numpy(patch)[None].to(device)
            score = net(t)[0].sigmoid()
            iy,ix = y-y0,x-x0
            out[:,y:y+side,x:x+side] = score[:,iy:iy+band.shape[0],ix:ix+band.shape[1]].cpu().numpy()
    return out


def load_net(device):
    from archive_native_261129 import fingerprint
    meta = json.loads((OUT/'train_done_261222.json').read_text())
    if fingerprint(WEIGHTS) != meta['weights']:
        raise ValueError('Checkpoint mismatch')
    net = ShoreGuard()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    return net.to(device).eval()


class GuardedPredictor:
    """Single-image inference. An absent or failed validation leaves the default at #19580."""
    def __init__(self):
        if Path.cwd().resolve()!=HERE:
            raise RuntimeError('Run from the SegMAN segmentation directory')
        from eval_guard_261222 import check_teacher
        check_teacher()
        from cache_review_261212 import ReviewEvidence
        from archive_native_261129 import fingerprint
        self.method = REFERENCE
        path = OUT/'decision_261222.json'
        if path.exists():
            d = json.loads(path.read_text())
            if d.get('eligible') and d['recommended'] in POLICIES:
                if d['weights'] != fingerprint(WEIGHTS) or d['model_code'] != fingerprint(Path(__file__)):
                    raise ValueError('Revalidate changed head or policy code')
                self.method = d['recommended']
                self.guard = load_net('cuda')
        self.teacher = ReviewEvidence()

    def predict(self,bgr):
        ev = self.teacher.evidence(bgr)
        if self.method == REFERENCE:
            return ev[1].copy()
        reg = region(ev)
        return refine(ev,reg,self.method,predict_scores(self.guard,bgr,ev,reg))
