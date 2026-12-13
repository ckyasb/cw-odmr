import numpy as np, json, sys
D = json.load(open('digitized_png.json'))
frames = np.load('frames_u16.npy').astype(np.float64)
S = frames.sum((2, 3)); cumS = np.cumsum(S, 0)
C = cumS[:, 0::2] / cumS[:, 1::2]
for l in range(13):
    dig = np.array([p['contrast'] for p in D[str(l + 1)]['points']])
    d = C[l] - dig
    miss = np.where(np.isnan(dig))[0]
    good = ~np.isnan(d)
    print(f'loop {l+1:2d}: missing={miss.tolist()} max|d|={np.nanmax(np.abs(d)):.5f} rms={np.sqrt(np.nanmean(d**2)):.5f} '
          f'worst idx={int(np.nanargmax(np.abs(d)))} pt0 calc={C[l,0]:.5f} png={dig[0]:.5f}')
