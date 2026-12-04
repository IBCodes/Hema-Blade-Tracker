import sys, json, math
from PIL import Image, ImageDraw
import numpy as np

def trace_blade(image_path, tip_guess, guard_guess, search_half_width=40):
    img = Image.open(image_path).convert('RGB')
    arr = np.array(img).astype(int)
    R,G,B = arr[:,:,0],arr[:,:,1],arr[:,:,2]
    mx = np.maximum(np.maximum(R,G),B)
    mn = np.minimum(np.minimum(R,G),B)
    sat = mx-mn  # low sat = grey/metallic blade
    bright = (R+G+B)/3

    y0, y1 = tip_guess[1], guard_guess[1]
    if y1 < y0: y0, y1 = y1, y0
    ys = list(range(y0, y1+1, 4))

    # expected x via straight-line interpolation, used to bound search window per row
    def expect_x(y):
        if y1==y0: return tip_guess[0]
        t = (y-y0)/(y1-y0)
        return tip_guess[0] + t*(guard_guess[0]-tip_guess[0])

    # cost per candidate pixel: low saturation + moderate brightness preferred; penalize very bright(>230, sky/wall) and very dark(<40)
    candidates = []  # list of (y, [ (x,cost), ... ])
    for y in ys:
        xc = int(round(expect_x(y)))
        xlo = max(0, xc-search_half_width)
        xhi = min(arr.shape[1]-1, xc+search_half_width)
        row_sat = sat[y, xlo:xhi+1]
        row_bright = bright[y, xlo:xhi+1]
        cost = row_sat.astype(float)
        # penalize extreme brightness/darkness a bit
        cost = cost + np.clip(row_bright-220,0,None)*0.5 + np.clip(30-row_bright,0,None)*0.5
        xs = np.arange(xlo, xhi+1)
        candidates.append((y, xs, cost))

    # DP: minimize sum(cost) + smoothness penalty on dx between consecutive rows
    n = len(candidates)
    dp = [None]*n
    back = [None]*n
    dp[0] = candidates[0][2].astype(float).copy()
    back[0] = [-1]*len(dp[0])
    for i in range(1, n):
        y, xs, cost = candidates[i]
        py, pxs, pcost = candidates[i-1]
        prev_dp = dp[i-1]
        cur_dp = np.empty(len(xs))
        cur_back = [0]*len(xs)
        for j, x in enumerate(xs):
            best = None; best_k = 0
            for k, px in enumerate(pxs):
                d = abs(x-px)
                penalty = (d**1.5)*0.15
                val = prev_dp[k] + penalty
                if best is None or val < best:
                    best = val; best_k = k
            cur_dp[j] = best + cost[j]
            cur_back[j] = best_k
        dp[i] = cur_dp
        back[i] = cur_back

    # backtrack from min cost at last row
    last = dp[-1]
    j = int(np.argmin(last))
    path = [None]*n
    path[-1] = (int(candidates[-1][1][j]), candidates[-1][0])
    for i in range(n-1, 0, -1):
        j = back[i][j]
        path[i-1] = (int(candidates[i-1][1][j]), candidates[i-1][0])

    return path

if __name__ == '__main__':
    image_path = sys.argv[1]
    tip = tuple(map(int, sys.argv[2].split(',')))
    guard = tuple(map(int, sys.argv[3].split(',')))
    path = trace_blade(image_path, tip, guard)
    # compute arc length and midpoint
    full = [tip] + path + [guard]
    cum = [0.0]
    for i in range(1, len(full)):
        d = math.hypot(full[i][0]-full[i-1][0], full[i][1]-full[i-1][1])
        cum.append(cum[-1]+d)
    half = cum[-1]/2
    mid = full[-1]
    for i in range(1, len(cum)):
        if cum[i] >= half:
            frac = (half-cum[i-1])/(cum[i]-cum[i-1]) if cum[i]>cum[i-1] else 0
            mx = full[i-1][0] + frac*(full[i][0]-full[i-1][0])
            my = full[i-1][1] + frac*(full[i][1]-full[i-1][1])
            mid = (round(mx), round(my))
            break
    print(json.dumps({"path": full, "mid": mid, "total_len": cum[-1]}))
