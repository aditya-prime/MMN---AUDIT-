"""
Numerical checks of the equations in BYOP_Proposal_Draft.md.

Purpose: make sure every equation in the proposal has the right signs and gives
the values the proposal quotes. This is NOT the project code; it is a short
sanity check that can be grown into the prototype.

Paradigm settings follow Parras et al. (2017), as verified in
Session5_Data_and_Paradigm_Parameters.md: 10 tones 0.5 octave apart,
400-tone sequences, first 10 tones standards, >= 3 standards before each deviant,
flip-flop over ascending/descending blocks, S measured on the LAST standard
before each deviant, many-standards with no immediate repeats. Rate: 3 Hz for
auditory cortex (the targets), 4 Hz for IC/MGB. Cascade restart form is not
documented, so sawtooth (primary) and up-down (robustness) are both run.

Run:  python proposal_equation_checks.py      (needs only numpy; ~1-2 min)
"""
import numpy as np

# ---------------------------------------------------------------- shared parts
M = 10                                      # tones in the alphabet
SPACING = 0.5                               # octaves between neighbouring tones (Parras)
K = 45                                      # channels, 1/8 octave apart so each tone sits on a channel centre
OMIT = M                                    # symbol index for silence (omission)
LOGF = SPACING * np.arange(M)               # log2(f_j / f_0); only octaves matter
LOGPHI = np.linspace(LOGF[0] - 0.5, LOGF[-1] + 0.5, K)   # channel centres


def tuning(sigma):
    """A[k, j] = a_k(f_j) = exp(-(log2 f_j - log2 phi_k)^2 / (2 sigma^2))."""
    d = LOGF[None, :] - LOGPHI[:, None]
    return np.exp(-d ** 2 / (2 * sigma ** 2))


def a1(seq, soa, U, tau_rec, sigma):
    """Model A1: per-channel synaptic depression. Returns r[n, k]."""
    A = tuning(sigma)
    x = np.ones(K)
    r = np.zeros((len(seq), K))
    for n, s in enumerate(seq):
        drive = A[:, s] if s != OMIT else np.zeros(K)
        r[n] = drive * x                                   # response  r = a x
        x_plus = x * (1 - U * drive)                       # depletion
        x = 1 - (1 - x_plus) * np.exp(-soa / tau_rec)      # recovery
    return r


def learner(seq, soa, tau_mem, alpha):
    """Leaky transition learner over M+1 symbols. p[n] is the prediction for
    slot n, made BEFORE s_n is seen (forget -> predict -> learn)."""
    c = np.zeros((M + 1, M + 1))
    p = np.full((len(seq), M + 1), 1.0 / (M + 1))
    for n in range(1, len(seq)):
        c *= np.exp(-soa / tau_mem)                        # 1. forget
        i = seq[n - 1]
        p[n] = (c[i] + alpha) / (c[i] + alpha).sum()       # 2. predict slot n
        c[i, seq[n]] += 1                                  # 3. learn
    return p


def pred_error(seq, p, sigma, weighted):
    """E[n,k] = sum_j a_k(f_j) |o_n(j) - p_n(j)|, optionally times pi_n."""
    A = tuning(sigma)
    r = np.zeros((len(seq), K))
    for n, s in enumerate(seq):
        o = np.zeros(M + 1)
        if s != OMIT:
            o[s] = 1.0
        E = A @ np.abs(o - p[n])[:M]                       # silence is not projected
        if weighted:
            H = -(p[n] * np.log(p[n])).sum()               # entropy over M+1 symbols
            E = E * (1 - H / np.log(M + 1))                # confidence pi_n in [0, 1]
        r[n] = E
    return r


# ---------------------------------------------------------------- paradigms
TEST = 4                                     # test tone f* (0-based index), middle of set


def oddball(rng, std, dev, n=400, p_dev=0.1):
    """Parras-style: first 10 standards, >= 3 standards before every deviant.
    p_dev is the overall deviant probability."""
    seq, since = [std] * 10, 10
    q = p_dev / (1 - 3 * p_dev)              # hazard after the 3-standard refractory gap
    while len(seq) < n:
        if since >= 3 and rng.random() < q:
            seq.append(dev); since = 0
        else:
            seq.append(std); since += 1
    return np.array(seq)


def many_standards(rng, n=400):
    """10 equiprobable tones, random order, no immediate repeats of any tone."""
    seq = [rng.integers(M)]
    while len(seq) < n:
        s = rng.integers(M)
        if s != seq[-1]:
            seq.append(s)
    return np.array(seq)


def cascade(n=400, descending=False, form="sawtooth"):
    """Cascade control. Documented in Parras (2017): the same 10 tones arranged in
    ascending (or descending) frequency order, as separate sequences, so the tone
    before the test tone is the same neighbour as the standard in the matching
    oddball. NOT documented: how a run restarts. "sawtooth" (f1..f10 f1..f10, our
    primary inference) and "updown" (f1..f10 f9..f2, Wiens-style) are both offered."""
    up = list(range(M))
    if form == "sawtooth":
        run_ = up[::-1] if descending else up
    else:
        run_ = up + up[-2:0:-1]
        if descending:
            run_ = run_[M - 1:] + run_[:M - 1]
    return np.array((run_ * (n // len(run_) + 1))[:n])


def channel_of(tone):
    return int(np.argmin(np.abs(LOGPHI - LOGF[tone])))


def resp_as_deviant(r, seq):
    return r[seq == TEST, channel_of(TEST)].mean()


def resp_last_std(r, seq, dev):
    k = channel_of(TEST)
    idx = [n - 1 for n in range(1, len(seq)) if seq[n] == dev and seq[n - 1] == TEST]
    return r[idx, k].mean()


def resp_in_control(r, seq, burn=10, prev=None):
    """Mean response to the test tone in a control sequence; if prev is given,
    only occurrences preceded by that tone (predecessor-matched)."""
    k = channel_of(TEST)
    idx = [n for n in range(max(burn, 1), len(seq))
           if seq[n] == TEST and (prev is None or seq[n - 1] == prev)]
    return r[idx, k].mean()


def indices(D, S, C):
    N = np.sqrt(D ** 2 + S ** 2 + C ** 2)
    return (D - S) / N, (C - S) / N, (D - C) / N           # iMM, iRS, iPE


def conditions(model, sigma, rng, step=1, form="sawtooth"):
    """Raw responses for one seed: D_asc, D_desc, S, C_many, C_casc_asc, C_casc_desc.
    Ascending oddball = deviant higher than standard (Parras). S is the last
    standard before each deviant, averaged over ascending/descending versions."""
    lo, hi = TEST - step, TEST + step
    sq = oddball(rng, std=lo, dev=TEST); d_asc = resp_as_deviant(model(sq, sigma), sq)
    sq = oddball(rng, std=hi, dev=TEST); d_desc = resp_as_deviant(model(sq, sigma), sq)
    s_vals = []
    for nb in (hi, lo):
        sq = oddball(rng, std=TEST, dev=nb); s_vals.append(resp_last_std(model(sq, sigma), sq, nb))
    sq = many_standards(rng); c_m = resp_in_control(model(sq, sigma), sq)
    sq = cascade(descending=False, form=form); c_a = resp_in_control(model(sq, sigma), sq, prev=lo)
    sq = cascade(descending=True, form=form); c_d = resp_in_control(model(sq, sigma), sq, prev=hi)
    return np.array([d_asc, d_desc, np.mean(s_vals), c_m, c_a, c_d])


def parras_indices(raw):
    """(iRS_cascade, iPE_cascade, iRS_many, iPE_many). Indices are computed per
    direction (ascending deviant vs ascending cascade, descending vs descending;
    both vs many-standards, as in Parras Fig. 1) and then averaged."""
    d_a, d_d, S, c_m, c_a, c_d = raw
    ic = [pc[1:] for pc in (indices(d_a, S, c_a), indices(d_d, S, c_d))]
    im = [pc[1:] for pc in (indices(d_a, S, c_m), indices(d_d, S, c_m))]
    rs_c, pe_c = np.mean(ic, 0); rs_m, pe_m = np.mean(im, 0)
    return np.array([rs_c, pe_c, rs_m, pe_m])


def run(model, sigma, step=1, seeds=20, form="sawtooth"):
    raw = np.mean([conditions(model, sigma, np.random.default_rng(sd), step, form)
                   for sd in range(seeds)], 0)
    return parras_indices(raw)


SOA = 1 / 3                                  # Parras: 3 Hz for auditory cortex (4 Hz for IC/MGB)
A1 = lambda seq, sigma: a1(seq, SOA, U=0.5, tau_rec=1.0, sigma=sigma)
PS = lambda seq, sigma: pred_error(seq, learner(seq, SOA, 10.0, 0.1), sigma, False)
PW = lambda seq, sigma: pred_error(seq, learner(seq, SOA, 10.0, 0.1), sigma, True)
# (the lambdas read the module-level SOA at call time)
HY = lambda seq, sigma: 0.5 * A1(seq, sigma) + 0.5 * PW(seq, sigma)

if __name__ == "__main__":
    print("Check 1: analytic numbers quoted in the proposal")
    for name, (S, D, C) in {"surprise -ln p, many-std": (-np.log(.9), -np.log(.1), -np.log(.1)),
                            "unsigned error, many-std": (.1, .9, .9),
                            "transition surprise, cascade": (-np.log(.9), -np.log(.1), -np.log(.99))}.items():
        i = indices(D, S, C)
        print(f"  {name:30s} iMM={i[0]:.3f} iRS={i[1]:.3f} iPE={i[2]:.3f}")
    Hodd = -(.9 * np.log(.9) + .1 * np.log(.1))
    print(f"  oddball entropy {Hodd:.3f} nats, confidence {1 - Hodd/np.log(M+1):.3f};"
          f" uniform-over-10 confidence {1 - np.log(10)/np.log(M+1):.3f}")

    print("\nCheck 2: A1 rare repeat in alternation (U=0.5, tau=1 s, SOA=0.5 s, no channel overlap)")
    xs = (1 - np.exp(-1)) / (1 - 0.5 * np.exp(-1))
    xr = 1 - (1 - 0.5 * xs) * np.exp(-0.5)
    print(f"  analytic: x_expected={xs:.4f}, x_repeat={xr:.4f}, change={100*(xr/xs-1):.1f}%")
    rng = np.random.default_rng(0)
    seq = [TEST]
    for _ in range(3000):
        seq.append(seq[-1] if rng.random() < 0.1 else (TEST + 1 if seq[-1] == TEST else TEST))
    seq = np.array(seq)
    r = a1(seq, 0.5, 0.5, 1.0, 0.01); k = channel_of(TEST)
    rep = [r[n, k] for n in range(200, len(seq)) if seq[n] == TEST and seq[n-1] == TEST and seq[n-2] != TEST]
    exp_ = [r[n, k] for n in range(200, len(seq))
            if seq[n] == TEST and seq[n-1] != TEST and seq[n-2] == TEST and seq[n-3] != TEST]
    print(f"  simulated (isolated repeats vs clean alternation): {100*(np.mean(rep)/np.mean(exp_)-1):.1f}%")

    print("\nCheck 3: indices by model and tuning width (Parras AC settings: 3 Hz, 0.5-oct pair, 20 seeds)")
    print("  model sigma | casc iRS  iPE | many iRS  iPE | gap iPE(casc)-iPE(many)")
    for name, m in [("A1", A1), ("P-s", PS), ("P-w", PW), ("H", HY)]:
        for sg in [0.05, 0.1, 0.2, 0.4, 0.8]:
            a_, b_, c_, d_ = run(m, sg)
            print(f"  {name:4s} {sg:4.2f} | {a_:5.2f} {b_:5.2f} | {c_:5.2f} {d_:5.2f} | {b_-d_:+.2f}")
    raw = conditions(A1, 0.2, np.random.default_rng(0))
    for D, C in [(raw[0], raw[4]), (raw[1], raw[3])]:
        i = indices(D, raw[2], C); assert abs(i[0] - (i[1] + i[2])) < 1e-12   # iMM = iRS + iPE

    print("\nCheck 3b: A1 iPE vs pair separation (cascade | many-std), 10 seeds")
    import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
    for step in [1, 2]:
        row = []
        for sg in [0.05, 0.2, 0.4, 0.8]:
            r_ = run(A1, sg, step=step, seeds=10)
            casc = "n/a" if np.isnan(r_[1]) else f"{r_[1]:+.2f}"   # cascade has no 1-oct predecessor
            row.append(f"s={sg}: {casc} | {r_[3]:+.2f}")
        print(f"  pair {step*SPACING} oct: " + ";  ".join(row))

    print("\nCheck 3c: cascade form (sawtooth vs up-down) and rate (3 vs 4 Hz), sigma=0.1, 10 seeds")
    for soa in (1 / 3, 0.25):
        SOA = soa
        for name, m in [("A1", A1), ("P-s", PS), ("H", HY)]:
            r1 = run(m, 0.1, seeds=10); r2 = run(m, 0.1, seeds=10, form="updown")
            print(f"  SOA {soa:.3f}s {name:4s} sawtooth casc iRS/iPE {r1[0]:.2f}/{r1[1]:.2f}  updown {r2[0]:.2f}/{r2[1]:.2f}")
    SOA = 1 / 3

    print("\nCheck 4: omission response at the omitted tone's channel vs its probability")
    print("  (Yaron-like: two tones 1 octave apart, SOA 150 ms, 5% omissions)")
    for pA in [0.5, 0.75, 0.9, 0.95]:
        rng = np.random.default_rng(1)
        seq = np.array([OMIT if rng.random() < 0.05 else (TEST if rng.random() < pA else TEST + 2)
                        for _ in range(1000)])
        rs = pred_error(seq, learner(seq, 0.15, 10.0, 0.1), 0.1, False)
        ra = a1(seq, 0.15, 0.5, 1.0, 0.1)
        k = channel_of(TEST)
        om = [n for n in range(50, len(seq)) if seq[n] == OMIT and seq[n-1] == TEST]
        print(f"  p(A)={pA}: P-s omission response {rs[om, k].mean():.3f}, A1 {ra[om, k].mean():.3f}")
