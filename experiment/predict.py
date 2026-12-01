"""Plug measured parameters into the paper's model and print its predictions.

    python predict.py --mu 1.6e-4 --nu 0.46 --r 39
    python predict.py --mu 1.2e-3 --nu 0.46 --r 0.59 --mu-h 1e-3 --nu-h 0.3 --alpha 0.5

With only --mu/--nu/--r (the AI's own parameters) it prints, for AI-to-AI copying:
    p*        fixed-point share of true propositions (paper eq. 8)
    nu/(mu+nu) the selection-free fixed point of one copying chain
    half-life  copies until a chain's memory of its starting state halves (eq. 18)
    L_max      longest meme that survives with no correction (eq. 4, sigma = r unless --sigma)

With human parameters (--mu-h, --nu-h) it also mixes the two channels (eq. 10) and
prints p* with and without AI, dp*/dalpha (eq. 12) and the helps/hurts verdict (eq. 13),
plus the threshold p_c (eq. 14) when the verdict depends on the current truth level.

Uses the same r for humans and AI, as the paper does. Standard library only.
"""
import argparse
import math


def step(p, mu, nu, r):
    """One generation of the haploid mutation-selection map (eq. 6)."""
    return (r * p * (1 - mu) + (1 - p) * nu) / (r * p + (1 - p))


def pstar(mu, nu, r):
    """Stable root in [0, 1] of (r-1)p^2 + (1 - r + r mu + nu)p - nu = 0 (eqs. 7-8)."""
    if abs(r - 1) < 1e-12:
        return nu / (mu + nu) if mu + nu > 0 else 1.0
    a, b, c = r - 1, 1 - r + r * mu + nu, -nu
    disc = math.sqrt(max(b * b - 4 * a * c, 0.0))
    roots = [x for x in ((-b + disc) / (2 * a), (-b - disc) / (2 * a)) if -1e-12 <= x <= 1 + 1e-12]
    roots = [min(max(x, 0.0), 1.0) for x in roots]

    def slope(p, h=1e-7):  # |f'(p)| < 1 means stable
        lo, hi = max(p - h, 0.0), min(p + h, 1.0)
        return abs(step(hi, mu, nu, r) - step(lo, mu, nu, r)) / (hi - lo)

    stable = [x for x in roots if slope(x) < 1]
    return (stable or roots)[0] + 0.0  # + 0.0 turns -0.0 into 0.0


def half_life(mu, nu):
    lam = 1 - mu - nu  # nontrivial eigenvalue of the two-state chain (eq. 16)
    if mu + nu == 0:
        return math.inf
    if lam <= 0:
        return 0.0 if lam == 0 else math.log(2) / -math.log(abs(lam))  # oscillating chain
    return math.log(2) / -math.log(lam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mu", type=float, required=True, help="AI corruption rate per proposition per copy")
    ap.add_argument("--nu", type=float, required=True, help="AI correction rate per proposition per copy")
    ap.add_argument("--r", type=float, required=True, help="fitness of a true proposition (P(true)/P(false))")
    ap.add_argument("--mu-h", type=float, help="human corruption rate")
    ap.add_argument("--nu-h", type=float, help="human correction rate")
    ap.add_argument("--alpha", type=float, default=0.5, help="share of copying done by AI (default 0.5)")
    ap.add_argument("--sigma", type=float, help="master-sequence fitness for L_max (default: r)")
    a = ap.parse_args()

    print("AI-to-AI copying")
    print(f"  p*(mu={a.mu:g}, nu={a.nu:g}, r={a.r:g}) = {pstar(a.mu, a.nu, a.r):.6f}")
    if a.mu + a.nu > 0:
        print(f"  chain fixed point nu/(mu+nu)      = {a.nu / (a.mu + a.nu):.6f}  (no selection)")
    print(f"  half-life of a fact               = {half_life(a.mu, a.nu):.1f} copies")
    sigma = a.sigma or a.r
    if sigma > 1 and a.mu > 0:
        print(f"  L_max (no correction, sigma={sigma:g})  = {math.log(sigma) / -math.log(1 - a.mu):.0f} propositions")
    elif sigma <= 1:
        print(f"  L_max: sigma = {sigma:g} <= 1, so no meme length survives without correction")

    if a.mu_h is None or a.nu_h is None:
        print("\nAdd --mu-h and --nu-h to ask whether more AI use helps or hurts.")
        return
    al, r = a.alpha, a.r
    mu_eff = (1 - al) * a.mu_h + al * a.mu
    nu_eff = (1 - al) * a.nu_h + al * a.nu
    p0 = pstar(a.mu_h, a.nu_h, r)
    p = pstar(mu_eff, nu_eff, r)
    num = (1 - p) * (a.nu - a.nu_h) - r * p * (a.mu - a.mu_h)
    den = 2 * (r - 1) * p + 1 - r + r * mu_eff + nu_eff
    print(f"\nMixed ecosystem (alpha = {al:g})")
    print(f"  p* humans only        = {p0:.6f}")
    print(f"  p* with AI            = {p:.6f}   (change {p - p0:+.6f})")
    print(f"  dp*/dalpha            = {num / den:+.6g}" if den else "  dp*/dalpha undefined (den = 0)")
    print(f"  verdict at this alpha : more AI use {'HELPS' if num > 0 else 'HURTS' if num < 0 else 'has no effect'}")
    dn, dm = a.nu - a.nu_h, a.mu - a.mu_h
    if (dn > 0 and dm > 0) or (dn < 0 and dm < 0):
        pc = dn / (dn + r * dm)
        rule = "p* < p_c" if dn > 0 else "p* > p_c"
        print(f"  mixed case: AI helps only while {rule}, p_c = {pc:.6f} (eq. 14)")


if __name__ == "__main__":
    main()
